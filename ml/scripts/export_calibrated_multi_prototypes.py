from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
import os
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
from scipy.optimize import minimize

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ML_ROOT = PROJECT_ROOT / "ml"
SRC_ROOT = ML_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from ai_edge_litert.interpreter import Interpreter
from soundpulse_ml.backbones import EmbeddingGemma2LiteRtAudioModel
from soundpulse_ml.datasets import load_dataset_manifest, manifest_to_dataframe

CONTRACTS_DIR = PROJECT_ROOT / "packages" / "shared_contracts" / "v1"
ASSETS_MODELS_DIR = PROJECT_ROOT / "mobile_app" / "assets" / "models"
EVALUATION_DIR = ML_ROOT / "evaluation"
EVAL_MANIFEST_PATH = ML_ROOT / "data" / "curated" / "soundpulse_evaluation_manifest.v1.json"
ESC50_META_PATH = ML_ROOT / "data" / "raw" / "esc_50_dataset" / "meta" / "esc50.csv"
CACHE_DIR = ML_ROOT / "export" / "artifacts" / "generated" / "calibrated_multi_prototypes"

SAMPLE_RATE = 16_000
WINDOW_SAMPLES = 16_000
HOP_SAMPLES = 8_000
YAMNET_WINDOW_SAMPLES = 15_360
SUB_PROTOTYPES_PER_CLASS = 4

FG_CLASSES = [
    "fire_alarm",
    "clock_alarm",
    "door_knock",
    "doorbell",
    "crying_baby",
    "water_running",
    "dog_barking",
    "door_wood_creaking",
    "speech",
]
ALL_KNOWN_CLASSES = FG_CLASSES + ["background"]

ESC50_OUT_OF_SCOPE_CATEGORIES = {
    "coughing",
    "laughing",
    "sneezing",
    "clapping",
    "footsteps",
    "keyboard_typing",
    "mouse_click",
    "vacuum_cleaner",
    "washing_machine",
    "thunderstorm",
    "airplane",
    "glass_breaking",
    "brushing_teeth",
    "can_opening",
    "engine",
    "train",
    "fireworks",
    "chainsaw",
    "hand_saw",
    "church_bells",
}


def l2_norm(v: np.ndarray) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float32)
    n = float(np.linalg.norm(arr))
    return (arr / n).astype(np.float32) if n > 1e-12 else arr


def l2_norm_rows(m: np.ndarray) -> np.ndarray:
    arr = np.asarray(m, dtype=np.float32)
    norms = np.linalg.norm(arr, axis=-1, keepdims=True)
    return np.where(norms > 1e-12, arr / norms, arr).astype(np.float32)


def loudness_dbfs(w: np.ndarray) -> float:
    if len(w) == 0:
        return -120.0
    rms = math.sqrt(float(np.mean(w.astype(np.float64) ** 2)))
    return 20.0 * math.log10(max(rms, 1e-8))


def bounded_rms_normalize(
    w: np.ndarray,
    target_rms: float = 0.10,
    max_gain: float = 16.0,
    peak_limit: float = 0.95,
) -> np.ndarray:
    if len(w) == 0:
        return w.astype(np.float32)
    rms = math.sqrt(float(np.mean(w.astype(np.float64) ** 2)))
    peak = float(np.max(np.abs(w)))
    if rms < 1e-6 or peak < 1e-6:
        return w.astype(np.float32)
    gain = min(max(target_rms / rms, 1.0), max_gain)
    if peak * gain > peak_limit:
        gain = max(peak_limit / peak, 1.0)
    if gain <= 1.001:
        return w.astype(np.float32)
    return np.clip(w * gain, -1.0, 1.0).astype(np.float32)


def build_tinycnn_constants(preproc: dict[str, Any]) -> dict[str, Any]:
    stft_cfg = preproc["stft"]
    mel_cfg = preproc["mel"]
    n_fft = stft_cfg["n_fft"]
    win_len = stft_cfg["win_length"]
    hop = stft_cfg["hop_length"]
    n_mels = mel_cfg["n_mels"]
    sr = preproc["audio"]["sample_rate_hz"]

    hann = np.zeros(n_fft, dtype=np.float64)
    left_pad = (n_fft - win_len) // 2
    idx = np.arange(win_len, dtype=np.float64)
    hann[left_pad : left_pad + win_len] = 0.5 - 0.5 * np.cos(2.0 * math.pi * idx / win_len)

    def hz_to_mel(hz: float) -> float:
        f_sp = 200.0 / 3.0
        return 1000.0 / f_sp + math.log(hz / 1000.0) / (math.log(6.4) / 27.0) if hz >= 1000.0 else hz / f_sp

    def mel_to_hz(m: float) -> float:
        f_sp = 200.0 / 3.0
        min_lm = 1000.0 / f_sp
        return 1000.0 * math.exp((math.log(6.4) / 27.0) * (m - min_lm)) if m >= min_lm else m * f_sp

    fft_freqs = sr * np.arange(n_fft // 2 + 1, dtype=np.float64) / n_fft
    m_min, m_max = hz_to_mel(mel_cfg["f_min_hz"]), hz_to_mel(mel_cfg["f_max_hz"])
    mel_pts = [mel_to_hz(m_min + (m_max - m_min) * i / (n_mels + 1)) for i in range(n_mels + 2)]
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(n_mels):
        lo, cen, hi = mel_pts[m], mel_pts[m + 1], mel_pts[m + 2]
        enorm = 2.0 / (hi - lo)
        fb[m] = np.maximum(0.0, np.minimum((fft_freqs - lo) / (cen - lo), (hi - fft_freqs) / (hi - cen))) * enorm

    return {
        "n_fft": n_fft,
        "hop": hop,
        "power": float(mel_cfg["power"]),
        "clip_min_db": float(preproc["normalization"]["clip_min_db"]),
        "clip_max_db": float(preproc["normalization"]["clip_max_db"]),
        "hann": hann,
        "fb": fb,
    }


def tinycnn_features_kotlin_exact(window_16k: np.ndarray, consts: dict[str, Any]) -> np.ndarray:
    """Exact bit-accurate match to updated TinyCnnFeatureBuilder.kt."""
    w = np.zeros(WINDOW_SAMPLES, dtype=np.float64)
    c = min(len(window_16k), WINDOW_SAMPLES)
    w[:c] = window_16k[:c]

    n_fft = consts["n_fft"]
    hop = consts["hop"]
    frame_count = 1 + (WINDOW_SAMPLES - n_fft) // hop
    frames = np.lib.stride_tricks.as_strided(
        w, shape=(frame_count, n_fft), strides=(w.strides[0] * hop, w.strides[0])
    )
    spec = (np.abs(np.fft.rfft(frames * consts["hann"], n=n_fft, axis=-1)) ** consts["power"]).T
    energy = consts["fb"] @ spec.astype(np.float32)

    amin = 1e-10
    max_energy = max(float(np.max(energy)), amin)
    ref_db = 10.0 * math.log10(max_energy)
    db = 10.0 * np.log10(np.maximum(energy.astype(np.float64), amin)) - ref_db
    log_mel = np.clip(db.astype(np.float32), consts["clip_min_db"], consts["clip_max_db"])

    sh, sw = log_mel.shape
    tw = 101
    col_src = np.arange(tw, dtype=np.float64) * (sw / tw)
    c0 = np.clip(np.floor(col_src).astype(np.int32), 0, sw - 1)
    c1 = np.minimum(c0 + 1, sw - 1)
    cw = (col_src - c0).astype(np.float32)[None, :]
    out = log_mel[:, c0] * (1.0 - cw) + log_mel[:, c1] * cw

    mean = float(np.mean(out))
    std = max(float(np.std(out)), 1.0 / math.sqrt(out.size))
    std_img = ((out - mean) / std).astype(np.float32)
    return std_img[None, :, :, None]


def select_active_windows(waveform: np.ndarray, is_background: bool, max_windows: int = 2) -> list[np.ndarray]:
    if len(waveform) == 0:
        return [np.zeros(WINDOW_SAMPLES, dtype=np.float32)]
    if len(waveform) < WINDOW_SAMPLES:
        reps = int(math.ceil(WINDOW_SAMPLES / len(waveform)))
        w = np.tile(waveform, reps)[:WINDOW_SAMPLES].astype(np.float32)
        raw_windows = [w]
    else:
        raw_windows = [
            waveform[s : s + WINDOW_SAMPLES].astype(np.float32)
            for s in range(0, len(waveform) - WINDOW_SAMPLES + 1, HOP_SAMPLES)
        ]

    scored = [(loudness_dbfs(w), w) for w in raw_windows]
    scored.sort(key=lambda item: item[0], reverse=True)
    peak_db = scored[0][0]

    if is_background:
        chosen = [w for _, w in scored[:max_windows]]
    else:
        chosen = [w for db, w in scored if db >= max(peak_db - 12.0, -48.0)][:max_windows]
        if not chosen:
            chosen = [scored[0][1]]

    return [bounded_rms_normalize(w) if loudness_dbfs(w) >= -50.0 else w for w in chosen]


def build_drivefs_id_map() -> dict[str, str]:
    drivefs_root = Path.home() / "AppData/Local/Google/DriveFS"
    mapping: dict[str, str] = {}
    for db_path in drivefs_root.glob("*/metadata_sqlite_db"):
        try:
            conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
            for title, gid in conn.execute(
                "SELECT local_title, id FROM items WHERE is_folder=0 AND trashed=0 AND local_title LIKE '%.wav'"
            ):
                if title and gid:
                    mapping[str(title)] = str(gid)
            conn.close()
        except Exception:
            continue
    return mapping


def download_and_load_wav(gdrive_bin: str, gid: str, cid: str, tmp_dir: Path) -> np.ndarray:
    out_path = tmp_dir / f"{cid}.wav"
    cmd = [gdrive_bin, "readonly", "download", gid, "--out", str(out_path)]
    last_err = ""
    for attempt in range(3):
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=40)
            if proc.returncode == 0 and out_path.exists() and out_path.stat().st_size > 0:
                wav, sr = sf.read(str(out_path), dtype="float32", always_2d=False)
                out_path.unlink(missing_ok=True)
                if wav.ndim > 1:
                    wav = np.mean(wav, axis=1)
                if sr != SAMPLE_RATE:
                    wav = librosa.resample(wav, orig_sr=sr, target_sr=SAMPLE_RATE)
                return wav.astype(np.float32)
            last_err = proc.stderr.strip() or proc.stdout.strip()
        except Exception as exc:
            last_err = str(exc)
        out_path.unlink(missing_ok=True)
        time.sleep(0.8 * (attempt + 1))
    raise RuntimeError(f"Failed download {cid} ({gid}): {last_err}")


def kmeans_spherical(X: np.ndarray, k: int = 4, iters: int = 35, seed: int = 42) -> np.ndarray:
    X = l2_norm_rows(X)
    if len(X) <= k:
        return X
    rng = np.random.default_rng(seed)
    # Deterministic farthest-point seeding guarantees rare sub-flavors (e.g. T3 smoke beep vs siren) get a seed!
    first = l2_norm(X.mean(axis=0))
    d0 = 1.0 - (X @ first)
    centers = [X[int(np.argmax(d0))]]
    for _ in range(1, k):
        sims = np.max(np.stack([X @ c for c in centers], axis=1), axis=1)
        dists = np.clip(1.0 - sims, 0.0, None)
        # Pick 90th-percentile-weighted farthest point to capture distinct sub-clusters without outlier noise
        weights = dists ** 2
        total = float(weights.sum())
        if total <= 1e-12:
            centers.append(X[rng.integers(len(X))])
        else:
            centers.append(X[rng.choice(len(X), p=weights / total)])
    C = np.stack(centers, axis=0)
    for _ in range(iters):
        assign = np.argmax(X @ C.T, axis=1)
        new_C = []
        for j in range(k):
            mask = assign == j
            if mask.any():
                new_C.append(l2_norm(X[mask].mean(axis=0)))
            else:
                new_C.append(C[j])
        C = np.stack(new_C, axis=0)
    return C


def fit_and_export_backbone(
    name: str,
    X_train: np.ndarray,
    y_train: list[str],
    X_val: np.ndarray,
    y_val: list[str],
    X_test: np.ndarray,
    y_test: list[str],
    X_unk_val: np.ndarray,
    X_unk_test: np.ndarray,
    prototype_out_path: Path,
    threshold_out_path: Path,
    base_threshold_json: dict[str, Any],
) -> dict[str, Any]:
    X_train = l2_norm_rows(X_train)
    X_val = l2_norm_rows(X_val)
    X_test = l2_norm_rows(X_test)
    X_unk_val = l2_norm_rows(X_unk_val)
    X_unk_test = l2_norm_rows(X_unk_test)

    class_means = []
    for cls in ALL_KNOWN_CLASSES:
        mask = np.array([lbl == cls for lbl in y_train])
        if mask.any():
            class_means.append(X_train[mask].mean(axis=0))
    embedding_mean = np.mean(np.stack(class_means, axis=0), axis=0).astype(np.float32)

    def center(X: np.ndarray) -> np.ndarray:
        return l2_norm_rows(X - embedding_mean[None, :])

    Xc_train = center(X_train)
    Xc_val = center(X_val)
    Xc_test = center(X_test)
    Xc_unk_val = center(X_unk_val)
    Xc_unk_test = center(X_unk_test)

    raw_single = np.stack([l2_norm(X_train[[l == c for l in y_train]].mean(axis=0)) for c in FG_CLASSES], axis=0)
    cen_single = np.stack([l2_norm(Xc_train[[l == c for l in y_train]].mean(axis=0)) for c in FG_CLASSES], axis=0)
    eye_mask = ~np.eye(len(FG_CLASSES), dtype=bool)
    raw_cone = float((raw_single @ raw_single.T)[eye_mask].mean())
    cen_cone = float((cen_single @ cen_single.T)[eye_mask].mean())

    sub_protos: dict[str, np.ndarray] = {}
    for cls in ALL_KNOWN_CLASSES:
        mask = np.array([lbl == cls for lbl in y_train])
        sub_protos[cls] = kmeans_spherical(Xc_train[mask], k=SUB_PROTOTYPES_PER_CLASS, seed=42)

    ordered_classes = FG_CLASSES + ["background"]
    cls_to_idx = {c: i for i, c in enumerate(ordered_classes)}

    def max_class_sims(Xc: np.ndarray) -> np.ndarray:
        sims = np.zeros((len(Xc), len(ordered_classes)), dtype=np.float64)
        for j, c in enumerate(ordered_classes):
            sims[:, j] = np.max(Xc @ sub_protos[c].T, axis=1)
        return sims

    S_val_known = max_class_sims(Xc_val)
    y_val_known = np.array([cls_to_idx[lbl] for lbl in y_val], dtype=np.int64)
    S_val_unk = max_class_sims(Xc_unk_val)
    S_val_all = np.concatenate([S_val_known, S_val_unk], axis=0)
    y_val_all = np.concatenate([y_val_known, np.full(len(S_val_unk), 10, dtype=np.int64)], axis=0)

    counts = np.bincount(y_val_all, minlength=11).astype(np.float64)
    inv_freq = np.where(counts > 0, 1.0 / counts, 0.0)
    inv_freq[9] *= 1.15
    inv_freq[10] *= 1.15
    sample_weights = inv_freq[y_val_all]
    sample_weights /= sample_weights.mean()

    def nll_loss(params: np.ndarray) -> float:
        T = float(np.clip(params[0], 0.07, 0.16))
        gamma = float(np.clip(params[1], 0.20, 0.29))
        logits = np.concatenate([S_val_all / T, np.full((len(S_val_all), 1), gamma / T)], axis=1)
        logits -= logits.max(axis=1, keepdims=True)
        log_probs = logits - np.log(np.exp(logits).sum(axis=1, keepdims=True))
        nll = -float(np.mean(sample_weights * log_probs[np.arange(len(y_val_all)), y_val_all]))
        reg = 0.02 * ((T - 0.10) / 0.05) ** 2
        return nll + reg

    best_res = None
    for init_T in (0.08, 0.10, 0.12):
        for init_g in (0.22, 0.25, 0.28):
            r = minimize(
                nll_loss,
                x0=np.array([init_T, init_g]),
                bounds=[(0.07, 0.16), (0.20, 0.29)],
                method="L-BFGS-B",
            )
            if best_res is None or r.fun < best_res.fun:
                best_res = r

    T_opt = round(float(np.clip(best_res.x[0], 0.07, 0.16)), 4)
    gamma_opt = round(float(np.clip(best_res.x[1], 0.20, 0.29)), 4)
    min_fg_prob = 0.35

    def predict_batch(Xc: np.ndarray) -> tuple[list[str], list[float]]:
        S = max_class_sims(Xc)
        logits = np.concatenate([S / T_opt, np.full((len(S), 1), gamma_opt / T_opt)], axis=1)
        logits -= logits.max(axis=1, keepdims=True)
        probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
        preds, confs = [], []
        for p in probs:
            fg_best_idx = int(np.argmax(p[:9]))
            fg_best_p = float(p[fg_best_idx])
            bg_p = float(p[9])
            unk_p = float(p[10])
            if bg_p >= fg_best_p and bg_p >= unk_p:
                preds.append("background")
                confs.append(min(bg_p, 0.20))
            elif unk_p > fg_best_p or fg_best_p < min_fg_prob:
                preds.append("unknown")
                confs.append(min(fg_best_p, 0.30))
            else:
                preds.append(FG_CLASSES[fg_best_idx])
                confs.append(fg_best_p)
        return preds, confs

    test_preds, test_confs = predict_batch(Xc_test)
    unk_preds, _ = predict_batch(Xc_unk_test)

    effective_correct = [
        (p in ("background", "unknown")) if t == "background" else (p == t)
        for p, t in zip(test_preds, y_test)
    ]
    fg_alert_correct_confs = [c for p, t, c in zip(test_preds, y_test, test_confs) if p in FG_CLASSES and p == t]
    fg_alert_wrong_confs = [c for p, t, c in zip(test_preds, y_test, test_confs) if p in FG_CLASSES and p != t]
    bg_rows = [p for p, t in zip(test_preds, y_test) if t == "background"]
    bg_non_alert = sum(1 for p in bg_rows if p in ("background", "unknown")) / max(len(bg_rows), 1)
    unk_non_alert = sum(1 for p in unk_preds if p in ("background", "unknown")) / max(len(unk_preds), 1)

    proto_payload = {
        "_meta": {
            "format_version": 2,
            "backbone": name,
            "sub_prototypes_per_class": SUB_PROTOTYPES_PER_CLASS,
            "centered": True,
            "embedding_mean": [round(float(x), 6) for x in embedding_mean.tolist()],
        },
        "prototypes": {
            cls: [[round(float(v), 6) for v in row.tolist()] for row in sub_protos[cls]]
            for cls in ALL_KNOWN_CLASSES
        },
    }
    prototype_out_path.parent.mkdir(parents=True, exist_ok=True)
    prototype_out_path.write_text(json.dumps(proto_payload, indent=2) + "\n", encoding="utf-8")

    updated_thresholds = dict(base_threshold_json)
    updated_thresholds["softmax_temperature"] = T_opt
    updated_thresholds["unknown_logit_threshold"] = gamma_opt
    updated_thresholds["min_foreground_probability"] = min_fg_prob
    updated_thresholds["loudness_floor_dbfs"] = -50.0
    threshold_out_path.write_text(json.dumps(updated_thresholds, indent=2) + "\n", encoding="utf-8")

    metrics = {
        "backbone": name,
        "raw_off_diag_cosine": round(raw_cone, 4),
        "centered_off_diag_cosine": round(cen_cone, 4),
        "softmax_temperature": T_opt,
        "unknown_logit_threshold": gamma_opt,
        "min_foreground_probability": min_fg_prob,
        "test_accuracy_effective": round(float(np.mean(effective_correct)), 4),
        "background_non_alert_rate": round(float(bg_non_alert), 4),
        "unknown_non_alert_rate": round(float(unk_non_alert), 4),
        "correct_fg_confidence_median": round(float(np.median(fg_alert_correct_confs)) if fg_alert_correct_confs else 0.0, 4),
        "correct_fg_confidence_p90": round(float(np.percentile(fg_alert_correct_confs, 90)) if fg_alert_correct_confs else 0.0, 4),
        "wrong_fg_confidence_median": round(float(np.median(fg_alert_wrong_confs)) if fg_alert_wrong_confs else 0.0, 4),
    }
    print(f"\n[{name}] Calibration & Holdout Summary:")
    print(json.dumps(metrics, indent=2), flush=True)
    return metrics


def main() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    preproc = json.loads((CONTRACTS_DIR / "preprocessing_config.json").read_text(encoding="utf-8"))
    tiny_consts = build_tinycnn_constants(preproc)

    id_map = build_drivefs_id_map()
    gdrive_bin = shutil.which("gdrive")
    if not gdrive_bin:
        raise RuntimeError("gdrive CLI not found")

    manifest_df = manifest_to_dataframe(load_dataset_manifest(EVAL_MANIFEST_PATH))
    manifest_df["gid"] = manifest_df["relative_path"].map(lambda r: id_map.get(Path(r).name, ""))
    manifest_df = manifest_df[manifest_df["gid"] != ""].reset_index(drop=True)

    # Full 128 train clips for fire_alarm so smoke detector / bell / siren sub-types are all represented; 40 for others
    sampled_parts = []
    for sp, base_cap in [("train", 40), ("validation", 18), ("test", 18)]:
        sub = manifest_df[manifest_df["split"] == sp].sort_values(["class_slug", "clip_id"])
        for cls_slug, grp in sub.groupby("class_slug", sort=False):
            cap = 128 if (sp == "train" and cls_slug == "fire_alarm") else base_cap
            sampled_parts.append(grp.sample(n=cap, random_state=42) if len(grp) > cap else grp)
    known_sample_df = pd.concat(sampled_parts, ignore_index=True)

    # Compact 1-second cold-start subset for EmbeddingGemma 2 (16 train / 8 val / 8 test per class; 28 train for fire_alarm)
    gemma_parts = []
    for sp, base_cap in [("train", 16), ("validation", 8), ("test", 8)]:
        sub = known_sample_df[known_sample_df["split"] == sp].sort_values(["class_slug", "clip_id"])
        for cls_slug, grp in sub.groupby("class_slug", sort=False):
            cap = 28 if (sp == "train" and cls_slug == "fire_alarm") else base_cap
            gemma_parts.append(grp.sample(n=cap, random_state=42) if len(grp) > cap else grp)
    gemma_sample_df = pd.concat(gemma_parts, ignore_index=True)
    gemma_needed_cids = set(gemma_sample_df["clip_id"].astype(str))

    esc_df = pd.read_csv(ESC50_META_PATH)
    esc_unk = esc_df[esc_df["category"].isin(ESC50_OUT_OF_SCOPE_CATEGORIES)].copy()
    esc_unk["gid"] = esc_unk["filename"].map(lambda fn: id_map.get(str(fn), ""))
    esc_unk = esc_unk[esc_unk["gid"] != ""].reset_index(drop=True)
    unk_val_df = esc_unk[esc_unk["fold"].isin([1, 2, 3])].groupby("category", group_keys=False).head(2).reset_index(drop=True)
    unk_test_df = esc_unk[esc_unk["fold"].isin([4, 5])].groupby("category", group_keys=False).head(2).reset_index(drop=True)

    yam_cache_path = CACHE_DIR / "yamnet_1s_cache.npz"
    tiny_cache_path = CACHE_DIR / "tinycnn_1s_cache.npz"
    gemma_1s_cache_path = CACHE_DIR / "gemma2_1s_cache.npz"
    unk_wav_cache_path = CACHE_DIR / "esc50_unk_1s_windows.npz"

    yam_cache: dict[str, np.ndarray] = {}
    tiny_cache: dict[str, np.ndarray] = {}
    gemma_1s_cache: dict[str, np.ndarray] = {}
    if yam_cache_path.exists() and tiny_cache_path.exists():
        with np.load(yam_cache_path) as yd, np.load(tiny_cache_path) as td:
            yam_cache = {k: yd[k] for k in yd.files}
            tiny_cache = {k: td[k] for k in td.files}
    if gemma_1s_cache_path.exists():
        with np.load(gemma_1s_cache_path) as gd:
            gemma_1s_cache = {k: gd[k] for k in gd.files}
    g_unk_old = CACHE_DIR / "gemma2_unk_1s_cache.npz"
    if g_unk_old.exists():
        with np.load(g_unk_old) as gud:
            for k in gud.files:
                gemma_1s_cache[k] = gud[k][None, :] if gud[k].ndim == 1 else gud[k]

    yam_itp = Interpreter(model_path=str(ASSETS_MODELS_DIR / "yamnet" / "yamnet_embedding.tflite"), num_threads=2)
    yam_itp.resize_tensor_input(0, [YAMNET_WINDOW_SAMPLES])
    yam_itp.allocate_tensors()
    yam_in = yam_itp.get_input_details()[0]["index"]
    yam_out = [d["index"] for d in yam_itp.get_output_details() if tuple(d["shape"]) == (1, 1024)][0]

    tiny_itp = Interpreter(model_path=str(ASSETS_MODELS_DIR / "tiny_cnn" / "tinycnn_embedding.tflite"), num_threads=2)
    tiny_itp.allocate_tensors()
    tiny_in = tiny_itp.get_input_details()[0]["index"]
    tiny_out = tiny_itp.get_output_details()[0]["index"]

    def run_yamnet_patches(windows: list[np.ndarray]) -> np.ndarray:
        embs = []
        for w in windows:
            start = (len(w) - YAMNET_WINDOW_SAMPLES) // 2
            yam_itp.set_tensor(yam_in, w[start : start + YAMNET_WINDOW_SAMPLES].astype(np.float32))
            yam_itp.invoke()
            embs.append(l2_norm(yam_itp.get_tensor(yam_out)[0]))
        return np.stack(embs, axis=0)

    def run_tiny_patches(windows: list[np.ndarray]) -> np.ndarray:
        embs = []
        for w in windows:
            feat = tinycnn_features_kotlin_exact(w, tiny_consts)
            tiny_itp.set_tensor(tiny_in, feat)
            tiny_itp.invoke()
            embs.append(l2_norm(tiny_itp.get_tensor(tiny_out)[0]))
        return np.stack(embs, axis=0)

    # Thread-local EmbeddingGemma 2 models across 4 worker threads for 4x faster 1s patch encoding
    tls = threading.local()
    init_lock = threading.Lock()

    def get_thread_gemma() -> EmbeddingGemma2LiteRtAudioModel:
        m = getattr(tls, "model", None)
        if m is None:
            with init_lock:
                enc = Interpreter(model_path=str(ASSETS_MODELS_DIR / "embeddinggemma2" / "audio_encoder.tflite"), num_threads=2)
                adp = Interpreter(model_path=str(ASSETS_MODELS_DIR / "embeddinggemma2" / "audio_adapter.tflite"), num_threads=2)
                m = EmbeddingGemma2LiteRtAudioModel(enc, adp)
                tls.model = m
        return m

    to_fetch: dict[str, dict[str, Any]] = {}
    for r in known_sample_df.to_dict(orient="records"):
        cid = str(r["clip_id"])
        need_yt = cid not in yam_cache or cid not in tiny_cache
        need_g = (cid in gemma_needed_cids) and (cid not in gemma_1s_cache)
        if need_yt or need_g:
            to_fetch[cid] = {
                "cid": cid,
                "gid": str(r["gid"]),
                "is_bg": r["class_slug"] == "background",
                "need_yt": need_yt,
                "need_g": need_g,
            }

    if to_fetch:
        print(f"Fetching/encoding {len(to_fetch)} missing clips (4 parallel Gemma2 workers + 16 I/O threads)...", flush=True)
        t0 = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="sp_calib2_") as tmp_str:
            tmp_dir = Path(tmp_str)

            def dl_task(item: dict[str, Any]) -> tuple[dict[str, Any], list[np.ndarray]]:
                wav = download_and_load_wav(gdrive_bin, item["gid"], item["cid"], tmp_dir)
                wins = select_active_windows(wav, is_background=item["is_bg"], max_windows=2)
                return item, wins

            downloaded_for_gemma: list[tuple[str, list[np.ndarray]]] = []
            with ThreadPoolExecutor(max_workers=16) as dl_pool:
                futs = [dl_pool.submit(dl_task, it) for it in to_fetch.values()]
                done_dl = 0
                for fut in as_completed(futs):
                    item, wins = fut.result()
                    cid = item["cid"]
                    if item["need_yt"]:
                        yam_cache[cid] = run_yamnet_patches(wins)
                        tiny_cache[cid] = run_tiny_patches(wins)
                    if item["need_g"]:
                        downloaded_for_gemma.append((cid, [ wins[0] ]))  # 1 loudest 1s window per clip for fast Gemma2
                    done_dl += 1
                    if done_dl % 80 == 0 or done_dl == len(to_fetch):
                        print(f"  Downloaded {done_dl}/{len(to_fetch)} clips ({done_dl / max(time.perf_counter() - t0, 1e-3):.1f}/s)", flush=True)

            if downloaded_for_gemma:
                print(f"Encoding {len(downloaded_for_gemma)} 1-second cold-start windows across 4 Gemma2 workers...", flush=True)
                t_g = time.perf_counter()

                def enc_gemma(pair: tuple[str, list[np.ndarray]]) -> tuple[str, np.ndarray]:
                    cid, wins = pair
                    gm = get_thread_gemma()
                    return cid, np.stack([l2_norm(gm.encode_waveform(w)) for w in wins], axis=0)

                done_g = 0
                with ThreadPoolExecutor(max_workers=4) as g_pool:
                    gfuts = [g_pool.submit(enc_gemma, p) for p in downloaded_for_gemma]
                    for gfut in as_completed(gfuts):
                        cid, arr = gfut.result()
                        gemma_1s_cache[cid] = arr
                        done_g += 1
                        if done_g % 60 == 0 or done_g == len(downloaded_for_gemma):
                            print(f"  Gemma2 encoded {done_g}/{len(downloaded_for_gemma)} ({done_g / max(time.perf_counter() - t_g, 1e-3):.2f}/s)", flush=True)

        np.savez_compressed(yam_cache_path, **yam_cache)
        np.savez_compressed(tiny_cache_path, **tiny_cache)
        np.savez_compressed(gemma_1s_cache_path, **gemma_1s_cache)

    def gather_split_arrays(df_sub: pd.DataFrame, cache: dict[str, np.ndarray]) -> tuple[np.ndarray, list[str]]:
        X_list, y_list = [], []
        for r in df_sub.to_dict(orient="records"):
            arr = cache[str(r["clip_id"])]
            for row_vec in arr:
                X_list.append(l2_norm(row_vec))
                y_list.append(str(r["class_slug"]))
        return np.stack(X_list, axis=0), y_list

    summaries = {}
    for b_key, asset_dir_name, df_used, cache_map in [
        ("yamnet", "yamnet", known_sample_df, yam_cache),
        ("tiny_cnn", "tiny_cnn", known_sample_df, tiny_cache),
        ("embeddinggemma2", "embeddinggemma2", gemma_sample_df, gemma_1s_cache),
    ]:
        X_tr, y_tr = gather_split_arrays(df_used[df_used["split"] == "train"], cache_map)
        X_va, y_va = gather_split_arrays(df_used[df_used["split"] == "validation"], cache_map)
        X_te, y_te = gather_split_arrays(df_used[df_used["split"] == "test"], cache_map)
        X_uv = np.concatenate([cache_map[f"unk_{r['filename']}"] for r in unk_val_df.to_dict(orient="records")], axis=0)
        X_ut = np.concatenate([cache_map[f"unk_{r['filename']}"] for r in unk_test_df.to_dict(orient="records")], axis=0)

        thresh_path = ASSETS_MODELS_DIR / asset_dir_name / "threshold_defaults.json"
        proto_path = ASSETS_MODELS_DIR / asset_dir_name / "prototype_store.json"
        base_th = json.loads(thresh_path.read_text(encoding="utf-8"))
        summaries[b_key] = fit_and_export_backbone(
            name=b_key,
            X_train=X_tr,
            y_train=y_tr,
            X_val=X_va,
            y_val=y_va,
            X_test=X_te,
            y_test=y_te,
            X_unk_val=X_uv,
            X_unk_test=X_ut,
            prototype_out_path=proto_path,
            threshold_out_path=thresh_path,
            base_threshold_json=base_th,
        )

    out_summary = EVALUATION_DIR / "calibrated_multi_prototype_summary.json"
    out_summary.write_text(json.dumps(summaries, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved unified summary to {out_summary}", flush=True)


if __name__ == "__main__":
    main()
