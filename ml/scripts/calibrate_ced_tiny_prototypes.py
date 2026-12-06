from __future__ import annotations

import json
import math
import sys
import wave
from pathlib import Path
from typing import Any

import numpy as np
from ai_edge_litert.interpreter import Interpreter

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ML_ROOT = PROJECT_ROOT / "ml"
sys.path.insert(0, str(ML_ROOT / "src"))
sys.path.insert(0, str(ML_ROOT / "scripts"))

import export_calibrated_multi_prototypes as exp  # noqa: E402
from soundpulse_ml.datasets import load_dataset_manifest, manifest_to_dataframe  # noqa: E402

CED_TFLITE = PROJECT_ROOT / "mobile_app" / "assets" / "models" / "ced_tiny" / "ced_tiny_embedding.tflite"
CED_OUT_DIR = PROJECT_ROOT / "mobile_app" / "assets" / "models" / "ced_tiny"
CACHE_PATH = exp.CACHE_DIR / "ced_tiny_1s_cache.npz"
ESC50_CACHE = exp.CACHE_DIR / "esc50_unk_1s_windows.npz"


def _hz_to_mel_htk(hz: float) -> float:
    return 2595.0 * math.log10(1.0 + hz / 700.0)


def _mel_to_hz_htk(m: float) -> float:
    return 700.0 * (10.0 ** (m / 2595.0) - 1.0)


def build_ced_mel_filterbank(sr: int = 16000, n_fft: int = 512, n_mels: int = 64, f_min: float = 0.0, f_max: float = 8000.0) -> np.ndarray:
    """Matches torchaudio.functional.melscale_fbanks (HTK scale, no slaney norm)."""
    n_freqs = n_fft // 2 + 1
    all_freqs = np.linspace(0.0, sr / 2.0, n_freqs, dtype=np.float64)
    m_min = _hz_to_mel_htk(f_min)
    m_max = _hz_to_mel_htk(f_max)
    m_pts = np.linspace(m_min, m_max, n_mels + 2, dtype=np.float64)
    f_pts = np.array([_mel_to_hz_htk(m) for m in m_pts], dtype=np.float64)
    f_diff = f_pts[1:] - f_pts[:-1]
    slopes = f_pts[None, :] - all_freqs[:, None]
    down = -slopes[:, :-2] / np.maximum(f_diff[:-1][None, :], 1e-12)
    up = slopes[:, 2:] / np.maximum(f_diff[1:][None, :], 1e-12)
    fb = np.maximum(0.0, np.minimum(down, up)).T.astype(np.float32)  # [64, 257]
    return fb


_CED_HANN = np.hanning(513)[:-1].astype(np.float64)  # periodic Hann(512) matching torch.hann_window(512)
_CED_FB = build_ced_mel_filterbank()


def waveform_to_ced_mel_db(window_16k: np.ndarray) -> np.ndarray:
    """Exact 1s [1, 64, 101] float32 log-mel matching torchaudio MelSpectrogram(center=True) + AmplitudeToDB(top_db=120)."""
    w = np.asarray(window_16k, dtype=np.float32)
    if len(w) < 16000:
        w = np.pad(w, (0, 16000 - len(w)))
    else:
        w = w[:16000]
    # center=True reflects 256 samples on each side -> length 16512 -> 101 frames (hop 160, win 512)
    padded = np.pad(w.astype(np.float64), (256, 256), mode="reflect")
    frames = np.lib.stride_tricks.sliding_window_view(padded, 512)[::160]  # [101, 512]
    spec = np.fft.rfft(frames * _CED_HANN[None, :], axis=-1)  # [101, 257]
    power = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)  # [101, 257]
    mel = _CED_FB @ power.T  # [64, 101]
    db = 10.0 * np.log10(np.maximum(mel, 1e-10))
    max_db = float(np.max(db))
    db = np.maximum(db, max_db - 120.0).astype(np.float32)
    return db[None, :, :]  # [1, 64, 101]


CED_MEL_CACHE = (
    Path.home()
    / ".gemini"
    / "antigravity"
    / "brain"
    / "ed5e7279-46b0-40e2-b47c-210dd05eba7b"
    / "scratch"
    / "ced_mel_cache"
)


def extract_all_ced_embeddings(itp: Interpreter) -> dict[str, Any]:
    in_idx = itp.get_input_details()[0]["index"]
    out_idx = itp.get_output_details()[0]["index"]

    def embed_mel(mel_64x101: np.ndarray) -> np.ndarray:
        itp.set_tensor(in_idx, mel_64x101[None, :, :].astype(np.float32))
        itp.invoke()
        return exp.l2_norm(itp.get_tensor(out_idx)[0])

    def embed_window(w: np.ndarray) -> np.ndarray:
        mel = waveform_to_ced_mel_db(w)
        itp.set_tensor(in_idx, mel)
        itp.invoke()
        return exp.l2_norm(itp.get_tensor(out_idx)[0])

    if CACHE_PATH.exists():
        data = np.load(CACHE_PATH, allow_pickle=True)
        return {k: data[k] for k in data.files}

    manifest = load_dataset_manifest(exp.EVAL_MANIFEST_PATH)
    df = manifest_to_dataframe(manifest)

    splits: dict[str, list[np.ndarray]] = {"train": [], "validation": [], "test": []}
    labels: dict[str, list[str]] = {"train": [], "validation": [], "test": []}

    for row in df.to_dict(orient="records"):
        split = row["split"]
        if split not in splits:
            continue
        mel_path = CED_MEL_CACHE / f"{row['clip_id']}.npy"
        if not mel_path.exists():
            continue
        mel = np.load(mel_path).astype(np.float32)  # [64, T]
        t_len = mel.shape[1]
        if t_len < 101:
            pad_val = float(np.min(mel))
            padded = np.full((64, 101), pad_val, dtype=np.float32)
            padded[:, :t_len] = mel
            slices = [padded]
        else:
            slices = [mel[:, s : s + 101] for s in range(0, t_len - 101 + 1, 50)]
            slices.sort(key=lambda seg: float(np.mean(seg)), reverse=True)
        for sl in slices[:2]:
            splits[split].append(embed_mel(sl))
            labels[split].append(row["class_slug"])

    # Out-of-scope ESC-50 unknown windows
    unk_embs: list[np.ndarray] = []
    if ESC50_CACHE.exists():
        npz = np.load(ESC50_CACHE)
        raw_unk = [npz[k] for k in npz.files]
        unk_list = list(raw_unk[0]) if len(raw_unk) == 1 and raw_unk[0].ndim == 2 else [a for a in raw_unk if a.ndim == 1]
        for w in unk_list:
            db = exp.loudness_dbfs(w)
            lw = w if db < -50.0 else exp.bounded_rms_normalize(w)
            unk_embs.append(embed_window(lw))

    out = {
        "train_X": np.stack(splits["train"]).astype(np.float32),
        "train_y": np.array(labels["train"]),
        "val_X": np.stack(splits["validation"]).astype(np.float32),
        "val_y": np.array(labels["validation"]),
        "test_X": np.stack(splits["test"]).astype(np.float32),
        "test_y": np.array(labels["test"]),
        "unk_X": np.stack(unk_embs).astype(np.float32) if unk_embs else np.zeros((0, 192), dtype=np.float32),
    }
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(CACHE_PATH, **out)
    return out


def spherical_kmeans(x: np.ndarray, k: int, seed: int = 42, iters: int = 25) -> np.ndarray:
    x = exp.l2_norm_rows(x)
    n = len(x)
    if n <= k:
        return x
    rng = np.random.default_rng(seed)
    centers = [x[int(rng.integers(0, n))]]
    for _ in range(1, k):
        sims = x @ np.stack(centers, axis=1)
        min_dist = 1.0 - np.max(sims, axis=1)
        probs = np.maximum(min_dist, 1e-6)
        probs /= probs.sum()
        centers.append(x[int(rng.choice(n, p=probs))])
    C = exp.l2_norm_rows(np.stack(centers, axis=0))
    for _ in range(iters):
        assign = np.argmax(x @ C.T, axis=1)
        new_C = []
        for j in range(k):
            mask = assign == j
            new_C.append(exp.l2_norm(x[mask].mean(axis=0)) if np.any(mask) else C[j])
        C = np.stack(new_C, axis=0)
    return C.astype(np.float32)


def main() -> None:
    itp = Interpreter(model_path=str(CED_TFLITE), num_threads=4)
    itp.allocate_tensors()
    data = extract_all_ced_embeddings(itp)

    train_X, train_y = data["train_X"], data["train_y"]
    val_X, val_y = data["val_X"], data["val_y"]
    test_X, test_y = data["test_X"], data["test_y"]
    unk_X = data["unk_X"]

    # Class-balanced embedding mean
    class_means = [train_X[train_y == c].mean(axis=0) for c in exp.ALL_KNOWN_CLASSES if np.any(train_y == c)]
    emb_mean = np.mean(class_means, axis=0).astype(np.float32)

    train_Z = exp.l2_norm_rows(train_X - emb_mean)
    val_Z = exp.l2_norm_rows(val_X - emb_mean)
    test_Z = exp.l2_norm_rows(test_X - emb_mean)
    unk_Z = exp.l2_norm_rows(unk_X - emb_mean) if len(unk_X) > 0 else unk_X

    protos: dict[str, np.ndarray] = {}
    for c in exp.ALL_KNOWN_CLASSES:
        c_z = train_Z[train_y == c]
        protos[c] = spherical_kmeans(c_z, k=4, seed=42)

    # Off-diagonal crowding before vs after centering
    raw_c = exp.l2_norm_rows(np.stack([train_X[train_y == c].mean(axis=0) for c in exp.ALL_KNOWN_CLASSES]))
    cen_c = exp.l2_norm_rows(np.stack([train_Z[train_y == c].mean(axis=0) for c in exp.ALL_KNOWN_CLASSES]))
    off = ~np.eye(len(exp.ALL_KNOWN_CLASSES), dtype=bool)
    raw_off = float((raw_c @ raw_c.T)[off].mean())
    cen_off = float((cen_c @ cen_c.T)[off].mean())

    # Fit softmax temperature T on validation split (foreground + background)
    def score_cos(Z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        fg = np.stack([np.max(Z @ protos[c].T, axis=1) for c in exp.FG_CLASSES], axis=1)
        bg = np.max(Z @ protos["background"].T, axis=1)
        return fg, bg

    val_fg, val_bg = score_cos(val_Z)
    val_logits_base = np.concatenate([val_fg, val_bg[:, None]], axis=1)
    y_idx = np.array([exp.ALL_KNOWN_CLASSES.index(lbl) for lbl in val_y])

    best_T, best_nll = 0.12, 1e9
    for T in np.linspace(0.05, 0.25, 81):
        lg = val_logits_base / T
        lg -= lg.max(axis=1, keepdims=True)
        probs = np.exp(lg) / np.exp(lg).sum(axis=1, keepdims=True)
        nll = -float(np.mean(np.log(np.maximum(probs[np.arange(len(y_idx)), y_idx], 1e-9))))
        if nll < best_nll:
            best_nll, best_T = nll, float(T)

    # Calibrate unknown_logit_threshold in [0.20, 0.34] balancing foreground recall & unknown rejection
    unk_fg, unk_bg = score_cos(unk_Z) if len(unk_Z) > 0 else (np.zeros((0, 9)), np.zeros((0,)))
    best_gamma, best_score = 0.27, -1e9
    for gamma in np.linspace(0.20, 0.34, 29):
        # Val accuracy
        v_all = np.concatenate([val_fg, val_bg[:, None], np.full((len(val_Z), 1), gamma)], axis=1) / best_T
        v_all -= v_all.max(axis=1, keepdims=True)
        vp = np.exp(v_all) / np.exp(v_all).sum(axis=1, keepdims=True)
        v_pred = np.argmax(vp, axis=1)
        fg_mask = y_idx < 9
        fg_acc = float(np.mean(v_pred[fg_mask] == y_idx[fg_mask]))
        bg_ok = float(np.mean(v_pred[~fg_mask] >= 9))
        if len(unk_Z) > 0:
            u_all = np.concatenate([unk_fg, unk_bg[:, None], np.full((len(unk_Z), 1), gamma)], axis=1) / best_T
            u_all -= u_all.max(axis=1, keepdims=True)
            up = np.exp(u_all) / np.exp(u_all).sum(axis=1, keepdims=True)
            u_rej = float(np.mean((np.argmax(up, axis=1) >= 9) | (np.max(up[:, :9], axis=1) < 0.35)))
        else:
            u_rej = 0.7
        obj = fg_acc + 0.5 * bg_ok + 0.5 * u_rej
        if obj > best_score:
            best_score, best_gamma = obj, float(round(gamma, 3))

    # Evaluate on held-out test split
    test_fg, test_bg = score_cos(test_Z)
    t_all = np.concatenate([test_fg, test_bg[:, None], np.full((len(test_Z), 1), best_gamma)], axis=1) / best_T
    t_all -= t_all.max(axis=1, keepdims=True)
    tp = np.exp(t_all) / np.exp(t_all).sum(axis=1, keepdims=True)
    t_idx = np.array([exp.ALL_KNOWN_CLASSES.index(lbl) for lbl in test_y])
    t_pred = np.argmax(tp, axis=1)
    t_fg_mask = t_idx < 9
    t_acc = float(np.mean(t_pred == t_idx))
    t_bg_non_alert = float(np.mean(t_pred[~t_fg_mask] >= 9))
    correct_fg_confs = tp[t_fg_mask & (t_pred == t_idx), t_idx[t_fg_mask & (t_pred == t_idx)]]
    med_conf = float(np.median(correct_fg_confs)) if len(correct_fg_confs) else 0.0
    p90_conf = float(np.percentile(correct_fg_confs, 90)) if len(correct_fg_confs) else 0.0

    # Export prototype_store.json & threshold_defaults.json
    CED_OUT_DIR.mkdir(parents=True, exist_ok=True)
    store_payload = {
        "_meta": {
            "version": "2.0.0",
            "backbone": "ced_tiny",
            "embedding_dim": 192,
            "sub_prototypes_per_class": 4,
            "embedding_mean": [round(float(x), 6) for x in emb_mean],
        },
        "prototypes": {
            c: [[round(float(v), 6) for v in row] for row in protos[c]]
            for c in exp.ALL_KNOWN_CLASSES
        },
    }
    (CED_OUT_DIR / "prototype_store.json").write_text(json.dumps(store_payload, indent=2), encoding="utf-8")

    th_payload = {
        "version": "1.0.0-ced-tiny-protonet-calibrated-2026-11-28",
        "distance_threshold": 0.80,
        "loudness_floor_dbfs": -50.0,
        "unknown_ratio_threshold": 0.92,
        "confidence_tiers": {"high": 0.8, "medium": 0.6, "low": 0.4},
        "modes": {
            "general": {"distance_threshold_delta": 0.0, "loudness_floor_delta_db": 0.0, "suppressed_classes": []},
            "focus": {"distance_threshold_delta": -0.03, "loudness_floor_delta_db": 2.0, "suppressed_classes": ["dog_barking"]},
            "sleep": {"distance_threshold_delta": -0.08, "loudness_floor_delta_db": 4.0, "suppressed_classes": ["water_running"]},
        },
        "softmax_temperature": round(best_T, 4),
        "unknown_logit_threshold": round(best_gamma, 4),
        "min_foreground_probability": 0.35,
    }
    (CED_OUT_DIR / "threshold_defaults.json").write_text(json.dumps(th_payload, indent=2), encoding="utf-8")

    print(
        f"CED-Tiny calibrated! raw_off={raw_off:.4f} -> cen_off={cen_off:.4f} | "
        f"T={best_T:.4f}, gamma={best_gamma:.3f} | "
        f"test_acc={t_acc*100:.1f}%, bg_non_alert={t_bg_non_alert*100:.1f}%, "
        f"fg_conf_median={med_conf*100:.1f}%, p90={p90_conf*100:.1f}%"
    )


if __name__ == "__main__":
    main()
