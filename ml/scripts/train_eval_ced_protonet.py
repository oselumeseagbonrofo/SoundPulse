from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import classification_report, confusion_matrix, silhouette_score

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ML_ROOT = PROJECT_ROOT / "ml"
SRC_ROOT = ML_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from soundpulse_ml import backbones  # noqa: E402  (registers shared torch site-packages)
from soundpulse_ml import protonet  # noqa: E402
from soundpulse_ml.contracts import load_contract_bundle  # noqa: E402
from soundpulse_ml.datasets import load_dataset_manifest, manifest_to_dataframe  # noqa: E402

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402


DEFAULT_SCRATCH_CACHE = (
    Path.home()
    / ".gemini"
    / "antigravity"
    / "brain"
    / "ed5e7279-46b0-40e2-b47c-210dd05eba7b"
    / "scratch"
    / "ced_mel_cache"
)
EVALUATION_MANIFEST_PATH = ML_ROOT / "data" / "curated" / "soundpulse_evaluation_manifest.v1.json"
EVALUATION_DIR = ML_ROOT / "evaluation"
ARTIFACT_DIR = ML_ROOT / "export" / "artifacts" / "generated" / "ced_tiny_protonet"
COMMON_CAPS = {"train": 128, "validation": 64, "test": 64}
RANDOM_SEED = 42


def cap_examples_per_class(frame: pd.DataFrame, split_name: str, seed: int = RANDOM_SEED) -> pd.DataFrame:
    split_frame = frame[frame["split"] == split_name].copy()
    max_examples = COMMON_CAPS.get(split_name)
    if max_examples is None or split_frame.empty:
        return split_frame.reset_index(drop=True)
    sampled_groups: list[pd.DataFrame] = []
    for _, class_frame in split_frame.sort_values(["class_slug", "clip_id"]).groupby("class_slug", sort=False):
        if len(class_frame) > max_examples:
            sampled_groups.append(class_frame.sample(n=max_examples, random_state=seed))
        else:
            sampled_groups.append(class_frame)
    return pd.concat(sampled_groups, ignore_index=True)


def load_cached_mels(
    manifest_path: Path,
    mel_cache_dir: Path,
    audio_dir: Path,
) -> tuple[pd.DataFrame, dict[str, torch.Tensor]]:
    manifest = load_dataset_manifest(manifest_path)
    df = manifest_to_dataframe(manifest)
    capped = pd.concat(
        [cap_examples_per_class(df, split_name) for split_name in ["train", "validation", "test"]],
        ignore_index=True,
    )

    mels: dict[str, torch.Tensor] = {}
    missing_rows = []
    for row in capped.to_dict(orient="records"):
        cache_path = mel_cache_dir / f"{row['clip_id']}.npy"
        if cache_path.exists():
            mels[row["clip_id"]] = torch.from_numpy(np.load(cache_path)).float()
        else:
            missing_rows.append(row)

    if missing_rows:
        print(f"Cache miss for {len(missing_rows)} clips; extracting from audio_dir={audio_dir}...", flush=True)
        mel_cache_dir.mkdir(parents=True, exist_ok=True)
        ced = backbones.load_ced_tiny_model()
        for row in missing_rows:
            parts = Path(row["relative_path"]).parts
            sub_path = Path(*parts[parts.index("raw") + 1 :]) if "raw" in parts else Path(row["relative_path"])
            audio_path = str((audio_dir / sub_path).resolve())
            wav = backbones._load_waveform(audio_path, target_sr=16000, min_samples=16000)
            with torch.inference_mode():
                wave_t = torch.from_numpy(wav).unsqueeze(0)
                mel = ced.amplitude_to_db(ced.mel_spectrogram(wave_t)).squeeze(0).cpu().float()
            np.save(mel_cache_dir / f"{row['clip_id']}.npy", mel.numpy())
            mels[row["clip_id"]] = mel

    return capped, mels


def l2_normalize_rows(x: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.normalize(x, p=2, dim=-1, eps=1e-12)


def extract_backbone_embeddings(
    encoder: backbones._CedEncoder,
    clip_ids: list[str],
    mels: dict[str, torch.Tensor],
    batch_size: int = 32,
) -> torch.Tensor:
    """Extract full-clip 192-d encoder embeddings matching original CedTinyForAudioClassification."""
    encoder.eval()
    max_len = encoder.maximal_allowed_length
    outputs: dict[str, torch.Tensor] = {}
    short_ids = sorted([cid for cid in clip_ids if mels[cid].shape[-1] <= max_len], key=lambda c: mels[c].shape[-1])
    long_ids = [cid for cid in clip_ids if mels[cid].shape[-1] > max_len]

    with torch.inference_mode():
        for start in range(0, len(short_ids), batch_size):
            chunk_ids = short_ids[start : start + batch_size]
            batch, lengths = protonet.pad_mel_batch([mels[cid] for cid in chunk_ids], multiple=16)
            emb = protonet.encode_ced_mels_masked(encoder, batch, lengths)
            for cid, vec in zip(chunk_ids, emb):
                outputs[cid] = vec.cpu()

        for cid in long_ids:
            hidden = encoder(mels[cid].unsqueeze(0))
            outputs[cid] = hidden.mean(dim=1).squeeze(0).cpu()

    return torch.stack([outputs[cid] for cid in clip_ids], dim=0)


def extract_protonet_embeddings(
    model: protonet.CedTinyProtoNet,
    clip_ids: list[str],
    mels: dict[str, torch.Tensor],
    batch_size: int = 32,
) -> torch.Tensor:
    model.eval()
    backbone_emb = extract_backbone_embeddings(model.encoder, clip_ids, mels, batch_size=batch_size)
    with torch.inference_mode():
        return model.head(backbone_emb)


def evaluate_embeddings_with_prototypes(
    support_emb: torch.Tensor,
    support_labels: torch.Tensor,
    query_emb: torch.Tensor,
    query_labels: torch.Tensor,
    class_names: list[str],
    *,
    l2_norm: bool = False,
) -> dict[str, Any]:
    num_classes = len(class_names)
    if l2_norm:
        sup = l2_normalize_rows(support_emb)
        qry = l2_normalize_rows(query_emb)
        protos = l2_normalize_rows(protonet.compute_prototypes(sup, support_labels, num_classes))
    else:
        sup = support_emb
        qry = query_emb
        protos = protonet.compute_prototypes(sup, support_labels, num_classes)

    dists_sq = protonet.squared_euclidean_distances(qry, protos)
    proto_loss = float(torch.nn.functional.cross_entropy(-dists_sq, query_labels).item())
    preds = dists_sq.argmin(dim=-1)
    min_dists = dists_sq.gather(1, preds.unsqueeze(1)).squeeze(1)

    y_true = [class_names[i] for i in query_labels.tolist()]
    y_pred = [class_names[i] for i in preds.tolist()]

    report = classification_report(y_true, y_pred, labels=class_names, output_dict=True, zero_division=0)
    aggregate = {
        "accuracy": round(float(report["accuracy"]), 4),
        "macro_precision": round(float(report["macro avg"]["precision"]), 4),
        "macro_recall": round(float(report["macro avg"]["recall"]), 4),
        "macro_f1": round(float(report["macro avg"]["f1-score"]), 4),
        "weighted_precision": round(float(report["weighted avg"]["precision"]), 4),
        "weighted_recall": round(float(report["weighted avg"]["recall"]), 4),
        "weighted_f1": round(float(report["weighted avg"]["f1-score"]), 4),
        "proto_ce_loss": round(proto_loss, 4),
    }
    per_class_recall = {slug: round(float(report[slug]["recall"]), 4) for slug in class_names}
    per_class_f1 = {slug: round(float(report[slug]["f1-score"]), 4) for slug in class_names}

    # Distance-space separation geometry metrics
    true_dists = dists_sq.gather(1, query_labels.unsqueeze(1)).squeeze(1)
    other_mask = torch.ones_like(dists_sq, dtype=torch.bool)
    other_mask.scatter_(1, query_labels.unsqueeze(1), False)
    nearest_wrong_dists = dists_sq.masked_fill(~other_mask, float("inf")).min(dim=1).values
    margins = nearest_wrong_dists - true_dists
    norm_margins = margins / (nearest_wrong_dists + true_dists + 1e-8)

    proto_pairwise = protonet.squared_euclidean_distances(protos, protos)
    off_diag = proto_pairwise[~torch.eye(num_classes, dtype=torch.bool)]
    mean_inter_proto = float(off_diag.mean().item())
    mean_intra = float(true_dists.mean().item())

    qry_np = qry.numpy()
    lbl_np = query_labels.numpy()
    sil_euc = float(silhouette_score(qry_np, lbl_np, metric="euclidean"))
    sil_cos = float(silhouette_score(qry_np, lbl_np, metric="cosine"))

    geometry = {
        "mean_intra_sq_dist": round(mean_intra, 4),
        "mean_nearest_wrong_sq_dist": round(float(nearest_wrong_dists.mean().item()), 4),
        "mean_margin": round(float(margins.mean().item()), 4),
        "mean_normalized_margin": round(float(norm_margins.mean().item()), 4),
        "mean_inter_prototype_sq_dist": round(mean_inter_proto, 4),
        "fisher_separation_ratio": round(mean_inter_proto / max(mean_intra, 1e-8), 4),
        "silhouette_euclidean": round(sil_euc, 4),
        "silhouette_cosine": round(sil_cos, 4),
    }

    cm = confusion_matrix(y_true, y_pred, labels=class_names).tolist()
    return {
        "aggregate_metrics": aggregate,
        "per_class_recall": per_class_recall,
        "per_class_f1": per_class_f1,
        "geometry": geometry,
        "confusion_matrix": cm,
        "predictions": {
            "true_labels": y_true,
            "predicted_labels": y_pred,
            "min_sq_distances": [round(float(v), 6) for v in min_dists.tolist()],
            "true_sq_distances": [round(float(v), 6) for v in true_dists.tolist()],
            "nearest_wrong_sq_distances": [round(float(v), 6) for v in nearest_wrong_dists.tolist()],
            "margins": [round(float(v), 6) for v in margins.tolist()],
        },
    }


def evaluate_k_shot_grid(
    support_pool_emb: torch.Tensor,
    support_pool_labels: torch.Tensor,
    query_emb: torch.Tensor,
    query_labels: torch.Tensor,
    class_names: list[str],
    shots_list: list[int],
    *,
    num_trials: int = 50,
    l2_norm: bool = False,
    seed: int = RANDOM_SEED,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    num_classes = len(class_names)
    cls_indices = {c: np.where(support_pool_labels.numpy() == c)[0] for c in range(num_classes)}

    results: dict[str, Any] = {}
    for k in shots_list:
        accs, f1s = [], []
        for _ in range(num_trials):
            picked_idx = []
            picked_lbl = []
            for c in range(num_classes):
                pool = cls_indices[c]
                replace = len(pool) < k
                chosen = rng.choice(pool, size=k, replace=replace)
                picked_idx.extend(chosen.tolist())
                picked_lbl.extend([c] * k)
            sup_k = support_pool_emb[picked_idx]
            lbl_k = torch.tensor(picked_lbl, dtype=torch.long)
            if l2_norm:
                sup_k = l2_normalize_rows(sup_k)
                qry = l2_normalize_rows(query_emb)
                protos = l2_normalize_rows(protonet.compute_prototypes(sup_k, lbl_k, num_classes))
            else:
                qry = query_emb
                protos = protonet.compute_prototypes(sup_k, lbl_k, num_classes)
            preds = protonet.squared_euclidean_distances(qry, protos).argmin(dim=-1)
            y_true = [class_names[i] for i in query_labels.tolist()]
            y_pred = [class_names[i] for i in preds.tolist()]
            rep = classification_report(y_true, y_pred, labels=class_names, output_dict=True, zero_division=0)
            accs.append(float(rep["accuracy"]))
            f1s.append(float(rep["macro avg"]["f1-score"]))

        results[str(k)] = {
            "accuracy_mean": round(float(np.mean(accs)), 4),
            "accuracy_std": round(float(np.std(accs)), 4),
            "macro_f1_mean": round(float(np.mean(f1s)), 4),
            "macro_f1_std": round(float(np.std(f1s)), 4),
        }
    return results


def sample_episode_indices(
    rng: np.random.Generator,
    class_to_indices: dict[int, np.ndarray],
    class_ids: list[int],
    n_support: int,
    n_query: int,
) -> tuple[list[int], list[int], list[int], list[int]]:
    sup_idx, sup_lbl, qry_idx, qry_lbl = [], [], [], []
    for new_lbl, cls_id in enumerate(class_ids):
        pool = class_to_indices[cls_id]
        need = n_support + n_query
        chosen = rng.choice(pool, size=need, replace=len(pool) < need)
        sup_idx.extend(chosen[:n_support].tolist())
        qry_idx.extend(chosen[n_support:].tolist())
        sup_lbl.extend([new_lbl] * n_support)
        qry_lbl.extend([new_lbl] * n_query)
    return sup_idx, sup_lbl, qry_idx, qry_lbl


def sample_train_mel(mel: torch.Tensor, max_frames: int, rng: np.random.Generator) -> torch.Tensor:
    n_frames = mel.shape[-1]
    if n_frames <= max_frames:
        return mel
    frame_energy = mel.mean(dim=0).numpy()
    step = max(1, max_frames // 8)
    starts = np.arange(0, n_frames - max_frames + 1, step)
    scores = np.array([frame_energy[s : s + max_frames].mean() for s in starts])
    top_starts = starts[scores >= np.median(scores)]
    start = int(rng.choice(top_starts if len(top_starts) > 0 else starts))
    return mel[:, start : start + max_frames]


def train_head_only_protonet(
    train_emb: torch.Tensor,
    train_labels: torch.Tensor,
    val_emb: torch.Tensor,
    val_labels: torch.Tensor,
    class_names: list[str],
    *,
    episodes: int = 300,
    n_support: int = 5,
    n_query: int = 5,
    lr: float = 1e-3,
    seed: int = RANDOM_SEED,
) -> tuple[protonet.ProtoNetFewShotHead, list[dict[str, Any]]]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    head = protonet.ProtoNetFewShotHead()
    optimizer = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=episodes, eta_min=lr * 0.1)

    num_classes = len(class_names)
    class_ids = list(range(num_classes))
    class_to_indices = {c: np.where(train_labels.numpy() == c)[0] for c in class_ids}

    best_state = copy.deepcopy(head.state_dict())
    best_score = (-1.0, float("inf"))
    history: list[dict[str, Any]] = []

    for ep in range(1, episodes + 1):
        head.train()
        sup_idx, sup_lbl, qry_idx, qry_lbl = sample_episode_indices(rng, class_to_indices, class_ids, n_support, n_query)
        sup_proj = head(train_emb[sup_idx])
        qry_proj = head(train_emb[qry_idx])
        loss, ep_acc = protonet.protonet_episode_loss(
            sup_proj,
            torch.tensor(sup_lbl, dtype=torch.long),
            qry_proj,
            torch.tensor(qry_lbl, dtype=torch.long),
            num_classes,
        )
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if ep % 15 == 0 or ep == episodes:
            head.eval()
            with torch.inference_mode():
                tr_p = head(train_emb)
                va_p = head(val_emb)
            val_res = evaluate_embeddings_with_prototypes(tr_p, train_labels, va_p, val_labels, class_names, l2_norm=False)
            m = val_res["aggregate_metrics"]
            g = val_res["geometry"]
            history.append(
                {
                    "episode": ep,
                    "train_ep_loss": round(float(loss.item()), 4),
                    "train_ep_acc": round(ep_acc, 4),
                    "val_accuracy": m["accuracy"],
                    "val_macro_f1": m["macro_f1"],
                    "val_proto_ce_loss": m["proto_ce_loss"],
                    "val_fisher_ratio": g["fisher_separation_ratio"],
                }
            )
            score = (m["macro_f1"], -m["proto_ce_loss"])
            if score > best_score:
                best_score = score
                best_state = copy.deepcopy(head.state_dict())

    head.load_state_dict(best_state)
    head.eval()
    return head, history


def train_joint_protonet(
    train_ids: list[str],
    train_labels: torch.Tensor,
    val_ids: list[str],
    val_labels: torch.Tensor,
    mels: dict[str, torch.Tensor],
    class_names: list[str],
    *,
    episodes: int = 80,
    n_support: int = 5,
    n_query: int = 5,
    backbone_lr: float = 3e-5,
    head_lr: float = 5e-4,
    eval_every: int = 10,
    max_train_frames: int = 1008,
    seed: int = RANDOM_SEED,
) -> tuple[protonet.CedTinyProtoNet, list[dict[str, Any]]]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    ced_model = backbones.load_ced_tiny_model()
    model = protonet.CedTinyProtoNet(ced_model)

    optimizer = torch.optim.AdamW(
        [
            {"params": model.encoder.parameters(), "lr": backbone_lr},
            {"params": model.head.parameters(), "lr": head_lr},
        ],
        weight_decay=1e-2,
    )

    def _lr_lambda_backbone(step: int) -> float:
        warmup = max(1, min(10, episodes // 5))
        if step < warmup:
            return float(step) / float(warmup)
        progress = float(step - warmup) / float(max(1, episodes - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    def _lr_lambda_head(step: int) -> float:
        warmup = max(1, min(5, episodes // 10))
        if step < warmup:
            return float(step + 1) / float(warmup)
        progress = float(step - warmup) / float(max(1, episodes - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, [_lr_lambda_backbone, _lr_lambda_head])

    num_classes = len(class_names)
    class_ids = list(range(num_classes))
    class_to_indices = {c: np.where(train_labels.numpy() == c)[0] for c in class_ids}

    best_state = copy.deepcopy(model.state_dict())
    best_score = (-1.0, float("inf"))
    history: list[dict[str, Any]] = []

    def _eval_val(ep: int, ep_loss: float | None, ep_acc: float | None, elapsed_s: float) -> None:
        tr_emb = extract_protonet_embeddings(model, train_ids, mels)
        va_emb = extract_protonet_embeddings(model, val_ids, mels)
        val_res = evaluate_embeddings_with_prototypes(tr_emb, train_labels, va_emb, val_labels, class_names, l2_norm=False)
        m = val_res["aggregate_metrics"]
        g = val_res["geometry"]
        entry = {
            "episode": ep,
            "elapsed_s": round(elapsed_s, 1),
            "train_ep_loss": None if ep_loss is None else round(ep_loss, 4),
            "train_ep_acc": None if ep_acc is None else round(ep_acc, 4),
            "val_accuracy": m["accuracy"],
            "val_macro_f1": m["macro_f1"],
            "val_proto_ce_loss": m["proto_ce_loss"],
            "val_fisher_ratio": g["fisher_separation_ratio"],
            "val_mean_margin": g["mean_margin"],
            "val_silhouette_euclidean": g["silhouette_euclidean"],
        }
        history.append(entry)
        print(
            f"[Joint ProtoNet ep {ep:3d}/{episodes}] "
            f"val_acc={m['accuracy']:.4f} val_f1={m['macro_f1']:.4f} "
            f"val_loss={m['proto_ce_loss']:.4f} fisher={g['fisher_separation_ratio']:.3f} "
            f"({elapsed_s:.1f}s)",
            flush=True,
        )
        nonlocal best_score, best_state
        if ep > 0:
            score = (m["macro_f1"], -m["proto_ce_loss"])
            if score > best_score:
                best_score = score
                best_state = copy.deepcopy(model.state_dict())

    t0 = time.time()
    _eval_val(0, None, None, 0.0)

    for ep in range(1, episodes + 1):
        model.set_train_mode(train_backbone=True)
        sup_idx, sup_lbl, qry_idx, qry_lbl = sample_episode_indices(rng, class_to_indices, class_ids, n_support, n_query)

        all_idx = sup_idx + qry_idx
        episode_mels = [
            protonet.apply_spec_augment(sample_train_mel(mels[train_ids[idx]], max_train_frames, rng))
            for idx in all_idx
        ]
        batch_mels, batch_lengths = protonet.pad_mel_batch(episode_mels, multiple=16)

        embeddings = model.encode_batch_mels(batch_mels, batch_lengths)
        n_sup_total = len(sup_idx)
        sup_emb = embeddings[:n_sup_total]
        qry_emb = embeddings[n_sup_total:]

        loss, ep_acc = protonet.protonet_episode_loss(
            sup_emb,
            torch.tensor(sup_lbl, dtype=torch.long),
            qry_emb,
            torch.tensor(qry_lbl, dtype=torch.long),
            num_classes,
        )
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()

        if ep % eval_every == 0 or ep == episodes:
            _eval_val(ep, float(loss.item()), ep_acc, time.time() - t0)

    model.load_state_dict(best_state)
    model.eval()
    return model, history


def compute_2d_projections(emb: torch.Tensor, seed: int = RANDOM_SEED) -> dict[str, list[list[float]]]:
    arr = emb.numpy()
    pca = PCA(n_components=2, random_state=seed).fit_transform(arr)
    tsne = TSNE(n_components=2, perplexity=30, init="pca", learning_rate="auto", random_state=seed).fit_transform(arr)
    return {
        "pca": [[round(float(x), 4), round(float(y), 4)] for x, y in pca],
        "tsne": [[round(float(x), 4), round(float(y), 4)] for x, y in tsne],
    }


def run_novel_holdout_experiment(args: argparse.Namespace, all_class_order: list[str]) -> None:
    novel_classes = [c for c in all_class_order if c in set(args.novel_classes)]
    base_classes = [c for c in all_class_order if c not in set(args.novel_classes)]
    if len(base_classes) < 2 or len(novel_classes) < 2:
        raise ValueError("Need at least 2 base classes and 2 novel classes for holdout experiment.")

    df, mels = load_cached_mels(args.manifest, args.mel_cache_dir, args.audio_dir)

    def _subset(split_name: str, classes: list[str]) -> tuple[list[str], torch.Tensor]:
        mapping = {slug: i for i, slug in enumerate(classes)}
        sub = df[(df["split"] == split_name) & (df["class_slug"].isin(classes))].reset_index(drop=True)
        return sub["clip_id"].tolist(), torch.tensor([mapping[s] for s in sub["class_slug"]], dtype=torch.long)

    base_tr_ids, base_tr_lbl = _subset("train", base_classes)
    base_va_ids, base_va_lbl = _subset("validation", base_classes)
    nov_tr_ids, nov_tr_lbl = _subset("train", novel_classes)
    nov_te_ids, nov_te_lbl = _subset("test", novel_classes)

    print(
        f"Novel-class holdout: base_classes={base_classes} ({len(base_tr_ids)} train) | "
        f"novel_classes={novel_classes} ({len(nov_te_ids)} test)",
        flush=True,
    )
    base_ced = backbones.load_ced_tiny_model()
    fr_nov_tr = extract_backbone_embeddings(base_ced.encoder, nov_tr_ids, mels)
    fr_nov_te = extract_backbone_embeddings(base_ced.encoder, nov_te_ids, mels)
    fr_base_tr = extract_backbone_embeddings(base_ced.encoder, base_tr_ids, mels)
    fr_base_va = extract_backbone_embeddings(base_ced.encoder, base_va_ids, mels)

    head_only, _ = train_head_only_protonet(
        fr_base_tr, base_tr_lbl, fr_base_va, base_va_lbl, base_classes,
        episodes=180, n_support=args.n_support, n_query=args.n_query, seed=args.seed,
    )
    with torch.inference_mode():
        ho_nov_tr, ho_nov_te = head_only(fr_nov_tr), head_only(fr_nov_te)

    joint_model, joint_hist = train_joint_protonet(
        base_tr_ids, base_tr_lbl, base_va_ids, base_va_lbl, mels, base_classes,
        episodes=args.episodes, n_support=args.n_support, n_query=args.n_query,
        backbone_lr=args.backbone_lr, head_lr=args.head_lr, eval_every=args.eval_every, seed=args.seed,
    )
    jn_nov_tr = extract_protonet_embeddings(joint_model, nov_tr_ids, mels)
    jn_nov_te = extract_protonet_embeddings(joint_model, nov_te_ids, mels)

    shots = [1, 3, 5, 10]
    results = {
        "base_classes": base_classes,
        "novel_classes": novel_classes,
        "novel_test_support": len(nov_te_ids),
        "history": joint_hist,
        "models": {
            "frozen_l2_baseline": {
                "full_support": evaluate_embeddings_with_prototypes(fr_nov_tr, nov_tr_lbl, fr_nov_te, nov_te_lbl, novel_classes, l2_norm=True),
                "k_shot": evaluate_k_shot_grid(fr_nov_tr, nov_tr_lbl, fr_nov_te, nov_te_lbl, novel_classes, shots, num_trials=100, l2_norm=True, seed=args.seed),
            },
            "head_only_protonet": {
                "full_support": evaluate_embeddings_with_prototypes(ho_nov_tr, nov_tr_lbl, ho_nov_te, nov_te_lbl, novel_classes, l2_norm=False),
                "k_shot": evaluate_k_shot_grid(ho_nov_tr, nov_tr_lbl, ho_nov_te, nov_te_lbl, novel_classes, shots, num_trials=100, l2_norm=False, seed=args.seed),
            },
            "joint_protonet": {
                "full_support": evaluate_embeddings_with_prototypes(jn_nov_tr, nov_tr_lbl, jn_nov_te, nov_te_lbl, novel_classes, l2_norm=False),
                "k_shot": evaluate_k_shot_grid(jn_nov_tr, nov_tr_lbl, jn_nov_te, nov_te_lbl, novel_classes, shots, num_trials=100, l2_norm=False, seed=args.seed),
            },
        },
    }
    out_path = EVALUATION_DIR / "ced_tiny_protonet_novel_split_summary.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved novel-class holdout summary to {out_path}", flush=True)


def write_markdown_report(summary: dict[str, Any], output_path: Path) -> None:
    models = summary["models"]
    order = ["frozen_l2_baseline", "frozen_raw_euclidean", "head_only_protonet", "joint_protonet"]
    names = {
        "frozen_l2_baseline": "Frozen CED-Tiny (L2 Baseline)",
        "frozen_raw_euclidean": "Frozen CED-Tiny (Raw Euclidean)",
        "head_only_protonet": "Head-Only ProtoNet",
        "joint_protonet": "Joint ProtoNet (Backbone + Head)",
    }

    lines = [
        "# CED-Tiny Prototypical Network Experiment",
        "",
        "## Protocol",
        "",
        f"- Manifest: `{summary['manifest_path']}`",
        f"- Shared caps: train={COMMON_CAPS['train']}, validation={COMMON_CAPS['validation']}, test={COMMON_CAPS['test']}",
        f"- Split counts: train={summary['split_counts']['train']}, validation={summary['split_counts']['validation']}, test={summary['split_counts']['test']}",
        f"- Joint training: {summary['config']['episodes']} episodes ({summary['config']['n_support']}-shot support, {summary['config']['n_query']} query per class)",
        "- Model selection: Best validation Macro F1 (test split held out strictly until final evaluation)",
        "",
        "## Aggregate Test Comparison (n=510)",
        "",
        "| Model | Accuracy | Macro F1 | Macro Recall | Macro Precision | Fisher Ratio | Silhouette (Eucl.) | Mean Margin |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key in order:
        m = models[key]["test"]["aggregate_metrics"]
        g = models[key]["test"]["geometry"]
        lines.append(
            f"| {names[key]} | {m['accuracy']:.4f} | {m['macro_f1']:.4f} | {m['macro_recall']:.4f} | "
            f"{m['macro_precision']:.4f} | {g['fisher_separation_ratio']:.4f} | "
            f"{g['silhouette_euclidean']:.4f} | {g['mean_margin']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## Few-Shot K-Shot Test Evaluation (50 random support trials per K)",
            "",
            "| Model | 1-Shot Acc | 1-Shot F1 | 3-Shot Acc | 3-Shot F1 | 5-Shot Acc | 5-Shot F1 | 10-Shot Acc | 10-Shot F1 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for key in order:
        ks = models[key]["k_shot"]
        lines.append(
            f"| {names[key]} | "
            f"{ks['1']['accuracy_mean']:.4f} | {ks['1']['macro_f1_mean']:.4f} | "
            f"{ks['3']['accuracy_mean']:.4f} | {ks['3']['macro_f1_mean']:.4f} | "
            f"{ks['5']['accuracy_mean']:.4f} | {ks['5']['macro_f1_mean']:.4f} | "
            f"{ks['10']['accuracy_mean']:.4f} | {ks['10']['macro_f1_mean']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## Per-Class Test Recall",
            "",
            "| Class | " + " | ".join(names[k] for k in order) + " | Delta (Joint - L2 Baseline) |",
            "| --- | " + " | ".join(["---:"] * len(order)) + " | ---: |",
        ]
    )
    for slug in summary["class_order"]:
        vals = [models[k]["test"]["per_class_recall"][slug] for k in order]
        delta = vals[-1] - vals[0]
        sign = "+" if delta >= 0 else ""
        lines.append(f"| {slug} | " + " | ".join(f"{v:.4f}" for v in vals) + f" | {sign}{delta:.4f} |")

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate joint ProtoNet vs frozen CED-Tiny baseline.")
    parser.add_argument("--manifest", type=Path, default=EVALUATION_MANIFEST_PATH)
    parser.add_argument("--mel-cache-dir", type=Path, default=DEFAULT_SCRATCH_CACHE)
    parser.add_argument("--audio-dir", type=Path, default=Path("G:/My Drive/SoundPulse/data/raw"))
    parser.add_argument("--episodes", type=int, default=80)
    parser.add_argument("--n-support", type=int, default=5)
    parser.add_argument("--n-query", type=int, default=5)
    parser.add_argument("--backbone-lr", type=float, default=3e-5)
    parser.add_argument("--head-lr", type=float, default=5e-4)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    parser.add_argument(
        "--novel-classes",
        nargs="*",
        default=[],
        help="Optional held-out novel class slugs excluded from training for unseen-class few-shot evaluation.",
    )
    args = parser.parse_args()

    contracts = load_contract_bundle()
    all_class_order = contracts.class_slugs
    if args.novel_classes:
        unknown = [c for c in args.novel_classes if c not in all_class_order]
        if unknown:
            raise ValueError(f"Unknown novel class slugs: {unknown}")
        run_novel_holdout_experiment(args, all_class_order)
        return

    class_order = all_class_order
    slug_to_idx = {slug: i for i, slug in enumerate(class_order)}

    df, mels = load_cached_mels(args.manifest, args.mel_cache_dir, args.audio_dir)

    splits: dict[str, tuple[list[str], torch.Tensor]] = {}
    for split_name in ["train", "validation", "test"]:
        sub = df[df["split"] == split_name].reset_index(drop=True)
        clip_ids = sub["clip_id"].tolist()
        labels = torch.tensor([slug_to_idx[s] for s in sub["class_slug"].tolist()], dtype=torch.long)
        splits[split_name] = (clip_ids, labels)

    train_ids, train_labels = splits["train"]
    val_ids, val_labels = splits["validation"]
    test_ids, test_labels = splits["test"]
    print(f"Loaded mels: train={len(train_ids)}, validation={len(val_ids)}, test={len(test_ids)}", flush=True)

    # 1. Frozen pretrained CED-Tiny baselines
    print("\n[1/3] Extracting frozen CED-Tiny embeddings...", flush=True)
    base_ced = backbones.load_ced_tiny_model()
    frozen_tr = extract_backbone_embeddings(base_ced.encoder, train_ids, mels)
    frozen_va = extract_backbone_embeddings(base_ced.encoder, val_ids, mels)
    frozen_te = extract_backbone_embeddings(base_ced.encoder, test_ids, mels)

    frozen_l2_test = evaluate_embeddings_with_prototypes(
        frozen_tr, train_labels, frozen_te, test_labels, class_order, l2_norm=True
    )
    frozen_raw_test = evaluate_embeddings_with_prototypes(
        frozen_tr, train_labels, frozen_te, test_labels, class_order, l2_norm=False
    )
    print(
        f"Frozen L2 Baseline  -> test_acc={frozen_l2_test['aggregate_metrics']['accuracy']:.4f}, "
        f"macro_f1={frozen_l2_test['aggregate_metrics']['macro_f1']:.4f}",
        flush=True,
    )
    print(
        f"Frozen Raw Eucl.    -> test_acc={frozen_raw_test['aggregate_metrics']['accuracy']:.4f}, "
        f"macro_f1={frozen_raw_test['aggregate_metrics']['macro_f1']:.4f}",
        flush=True,
    )

    # 2. Head-only ProtoNet control
    print("\n[2/3] Training Head-Only ProtoNet (frozen backbone)...", flush=True)
    head_only, head_history = train_head_only_protonet(
        frozen_tr,
        train_labels,
        frozen_va,
        val_labels,
        class_order,
        episodes=180,
        n_support=args.n_support,
        n_query=args.n_query,
        seed=args.seed,
    )
    with torch.inference_mode():
        head_tr = head_only(frozen_tr)
        head_te = head_only(frozen_te)
    head_only_test = evaluate_embeddings_with_prototypes(
        head_tr, train_labels, head_te, test_labels, class_order, l2_norm=False
    )
    print(
        f"Head-Only ProtoNet  -> test_acc={head_only_test['aggregate_metrics']['accuracy']:.4f}, "
        f"macro_f1={head_only_test['aggregate_metrics']['macro_f1']:.4f}",
        flush=True,
    )

    # 3. Joint ProtoNet (backbone + few-shot head trained together)
    print("\n[3/3] Training Joint ProtoNet (CED-Tiny backbone + few-shot head)...", flush=True)
    joint_model, joint_history = train_joint_protonet(
        train_ids,
        train_labels,
        val_ids,
        val_labels,
        mels,
        class_order,
        episodes=args.episodes,
        n_support=args.n_support,
        n_query=args.n_query,
        backbone_lr=args.backbone_lr,
        head_lr=args.head_lr,
        eval_every=args.eval_every,
        seed=args.seed,
    )
    joint_tr = extract_protonet_embeddings(joint_model, train_ids, mels)
    joint_te = extract_protonet_embeddings(joint_model, test_ids, mels)
    joint_test = evaluate_embeddings_with_prototypes(
        joint_tr, train_labels, joint_te, test_labels, class_order, l2_norm=False
    )
    joint_l2_test = evaluate_embeddings_with_prototypes(
        joint_tr, train_labels, joint_te, test_labels, class_order, l2_norm=True
    )
    print(
        f"Joint ProtoNet      -> test_acc={joint_test['aggregate_metrics']['accuracy']:.4f}, "
        f"macro_f1={joint_test['aggregate_metrics']['macro_f1']:.4f}",
        flush=True,
    )

    # 4. K-shot few-shot evaluation and 2D projections on held-out test set
    shots_list = [1, 3, 5, 10]
    models_bundle = {
        "frozen_l2_baseline": (frozen_tr, frozen_te, True, frozen_l2_test, []),
        "frozen_raw_euclidean": (frozen_tr, frozen_te, False, frozen_raw_test, []),
        "head_only_protonet": (head_tr, head_te, False, head_only_test, head_history),
        "joint_protonet": (joint_tr, joint_te, False, joint_test, joint_history),
    }

    summary_models: dict[str, Any] = {}
    for key, (tr_e, te_e, is_l2, test_res, hist) in models_bundle.items():
        k_shot = evaluate_k_shot_grid(
            tr_e, train_labels, te_e, test_labels, class_order, shots_list, l2_norm=is_l2, seed=args.seed
        )
        summary_models[key] = {
            "test": test_res,
            "k_shot": k_shot,
            "history": hist,
        }

    # Save checkpoint & predictions
    EVALUATION_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(joint_model.state_dict(), ARTIFACT_DIR / "ced_tiny_joint_protonet_best.pt")

    pred_rows = []
    test_sub = df[df["split"] == "test"].reset_index(drop=True)
    for idx, row in test_sub.iterrows():
        item: dict[str, Any] = {
            "clip_id": row["clip_id"],
            "true_label": row["class_slug"],
        }
        for key in models_bundle:
            p = summary_models[key]["test"]["predictions"]
            item[f"{key}_pred"] = p["predicted_labels"][idx]
            item[f"{key}_dist"] = p["min_sq_distances"][idx]
            item[f"{key}_margin"] = p["margins"][idx]
        pred_rows.append(item)
    pd.DataFrame(pred_rows).to_csv(EVALUATION_DIR / "ced_tiny_protonet_predictions.csv", index=False)

    # Save 2D coordinates for before/after embedding visualization
    projections = {
        "test_clip_ids": test_ids,
        "test_labels": [class_order[i] for i in test_labels.tolist()],
        "frozen_l2_baseline": compute_2d_projections(l2_normalize_rows(frozen_te), seed=args.seed),
        "head_only_protonet": compute_2d_projections(head_te, seed=args.seed),
        "joint_protonet": compute_2d_projections(joint_te, seed=args.seed),
    }

    summary = {
        "manifest_path": str(args.manifest.relative_to(PROJECT_ROOT)),
        "class_order": class_order,
        "split_counts": {"train": len(train_ids), "validation": len(val_ids), "test": len(test_ids)},
        "config": {
            "episodes": args.episodes,
            "n_support": args.n_support,
            "n_query": args.n_query,
            "backbone_lr": args.backbone_lr,
            "head_lr": args.head_lr,
            "eval_every": args.eval_every,
            "seed": args.seed,
        },
        "models": summary_models,
        "joint_protonet_l2_eval": joint_l2_test["aggregate_metrics"],
        "projections_2d": projections,
    }

    summary_path = EVALUATION_DIR / "ced_tiny_protonet_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_markdown_report(summary, EVALUATION_DIR / "ced_tiny_protonet_report.md")
    print(f"\nSaved summary to {summary_path}", flush=True)


if __name__ == "__main__":
    main()
