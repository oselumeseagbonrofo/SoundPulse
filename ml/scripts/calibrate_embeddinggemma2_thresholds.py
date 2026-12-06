from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report

CURRENT_DIR = Path(__file__).resolve().parent
ML_ROOT = CURRENT_DIR.parent
PROJECT_ROOT = ML_ROOT.parent
SRC_ROOT = ML_ROOT / "src"
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import evaluate_same_cap_backbones as same_cap
from soundpulse_ml.backbones import (
    EMBEDDING_GEMMA_2_LITERT_DIR,
    extract_embeddinggemma2_audio_embedding,
    load_embeddinggemma2_audio_model,
)


CONTRACTS_DIR = PROJECT_ROOT / "packages" / "shared_contracts" / "v1"
OUTPUT_THRESHOLDS_PATH = CONTRACTS_DIR / "embeddinggemma2_threshold_defaults.json"
OUTPUT_SUMMARY_PATH = ML_ROOT / "evaluation" / "embeddinggemma2_threshold_calibration_summary.json"
CACHE_PATH = EMBEDDING_GEMMA_2_LITERT_DIR / "embedding_cache.npz"
PROTOTYPE_STORE_PATH = EMBEDDING_GEMMA_2_LITERT_DIR / "prototype_store.json"


def _score_clip(embedding: np.ndarray, prototypes: dict[str, np.ndarray]) -> dict[str, Any]:
    emb = same_cap.l2_normalize(embedding)
    ordered = sorted(
        ((slug, float(np.sum((emb - proto) ** 2))) for slug, proto in prototypes.items()),
        key=lambda item: item[1],
    )
    best_label, best_distance = ordered[0]
    second_distance = ordered[1][1] if len(ordered) > 1 else ordered[0][1]
    ratio = best_distance / max(second_distance, 1e-12)
    return {
        "top_label": best_label,
        "best_distance": best_distance,
        "second_distance": second_distance,
        "distance_ratio": ratio,
    }


def _evaluate_split(
    frame: pd.DataFrame,
    embeddings: dict[str, np.ndarray],
    prototypes: dict[str, np.ndarray],
    distance_threshold: float | None = None,
    unknown_ratio_threshold: float | None = None,
) -> dict[str, Any]:
    y_true: list[str] = []
    y_pred: list[str] = []
    rows: list[dict[str, Any]] = []
    for row in frame.to_dict(orient="records"):
        cid = str(row["clip_id"])
        true_label = str(row["class_slug"])
        scored = _score_clip(embeddings[cid], prototypes)
        pred_label = str(scored["top_label"])
        if distance_threshold is not None and scored["best_distance"] > distance_threshold:
            pred_label = "unknown"
        elif unknown_ratio_threshold is not None and scored["distance_ratio"] >= unknown_ratio_threshold:
            pred_label = "unknown"
        y_true.append(true_label)
        y_pred.append(pred_label)
        rows.append({**scored, "clip_id": cid, "true_label": true_label, "pred_label": pred_label})

    report = classification_report(
        y_true,
        y_pred,
        labels=same_cap.CLASS_ORDER,
        output_dict=True,
        zero_division=0,
    )
    metrics = {
        "accuracy": round(
            float(sum(1 for t, p in zip(y_true, y_pred) if t == p) / max(len(y_true), 1)),
            4,
        ),
        "macro_precision": round(float(report["macro avg"]["precision"]), 4),
        "macro_recall": round(float(report["macro avg"]["recall"]), 4),
        "macro_f1": round(float(report["macro avg"]["f1-score"]), 4),
        "weighted_precision": round(float(report["weighted avg"]["precision"]), 4),
        "weighted_recall": round(float(report["weighted avg"]["recall"]), 4),
        "weighted_f1": round(float(report["weighted avg"]["f1-score"]), 4),
    }
    per_class_recall = {
        slug: round(float(report[slug]["recall"]), 4)
        for slug in same_cap.CLASS_ORDER
    }
    unknown_rate = round(float(sum(1 for p in y_pred if p == "unknown") / max(len(y_pred), 1)), 4)
    return {
        "support": len(y_pred),
        "unknown_rate": unknown_rate,
        "metrics": metrics,
        "per_class_recall": per_class_recall,
        "rows": rows,
    }


def main() -> int:
    manifest_path = (
        same_cap.EVALUATION_MANIFEST_PATH
        if same_cap.EVALUATION_MANIFEST_PATH.exists()
        else same_cap.CURATED_MANIFEST_PATH
    )
    frame = same_cap.load_capped_manifest_frame(
        manifest_path,
        audio_dir=Path("G:/My Drive/SoundPulse/data/raw"),
        splits=("train", "validation", "test"),
    )

    def _make_worker() -> Callable[[str], np.ndarray]:
        model = load_embeddinggemma2_audio_model(num_threads=2)
        return lambda audio_path: extract_embeddinggemma2_audio_embedding(model, audio_path)

    cached = same_cap.extract_embeddings_for_records(
        frame.to_dict(orient="records"),
        name="calibration",
        extractor_factory=_make_worker,
        cache_path=CACHE_PATH,
        num_workers=4,
        prefetch_workers=6,
        checkpoint_every=50,
    )

    train_frame = frame[frame["split"] == "train"].reset_index(drop=True)
    val_frame = frame[frame["split"] == "validation"].reset_index(drop=True)
    test_frame = frame[frame["split"] == "test"].reset_index(drop=True)

    prototypes: dict[str, np.ndarray] = {}
    for slug, group in train_frame.groupby("class_slug"):
        stacked = np.stack([same_cap.l2_normalize(cached[str(cid)]) for cid in group["clip_id"]], axis=0)
        prototypes[str(slug)] = same_cap.l2_normalize(stacked.mean(axis=0))

    PROTOTYPE_STORE_PATH.parent.mkdir(parents=True, exist_ok=True)
    ordered_prototypes = {slug: prototypes[slug].tolist() for slug in same_cap.CLASS_ORDER if slug in prototypes}
    PROTOTYPE_STORE_PATH.write_text(json.dumps(ordered_prototypes, indent=2) + "\n", encoding="utf-8")

    val_baseline = _evaluate_split(val_frame, cached, prototypes)
    correct_rows = [r for r in val_baseline["rows"] if r["top_label"] == r["true_label"]]
    if correct_rows:
        distances = np.array([r["best_distance"] for r in correct_rows], dtype=np.float64)
        ratios = np.array([r["distance_ratio"] for r in correct_rows], dtype=np.float64)
        distance_threshold = round(float(np.quantile(distances, 0.92)), 4)
        raw_ratio = float(np.quantile(ratios, 0.95))
        unknown_ratio_threshold = round(min(max(raw_ratio, 0.88), 0.96), 4)
    else:
        distance_threshold = 0.85
        unknown_ratio_threshold = 0.92

    threshold_payload = {
        "version": "1.0.0",
        "calibration_note": "embeddinggemma2-audio-litert-val-calibrated-2026-11-26",
        "distance_threshold": distance_threshold,
        "loudness_floor_dbfs": -50.0,
        "unknown_ratio_threshold": unknown_ratio_threshold,
        "confidence_tiers": {"high": 0.8, "medium": 0.6, "low": 0.4},
        "modes": {
            "general": {
                "distance_threshold_delta": 0.0,
                "loudness_floor_delta_db": 0.0,
                "suppressed_classes": [],
            },
            "focus": {
                "distance_threshold_delta": -0.03,
                "loudness_floor_delta_db": 2.0,
                "suppressed_classes": ["dog_barking"],
            },
            "sleep": {
                "distance_threshold_delta": -0.08,
                "loudness_floor_delta_db": 4.0,
                "suppressed_classes": ["water_running"],
            },
        },
    }
    OUTPUT_THRESHOLDS_PATH.write_text(json.dumps(threshold_payload, indent=2) + "\n", encoding="utf-8")

    val_calibrated = _evaluate_split(
        val_frame, cached, prototypes, distance_threshold=distance_threshold, unknown_ratio_threshold=unknown_ratio_threshold
    )
    test_baseline = _evaluate_split(test_frame, cached, prototypes)
    test_calibrated = _evaluate_split(
        test_frame, cached, prototypes, distance_threshold=distance_threshold, unknown_ratio_threshold=unknown_ratio_threshold
    )

    summary = {
        "model_name": "embeddinggemma2",
        "embedding_dim": 512,
        "calibrated_thresholds": threshold_payload,
        "validation_correct_count": len(correct_rows),
        "validation_baseline": {k: v for k, v in val_baseline.items() if k != "rows"},
        "validation_calibrated": {k: v for k, v in val_calibrated.items() if k != "rows"},
        "test_baseline": {k: v for k, v in test_baseline.items() if k != "rows"},
        "test_calibrated": {k: v for k, v in test_calibrated.items() if k != "rows"},
    }
    OUTPUT_SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_SUMMARY_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
