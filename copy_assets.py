import json
import math
import os
import shutil
import sys
from pathlib import Path

# Roots
project_root = Path(__file__).resolve().parent
sys.path.insert(0, str(project_root / "ml" / "scripts"))
from build_export_package import DEFAULT_ARTIFACT_VERSION, DEFAULT_RELEASE_DIR, build_export_package

contracts_dir = project_root / "packages" / "shared_contracts" / "v1"
ml_export_models_dir = project_root / "ml" / "export" / "artifacts" / "generated" / "release_v1.0.0" / "models"
tinycnn_baseline_dir = project_root / "ml" / "export" / "artifacts" / "generated" / "tinycnn_baseline"
yamnet_kaggle_dir = project_root / "ml" / "export" / "artifacts" / "generated" / "yamnet_kaggle"
embeddinggemma2_dir = (
    project_root
    / "ml"
    / "export"
    / "artifacts"
    / "generated"
    / "pretrained_backbones"
    / "embeddinggemma2_audio_litert"
)

mobile_assets_dir = project_root / "mobile_app" / "assets"


def hardlink_or_copy(src_path: Path, dst_path: Path) -> None:
    if dst_path.exists():
        dst_path.unlink()
    try:
        os.link(src_path, dst_path)
    except OSError:
        shutil.copy2(src_path, dst_path)


def copy_normalized_prototype_store(src_path: Path, dst_path: Path) -> None:
    raw_store = json.loads(src_path.read_text(encoding="utf-8"))
    normalized_store = {}
    for slug, vec in raw_store.items():
        norm = math.sqrt(sum(float(v) * float(v) for v in vec))
        if norm > 1e-12:
            normalized_store[slug] = [float(v) / norm for v in vec]
        else:
            normalized_store[slug] = [float(v) for v in vec]
    dst_path.write_text(json.dumps(normalized_store, indent=2) + "\n", encoding="utf-8")


print("Rebuilding release_v1.0.0 export package and checksums...")
build_export_package(release_dir=DEFAULT_RELEASE_DIR, artifact_version=DEFAULT_ARTIFACT_VERSION)
if (yamnet_kaggle_dir / "yamnet_embedding.tflite").exists():
    shutil.copy2(yamnet_kaggle_dir / "yamnet_embedding.tflite", ml_export_models_dir / "yamnet_embedding.tflite")

print("Creating assets folders in mobile_app...")
# Target directories
assets_config_dir = mobile_assets_dir / "config"
assets_tiny_cnn_dir = mobile_assets_dir / "models" / "tiny_cnn"
assets_yamnet_dir = mobile_assets_dir / "models" / "yamnet"
assets_embeddinggemma2_dir = mobile_assets_dir / "models" / "embeddinggemma2"

assets_config_dir.mkdir(parents=True, exist_ok=True)
assets_tiny_cnn_dir.mkdir(parents=True, exist_ok=True)
assets_yamnet_dir.mkdir(parents=True, exist_ok=True)
assets_embeddinggemma2_dir.mkdir(parents=True, exist_ok=True)

# 1. Copy Shared Contracts to assets/config/
print("Copying shared contracts to assets/config/...")
shutil.copy2(contracts_dir / "class_labels.json", assets_config_dir / "class_labels.json")
shutil.copy2(contracts_dir / "preprocessing_config.json", assets_config_dir / "preprocessing_config.json")
shutil.copy2(contracts_dir / "threshold_defaults.json", assets_config_dir / "threshold_defaults.json")
shutil.copy2(contracts_dir / "context_aware_alert_policy.json", assets_config_dir / "context_aware_alert_policy.json")

# 2. Copy TinyCNN assets
print("Copying TinyCNN assets...")
shutil.copy2(tinycnn_baseline_dir / "tinycnn_embedding.tflite", assets_tiny_cnn_dir / "tinycnn_embedding.tflite")
copy_normalized_prototype_store(tinycnn_baseline_dir / "prototype_store.json", assets_tiny_cnn_dir / "prototype_store.json")
shutil.copy2(contracts_dir / "tinycnn_threshold_defaults.json", assets_tiny_cnn_dir / "threshold_defaults.json")

# 3. Copy YAMNet assets
print("Copying YAMNet assets...")
shutil.copy2(ml_export_models_dir / "yamnet_embedding.tflite", assets_yamnet_dir / "yamnet_embedding.tflite")
copy_normalized_prototype_store(yamnet_kaggle_dir / "prototype_store.json", assets_yamnet_dir / "prototype_store.json")
shutil.copy2(contracts_dir / "yamnet_threshold_defaults.json", assets_yamnet_dir / "threshold_defaults.json")

# Also copy yamnet_embedding.tflite to yamnet_kaggle for notebook exports consistency
shutil.copy2(ml_export_models_dir / "yamnet_embedding.tflite", yamnet_kaggle_dir / "yamnet_embedding.tflite")

# 4. Copy / hardlink EmbeddingGemma 2 (Audio Only LiteRT) assets
print("Copying EmbeddingGemma 2 assets...")
hardlink_or_copy(embeddinggemma2_dir / "audio_encoder.tflite", assets_embeddinggemma2_dir / "audio_encoder.tflite")
hardlink_or_copy(embeddinggemma2_dir / "audio_adapter.tflite", assets_embeddinggemma2_dir / "audio_adapter.tflite")
if (embeddinggemma2_dir / "prototype_store.json").exists():
    copy_normalized_prototype_store(
        embeddinggemma2_dir / "prototype_store.json",
        assets_embeddinggemma2_dir / "prototype_store.json",
    )
if (contracts_dir / "embeddinggemma2_threshold_defaults.json").exists():
    shutil.copy2(
        contracts_dir / "embeddinggemma2_threshold_defaults.json",
        assets_embeddinggemma2_dir / "threshold_defaults.json",
    )

print("All assets successfully copied to mobile_app/assets!")
