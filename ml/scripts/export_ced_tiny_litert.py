from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = PROJECT_ROOT / "ml" / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from soundpulse_ml import backbones, protonet  # noqa: E402
import torch  # noqa: E402


CKPT_PATH = PROJECT_ROOT / "ml" / "export" / "artifacts" / "generated" / "ced_tiny_protonet" / "ced_tiny_joint_protonet_best.pt"
OUT_TFLITE = PROJECT_ROOT / "mobile_app" / "assets" / "models" / "ced_tiny" / "ced_tiny_embedding.tflite"


def _layer_norm(x: tf.Tensor, weight: np.ndarray, bias: np.ndarray, eps: float) -> tf.Tensor:
    mean = tf.reduce_mean(x, axis=-1, keepdims=True)
    var = tf.reduce_mean(tf.square(x - mean), axis=-1, keepdims=True)
    normed = (x - mean) * tf.math.rsqrt(var + eps)
    return normed * tf.constant(weight, dtype=tf.float32) + tf.constant(bias, dtype=tf.float32)


def _linear(x: tf.Tensor, weight: np.ndarray, bias: np.ndarray) -> tf.Tensor:
    # PyTorch Linear weight is [out, in]; TF matmul expects [in, out]
    return tf.matmul(x, tf.constant(weight.T, dtype=tf.float32)) + tf.constant(bias, dtype=tf.float32)


class CedTinyProtoNetTfModule(tf.Module):
    def __init__(self, sd: dict[str, np.ndarray], n_frames: int = 101) -> None:
        super().__init__()
        self.sd = sd
        self.n_frames = n_frames
        self.n_t = n_frames // 16  # 101 // 16 == 6

        # Precompute fused BatchNorm2d scale & shift along frequency axis [1, 64, 1]
        bn_w = sd["encoder.init_bn.weight"]
        bn_b = sd["encoder.init_bn.bias"]
        bn_mean = sd["encoder.init_bn.running_mean"]
        bn_var = sd["encoder.init_bn.running_var"]
        inv_std = 1.0 / np.sqrt(bn_var + 1e-5)
        self.bn_scale = (bn_w * inv_std).astype(np.float32).reshape(1, 64, 1)
        self.bn_shift = (bn_b - bn_mean * bn_w * inv_std).astype(np.float32).reshape(1, 64, 1)

        # Conv2d [out=192, in=1, kH=16, kW=16] -> TF [kH=16, kW=16, in=1, out=192]
        self.patch_w = np.transpose(sd["encoder.patch_embed.proj.weight"], (2, 3, 1, 0)).astype(np.float32)
        self.patch_b = sd["encoder.patch_embed.proj.bias"].astype(np.float32)

        # Positional embeddings sliced to n_t=6: [1, 4, n_t, 192] in NHWC
        t_pos = np.transpose(sd["encoder.time_pos_embed"][:, :, :, : self.n_t], (0, 2, 3, 1)).astype(np.float32)
        f_pos = np.transpose(sd["encoder.freq_pos_embed"], (0, 2, 3, 1)).astype(np.float32)
        self.pos_embed = (t_pos + f_pos).reshape(1, 4 * self.n_t, 192).astype(np.float32)

    @tf.function(input_signature=[tf.TensorSpec(shape=[1, 64, 101], dtype=tf.float32, name="mel_db")])
    def __call__(self, mel_db: tf.Tensor) -> tf.Tensor:
        # 1. init_bn along mel frequency axis
        x = mel_db * tf.constant(self.bn_scale) + tf.constant(self.bn_shift)  # [1, 64, 101]
        x = tf.expand_dims(x, axis=-1)  # [1, 64, 101, 1] NHWC

        # 2. Patch embedding: valid conv stride 16 -> [1, 4, 6, 192]
        x = tf.nn.conv2d(x, tf.constant(self.patch_w), strides=[1, 16, 16, 1], padding="VALID")
        x = tf.nn.bias_add(x, tf.constant(self.patch_b))
        x = tf.reshape(x, [1, 4 * self.n_t, 192])  # [1, 24, 192]
        x = x + tf.constant(self.pos_embed)

        # 3. 12 ViT blocks (embed_dim=192, num_heads=3, head_dim=64)
        scale = tf.constant(64.0 ** -0.5, dtype=tf.float32)
        for i in range(12):
            p = f"encoder.blocks.{i}"
            h = _layer_norm(x, self.sd[f"{p}.norm1.weight"], self.sd[f"{p}.norm1.bias"], eps=1e-6)
            qkv = _linear(h, self.sd[f"{p}.attn.qkv.weight"], self.sd[f"{p}.attn.qkv.bias"])  # [1, 24, 576]
            qkv = tf.reshape(qkv, [1, 24, 3, 3, 64])
            qkv = tf.transpose(qkv, [2, 0, 3, 1, 4])  # [3, 1, 3, 24, 64]
            q, k, v = qkv[0], qkv[1], qkv[2]
            attn = tf.matmul(q, k, transpose_b=True) * scale
            attn = tf.nn.softmax(attn, axis=-1)
            attn_out = tf.matmul(attn, v)  # [1, 3, 24, 64]
            attn_out = tf.reshape(tf.transpose(attn_out, [0, 2, 1, 3]), [1, 24, 192])
            x = x + _linear(attn_out, self.sd[f"{p}.attn.proj.weight"], self.sd[f"{p}.attn.proj.bias"])

            h2 = _layer_norm(x, self.sd[f"{p}.norm2.weight"], self.sd[f"{p}.norm2.bias"], eps=1e-6)
            mlp = _linear(h2, self.sd[f"{p}.mlp.fc1.weight"], self.sd[f"{p}.mlp.fc1.bias"])
            mlp = tf.nn.gelu(mlp, approximate=False)
            mlp = _linear(mlp, self.sd[f"{p}.mlp.fc2.weight"], self.sd[f"{p}.mlp.fc2.bias"])
            x = x + mlp

        # 4. Final encoder norm + mean pool over 24 tokens -> [1, 192]
        x = _layer_norm(x, self.sd["encoder.norm.weight"], self.sd["encoder.norm.bias"], eps=1e-6)
        pooled = tf.reduce_mean(x, axis=1)

        # 5. ProtoNetFewShotHead: LayerNorm(1e-5) -> Linear -> GELU -> Linear
        h_out = _layer_norm(pooled, self.sd["head.net.0.weight"], self.sd["head.net.0.bias"], eps=1e-5)
        h_out = _linear(h_out, self.sd["head.net.1.weight"], self.sd["head.net.1.bias"])
        h_out = tf.nn.gelu(h_out, approximate=False)
        emb = _linear(h_out, self.sd["head.net.4.weight"], self.sd["head.net.4.bias"])
        return emb


def main() -> None:
    if not CKPT_PATH.exists():
        raise FileNotFoundError(f"Missing CED-Tiny ProtoNet checkpoint: {CKPT_PATH}")

    torch_sd = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
    np_sd = {k: v.detach().cpu().numpy().astype(np.float32) for k, v in torch_sd.items()}

    # Build PyTorch reference model
    ced_base = backbones.CedTinyForAudioClassification()
    pt_model = protonet.CedTinyProtoNet(ced_base)
    pt_model.load_state_dict(torch_sd, strict=True)
    pt_model.eval()

    # Build TF module & convert to fp16-weighted TFLite (~11 MB)
    tf_mod = CedTinyProtoNetTfModule(np_sd, n_frames=101)
    concrete = tf_mod.__call__.get_concrete_function()
    converter = tf.lite.TFLiteConverter.from_concrete_functions([concrete], tf_mod)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_types = [tf.float16]
    tflite_bytes = converter.convert()

    OUT_TFLITE.parent.mkdir(parents=True, exist_ok=True)
    OUT_TFLITE.write_bytes(tflite_bytes)
    print(f"Exported {OUT_TFLITE} ({len(tflite_bytes) / (1024 * 1024):.2f} MB)")

    # Verify numerical parity between PyTorch and LiteRT
    from ai_edge_litert.interpreter import Interpreter

    itp = Interpreter(model_path=str(OUT_TFLITE), num_threads=2)
    itp.allocate_tensors()
    in_idx = itp.get_input_details()[0]["index"]
    out_idx = itp.get_output_details()[0]["index"]

    rng = np.random.default_rng(123)
    sample_mel = rng.normal(-40.0, 15.0, size=(1, 64, 101)).astype(np.float32)

    with torch.inference_mode():
        pt_emb = pt_model.encode_single_mel_full(torch.from_numpy(sample_mel)).squeeze(0).numpy()

    itp.set_tensor(in_idx, sample_mel)
    itp.invoke()
    lr_emb = itp.get_tensor(out_idx)[0]

    cos = float(np.dot(pt_emb, lr_emb) / (np.linalg.norm(pt_emb) * np.linalg.norm(lr_emb)))
    max_diff = float(np.max(np.abs(pt_emb - lr_emb)))
    print(f"PyTorch vs LiteRT parity: cosine={cos:.6f}, max_abs_diff={max_diff:.6f}")
    if cos < 0.9995:
        raise RuntimeError(f"Parity check failed: cosine={cos}")


if __name__ == "__main__":
    main()
