from __future__ import annotations

from typing import Sequence

from . import backbones  # Ensures shared PyTorch site-packages path is registered first
import torch
import torch.nn as nn
import torch.nn.functional as F


def _masked_ced_attention(attn_mod: nn.Module, x: torch.Tensor, attn_bias: torch.Tensor) -> torch.Tensor:
    """Run _CedAttention with an additive key-padding bias so padded tokens are ignored."""
    b, n, c = x.shape
    qkv = attn_mod.qkv(x).reshape(b, n, 3, attn_mod.num_heads, c // attn_mod.num_heads).permute(2, 0, 3, 1, 4)
    q, k, v = qkv.unbind(0)
    attn = (q @ k.transpose(-2, -1)) * attn_mod.scale + attn_bias
    attn = attn.softmax(dim=-1)
    out = (attn @ v).transpose(1, 2).reshape(b, n, c)
    return attn_mod.proj_drop(attn_mod.proj(out))


def encode_ced_mels_masked(
    encoder: backbones._CedEncoder,
    mels: torch.Tensor,
    frame_lengths: torch.Tensor,
) -> torch.Tensor:
    """Encode padded [B, 64, T_pad] mel spectrograms (T_pad <= maximal_allowed_length) without padding drift."""
    batch_size, _, t_pad = mels.shape
    patch_t = encoder.patch_embed.patch_stride[1]
    n_t_max = t_pad // patch_t
    if n_t_max == 0:
        raise ValueError(f"Expected padded mel time length >= {patch_t}, got {t_pad}")

    # Keep init_bn in eval mode during episodic fine-tuning so AudioSet channel statistics remain stable
    x = mels.unsqueeze(1).permute(0, 2, 1, 3)
    x = encoder.init_bn(x)
    x = x.permute(0, 2, 1, 3)

    x = encoder.patch_embed(x)
    _, _, n_f, n_t = x.shape
    x = x + encoder.time_pos_embed[:, :, :, :n_t] + encoder.freq_pos_embed
    x = torch.flatten(x, 2, 3).permute(0, 2, 1)  # [B, n_f * n_t, D]

    n_t_valid = torch.clamp(frame_lengths // patch_t, min=1, max=n_t)
    t_idx = torch.arange(n_t, device=mels.device).unsqueeze(0)
    t_valid = t_idx < n_t_valid.unsqueeze(1)  # [B, n_t]
    token_mask = t_valid.unsqueeze(1).expand(-1, n_f, -1).reshape(batch_size, n_f * n_t)

    attn_bias = torch.zeros((batch_size, 1, 1, n_f * n_t), dtype=x.dtype, device=x.device)
    attn_bias = attn_bias.masked_fill(~token_mask.unsqueeze(1).unsqueeze(1), -1e9)

    for block in encoder.blocks:
        x = x + _masked_ced_attention(block.attn, block.norm1(x), attn_bias)
        x = x + block.mlp(block.norm2(x))

    x = encoder.norm(x)
    weights = token_mask.unsqueeze(-1).to(x.dtype)
    return (x * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)


class ProtoNetFewShotHead(nn.Module):
    """Learnable projection head trained jointly with the backbone in Euclidean distance space."""

    def __init__(
        self,
        in_dim: int = backbones.CED_TINY_EMBEDDING_DIM,
        hidden_dim: int = 192,
        out_dim: int = 192,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class CedTinyProtoNet(nn.Module):
    """Joint CED-Tiny encoder + few-shot head trained with Snell et al. (2017) prototypical loss."""

    def __init__(
        self,
        ced_model: backbones.CedTinyForAudioClassification,
        head: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.encoder = ced_model.encoder
        self.head = head if head is not None else ProtoNetFewShotHead()

    def encode_batch_mels(self, mels: torch.Tensor, frame_lengths: torch.Tensor) -> torch.Tensor:
        pooled = encode_ced_mels_masked(self.encoder, mels, frame_lengths)
        return self.head(pooled)

    def encode_single_mel_full(self, mel: torch.Tensor) -> torch.Tensor:
        """Run exact unpadded full-clip encoder (supporting >10s chunking) followed by the few-shot head."""
        if mel.ndim == 2:
            mel = mel.unsqueeze(0)
        hidden = self.encoder(mel)
        pooled = hidden.mean(dim=1)
        return self.head(pooled)

    def set_train_mode(self, train_backbone: bool = True) -> None:
        self.head.train()
        if train_backbone:
            self.encoder.train()
            # Preserve AudioSet running statistics in init_bn across small episodic batches
            self.encoder.init_bn.eval()
        else:
            self.encoder.eval()


def apply_spec_augment(
    mel: torch.Tensor,
    *,
    freq_mask_param: int = 8,
    time_mask_param: int = 40,
    num_freq_masks: int = 1,
    num_time_masks: int = 1,
) -> torch.Tensor:
    """Apply lightweight SpecAugment masking to a single [64, T] log-mel tensor."""
    out = mel.clone()
    n_mels, n_frames = out.shape
    fill_val = out.mean()
    for _ in range(num_freq_masks):
        f = int(torch.randint(0, min(freq_mask_param, n_mels) + 1, (1,)).item())
        if f > 0:
            f0 = int(torch.randint(0, n_mels - f + 1, (1,)).item())
            out[f0 : f0 + f, :] = fill_val
    for _ in range(num_time_masks):
        t_cap = min(time_mask_param, max(1, n_frames // 4))
        t = int(torch.randint(0, t_cap + 1, (1,)).item())
        if t > 0 and n_frames > t:
            t0 = int(torch.randint(0, n_frames - t + 1, (1,)).item())
            out[:, t0 : t0 + t] = fill_val
    return out


def pad_mel_batch(mels: Sequence[torch.Tensor], multiple: int = 16) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad variable-length [64, T_i] tensors along time to a common multiple of patch_stride."""
    lengths = torch.tensor([m.shape[-1] for m in mels], dtype=torch.long)
    max_t = int(lengths.max().item())
    pad_t = ((max_t + multiple - 1) // multiple) * multiple
    batch = torch.zeros((len(mels), mels[0].shape[0], pad_t), dtype=mels[0].dtype)
    for idx, mel in enumerate(mels):
        batch[idx, :, : mel.shape[-1]] = mel
    return batch, lengths


def compute_prototypes(
    support_embeddings: torch.Tensor,
    support_labels: torch.Tensor,
    num_classes: int,
) -> torch.Tensor:
    """Compute class centroids c_k = (1 / |S_k|) sum_{x in S_k} f(x)."""
    prototypes = []
    for cls_idx in range(num_classes):
        mask = support_labels == cls_idx
        if not mask.any():
            raise ValueError(f"Support set missing class index {cls_idx}")
        prototypes.append(support_embeddings[mask].mean(dim=0))
    return torch.stack(prototypes, dim=0)


def squared_euclidean_distances(queries: torch.Tensor, prototypes: torch.Tensor) -> torch.Tensor:
    """Compute pairwise squared Euclidean distances [N_Q, N_C] without L2 normalization."""
    diff = queries.unsqueeze(1) - prototypes.unsqueeze(0)
    return (diff * diff).sum(dim=-1)


def protonet_episode_loss(
    support_embeddings: torch.Tensor,
    support_labels: torch.Tensor,
    query_embeddings: torch.Tensor,
    query_labels: torch.Tensor,
    num_classes: int,
) -> tuple[torch.Tensor, float]:
    """Compute Snell et al. (2017) prototypical cross-entropy loss on negative squared Euclidean distances."""
    prototypes = compute_prototypes(support_embeddings, support_labels, num_classes)
    dists_sq = squared_euclidean_distances(query_embeddings, prototypes)
    logits = -dists_sq
    loss = F.cross_entropy(logits, query_labels)
    preds = logits.argmax(dim=-1)
    acc = float((preds == query_labels).float().mean().item())
    return loss, acc
