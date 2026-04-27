from __future__ import annotations

from typing import Any

import torch
from torch import nn
import torch.nn.functional as F

try:
    from mamba_ssm import Mamba
except Exception:  # pragma: no cover - optional CUDA dependency
    Mamba = None


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class FallbackSequenceMixer(nn.Module):
    """Mamba-like gated 1D mixer used when mamba-ssm is unavailable."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.proj_in = nn.Linear(dim, dim * 2)
        self.dwconv = nn.Conv1d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.proj_out = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        value, gate = self.proj_in(x).chunk(2, dim=-1)
        value = self.dwconv(value.transpose(1, 2)).transpose(1, 2)
        return self.proj_out(value * torch.sigmoid(gate))


class SequenceBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.0, require_mamba: bool = False) -> None:
        super().__init__()
        if require_mamba and Mamba is None:
            raise ImportError(
                "mamba-ssm is required for this run but is not available. "
                "Install it on Colab/Linux with: pip install causal-conv1d mamba-ssm"
            )
        self.norm1 = nn.LayerNorm(dim)
        self.mixer = Mamba(d_model=dim, d_state=16, d_conv=4, expand=2) if Mamba else FallbackSequenceMixer(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.dropout(self.mixer(self.norm1(x)))
        x = x + self.dropout(self.mlp(self.norm2(x)))
        return x


class AttentionBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int = 6, dropout: float = 0.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, num_heads=num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn_out, _ = self.attn(self.norm1(x), self.norm1(x), self.norm1(x), need_weights=False)
        x = x + self.dropout(attn_out)
        x = x + self.dropout(self.mlp(self.norm2(x)))
        return x


class TinyUNet(nn.Module):
    def __init__(self, in_channels: int, num_classes: int, base_channels: int = 32) -> None:
        super().__init__()
        self.enc1 = ConvBlock(in_channels, base_channels)
        self.enc2 = ConvBlock(base_channels, base_channels * 2)
        self.enc3 = ConvBlock(base_channels * 2, base_channels * 4)
        self.dec2 = ConvBlock(base_channels * 6, base_channels * 2)
        self.dec1 = ConvBlock(base_channels * 3, base_channels)
        self.head = nn.Conv2d(base_channels, num_classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(F.max_pool2d(e1, 2))
        e3 = self.enc3(F.max_pool2d(e2, 2))
        d2 = F.interpolate(e3, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([d2, e2], dim=1))
        d1 = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([d1, e1], dim=1))
        return self.head(d1)


class WeakHybridMamba(nn.Module):
    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        base_channels: int = 32,
        embed_dim: int = 192,
        mamba_layers: int = 4,
        attn_layers: int = 2,
        dropout: float = 0.1,
        require_mamba: bool = False,
    ) -> None:
        super().__init__()
        self.stem = ConvBlock(in_channels, base_channels)
        self.down1 = nn.Sequential(nn.Conv2d(base_channels, embed_dim // 2, 3, stride=2, padding=1), nn.GELU())
        self.down2 = nn.Sequential(nn.Conv2d(embed_dim // 2, embed_dim, 3, stride=2, padding=1), nn.GELU())
        self.mamba_blocks = nn.ModuleList(
            [SequenceBlock(embed_dim, dropout, require_mamba=require_mamba) for _ in range(mamba_layers)]
        )
        self.attn_blocks = nn.ModuleList([AttentionBlock(embed_dim, dropout=dropout) for _ in range(attn_layers)])
        self.decoder = nn.Sequential(
            ConvBlock(embed_dim + base_channels, base_channels * 2),
            nn.Conv2d(base_channels * 2, base_channels, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(base_channels, num_classes, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_size = x.shape[-2:]
        skip = self.stem(x)
        feat = self.down2(self.down1(skip))
        b, c, h, w = feat.shape
        tokens = feat.flatten(2).transpose(1, 2)

        for block in self.mamba_blocks:
            tokens = block(tokens)
        for block in self.attn_blocks:
            tokens = block(tokens)

        feat = tokens.transpose(1, 2).reshape(b, c, h, w)
        feat = F.interpolate(feat, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        logits = self.decoder(torch.cat([feat, skip], dim=1))
        return F.interpolate(logits, size=input_size, mode="bilinear", align_corners=False)


def build_model(cfg: dict[str, Any]) -> nn.Module:
    model_cfg = cfg["model"]
    name = model_cfg.get("name", "weak_hybridmamba").lower()
    common = {
        "in_channels": int(model_cfg["in_channels"]),
        "num_classes": int(model_cfg["num_classes"]),
        "base_channels": int(model_cfg["base_channels"]),
    }
    if name in {"unet", "tiny_unet"}:
        return TinyUNet(**common)
    if name in {"weak_hybridmamba", "hybrid"}:
        return WeakHybridMamba(
            **common,
            embed_dim=int(model_cfg["embed_dim"]),
            mamba_layers=int(model_cfg["mamba_layers"]),
            attn_layers=int(model_cfg["attn_layers"]),
            dropout=float(model_cfg.get("dropout", 0.0)),
            require_mamba=bool(model_cfg.get("require_mamba", False)),
        )
    raise ValueError(f"Unknown model name: {name}")
