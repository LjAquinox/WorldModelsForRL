# ============================================================
# CELLULE 2 — U-Net conditionnel pour Flow Matching
# ============================================================

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalTimeEmbedding(nn.Module):
    """Encode le temps t avec des fréquences sinusoïdales."""

    def __init__(self, dim=64):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2

        frequencies = torch.exp(
            torch.arange(half, device=t.device, dtype=t.dtype)
            * (-math.log(10000) / max(half - 1, 1))
        )

        angles = t[:, None] * frequencies[None, :] * 1000

        return torch.cat(
            [torch.sin(angles), torch.cos(angles)], dim=-1
        )


class ResBlock(nn.Module):
    """
    Bloc résiduel conditionné par le temps et la classe.

    Le conditionnement module les caractéristiques
    par une transformation affine (FiLM).
    """

    def __init__(self, in_channels, out_channels, cond_dim):
        super().__init__()

        self.norm1 = nn.GroupNorm(8, in_channels)
        self.conv1 = nn.Conv2d(
            in_channels, out_channels, 3, padding=1
        )

        self.cond_proj = nn.Linear(
            cond_dim, 2 * out_channels
        )

        self.norm2 = nn.GroupNorm(8, out_channels)
        self.conv2 = nn.Conv2d(
            out_channels, out_channels, 3, padding=1
        )

        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, 1)
        )

    def forward(self, x, cond):
        h = self.conv1(F.silu(self.norm1(x)))

        scale, shift = self.cond_proj(cond).chunk(2, dim=1)

        h = self.norm2(h)

        h = h * (1 + scale[:, :, None, None])
        h = h + shift[:, :, None, None]

        h = self.conv2(F.silu(h))

        return h + self.skip(x)


class AttentionBlock(nn.Module):
    """Self-attention spatiale au niveau 7 × 7."""

    def __init__(self, channels, num_heads=4):
        super().__init__()

        self.norm = nn.GroupNorm(8, channels)

        self.attention = nn.MultiheadAttention(
            embed_dim=channels,
            num_heads=num_heads,
            batch_first=True
        )

    def forward(self, x):
        b, c, h, w = x.shape

        features = self.norm(x)
        features = features.flatten(2).transpose(1, 2)

        attended, _ = self.attention(
            features, features, features,
            need_weights=False
        )

        attended = attended.transpose(1, 2)
        attended = attended.reshape(b, c, h, w)

        return x + attended


class ConditionalUNet(nn.Module):
    """
    Prédit le champ de vitesse v_theta(x_t, t, y).

    x : (B, 1, 28, 28)
    t : (B,)
    y : (B,), classes 0 à 9

    Sortie : (B, 1, 28, 28)
    """

    def __init__(self, base_channels=64, cond_dim=256):
        super().__init__()

        # Encodage du temps
        self.time_embedding = nn.Sequential(
            SinusoidalTimeEmbedding(64),
            nn.Linear(64, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim)
        )

        # Encodage de la classe MNIST
        self.class_embedding = nn.Embedding(10, cond_dim)

        # Entrée
        self.input_conv = nn.Conv2d(
            1, base_channels, 3, padding=1
        )

        c = base_channels

        # Encodeur
        self.enc1 = ResBlock(c, c, cond_dim)

        self.down1 = nn.Conv2d(
            c, 2*c, 3, stride=2, padding=1
        )

        self.enc2 = ResBlock(2*c, 2*c, cond_dim)

        self.down2 = nn.Conv2d(
            2*c, 4*c, 3, stride=2, padding=1
        )

        # Bottleneck
        self.mid1 = ResBlock(4*c, 4*c, cond_dim)
        self.attention = AttentionBlock(4*c)
        self.mid2 = ResBlock(4*c, 4*c, cond_dim)

        # Décodeur
        self.up1 = nn.Conv2d(4*c, 2*c, 3, padding=1)

        self.dec1 = ResBlock(
            4*c, 2*c, cond_dim
        )

        self.up2 = nn.Conv2d(2*c, c, 3, padding=1)

        self.dec2 = ResBlock(
            2*c, c, cond_dim
        )

        # Sortie : un canal de vitesse
        self.output_norm = nn.GroupNorm(8, c)
        self.output_conv = nn.Conv2d(
            c, 1, 3, padding=1
        )

        # Initialisation douce de la prédiction de vitesse.
        nn.init.zeros_(self.output_conv.weight)
        nn.init.zeros_(self.output_conv.bias)

    def forward(self, x, t, y):
        # Combinaison temps + classe
        cond = (
            self.time_embedding(t)
            + self.class_embedding(y)
        )

        # Encodeur
        h = self.input_conv(x)

        skip1 = self.enc1(h, cond)      # 28 × 28
        h = self.down1(skip1)          # 14 × 14

        skip2 = self.enc2(h, cond)      # 14 × 14
        h = self.down2(skip2)          # 7 × 7

        # Bottleneck
        h = self.mid1(h, cond)
        h = self.attention(h)
        h = self.mid2(h, cond)

        # Décodeur, niveau 14 × 14
        h = F.interpolate(
            h, scale_factor=2, mode="nearest"
        )
        h = self.up1(h)
        h = torch.cat([h, skip2], dim=1)
        h = self.dec1(h, cond)

        # Décodeur, niveau 28 × 28
        h = F.interpolate(
            h, scale_factor=2, mode="nearest"
        )
        h = self.up2(h)
        h = torch.cat([h, skip1], dim=1)
        h = self.dec2(h, cond)

        return self.output_conv(
            F.silu(self.output_norm(h))
        )
