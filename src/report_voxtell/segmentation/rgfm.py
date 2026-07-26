"""Report-Guided Fusion Module (manuscript §3.4, Fig. 5).

RGFM applies three operations in sequence before the encoder sees any feature:
cross-modal gating across the bpMRI sequences, channel-then-spatial attention,
and a report-conditioned spatial gate driven by the zonal mask and the
report-derived lesion similarity map.
"""

from __future__ import annotations

import torch
from torch import nn


def _conv_block(in_channels: int, out_channels: int, kernel_size: int = 3) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv3d(in_channels, out_channels, kernel_size, padding=kernel_size // 2, bias=False),
        nn.InstanceNorm3d(out_channels, affine=True),
        nn.LeakyReLU(0.01, inplace=True),
    )


class SequenceEmbedding(nn.Module):
    """Per-sequence embedding, residual when deeper than one block."""

    def __init__(self, in_channels: int, out_channels: int, depth: int = 1) -> None:
        super().__init__()
        if depth < 1:
            raise ValueError("depth must be positive")
        self.projection = _conv_block(in_channels, out_channels)
        self.blocks = nn.ModuleList(
            [_conv_block(out_channels, out_channels) for _ in range(depth - 1)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.projection(x)
        for block in self.blocks:
            x = x + block(x)
        return x


class ChannelAttention(nn.Module):
    """Channel attention from average- and max-pooled descriptors (CBAM-style)."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        hidden = max(channels // reduction, 8)
        self.mlp = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, channels = x.shape[:2]
        average = x.mean(dim=(2, 3, 4))
        maximum = x.amax(dim=(2, 3, 4))
        scale = torch.sigmoid(self.mlp(average) + self.mlp(maximum))
        return x * scale.view(batch, channels, 1, 1, 1)


class SpatialAttention(nn.Module):
    """Spatial attention from channel-wise average and maximum pooling."""

    def __init__(self, kernel_size: int = 7) -> None:
        super().__init__()
        self.conv = nn.Conv3d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        average = x.mean(dim=1, keepdim=True)
        maximum = x.amax(dim=1, keepdim=True)
        return x * torch.sigmoid(self.conv(torch.cat([average, maximum], dim=1)))


class CrossModalGating(nn.Module):
    """Reweight each bpMRI sequence by a gate predicted from the joint context."""

    def __init__(
        self,
        n_sequences: int,
        embed_dim: int,
        *,
        reduction: int = 4,
        embed_depth: int = 1,
        gate_kernel: int = 1,
        use_spatial_attention: bool = True,
    ) -> None:
        super().__init__()
        self.n_sequences = n_sequences
        self.embeddings = nn.ModuleList(
            [SequenceEmbedding(1, embed_dim, embed_depth) for _ in range(n_sequences)]
        )
        self.gates = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv3d(
                        embed_dim * n_sequences,
                        embed_dim,
                        gate_kernel,
                        padding=gate_kernel // 2,
                        bias=False,
                    ),
                    nn.Sigmoid(),
                )
                for _ in range(n_sequences)
            ]
        )
        self.channel_attention = ChannelAttention(embed_dim * n_sequences, reduction)
        self.spatial_attention = SpatialAttention() if use_spatial_attention else None
        self.output_projection = _conv_block(embed_dim, embed_dim, kernel_size=1)

    def forward(self, sequences: list[torch.Tensor]) -> torch.Tensor:
        features = [embed(x) for embed, x in zip(self.embeddings, sequences, strict=True)]
        context = torch.cat(features, dim=1)

        gated = [
            feature * gate(context) for feature, gate in zip(features, self.gates, strict=True)
        ]
        fused = self.channel_attention(torch.cat(gated, dim=1))
        if self.spatial_attention is not None:
            fused = self.spatial_attention(fused)
        summed = torch.stack(fused.chunk(self.n_sequences, dim=1), dim=0).sum(dim=0)
        return self.output_projection(summed)


class PriorConditioning(nn.Module):
    """Gate the fused image feature with the report-derived and zonal priors."""

    def __init__(self, n_priors: int, embed_dim: int) -> None:
        super().__init__()
        self.prior_embedding = _conv_block(n_priors, embed_dim)
        self.gate = nn.Sequential(
            nn.Conv3d(embed_dim * 2, embed_dim, 3, padding=1, bias=False),
            nn.InstanceNorm3d(embed_dim, affine=True),
            nn.Sigmoid(),
        )
        self.norm = nn.InstanceNorm3d(embed_dim, affine=True)

    def forward(self, image_feature: torch.Tensor, priors: torch.Tensor) -> torch.Tensor:
        prior_feature = self.prior_embedding(priors)
        gate = self.gate(torch.cat([image_feature, prior_feature], dim=1))
        return self.norm(image_feature + gate * image_feature)


class ReportGuidedFusionModule(nn.Module):
    """Fuse bpMRI with the zonal mask and report-derived lesion similarity map.

    Input channels are ordered ``[T2W, ADC, DWI, zonal, similarity]``; the output
    is the fused representation consumed by the RGF-Net encoder.
    """

    def __init__(
        self,
        *,
        embed_dim: int = 64,
        n_sequences: int = 3,
        n_priors: int = 2,
        reduction: int = 4,
        embed_depth: int = 2,
        gate_kernel: int = 3,
        use_spatial_attention: bool = True,
    ) -> None:
        super().__init__()
        self.n_sequences = n_sequences
        self.n_priors = n_priors
        self.embed_dim = embed_dim
        self.cross_modal = CrossModalGating(
            n_sequences,
            embed_dim,
            reduction=reduction,
            embed_depth=embed_depth,
            gate_kernel=gate_kernel,
            use_spatial_attention=use_spatial_attention,
        )
        self.prior_conditioning = PriorConditioning(n_priors, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        expected = self.n_sequences + self.n_priors
        if x.ndim != 5 or x.shape[1] != expected:
            raise ValueError(
                f"expected input of shape (B, {expected}, D, H, W), got {tuple(x.shape)}"
            )
        sequences = [x[:, index : index + 1] for index in range(self.n_sequences)]
        priors = x[:, self.n_sequences :]
        return self.prior_conditioning(self.cross_modal(sequences), priors)
