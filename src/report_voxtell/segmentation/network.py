"""RGF-Net and its ablation variants (manuscript §3.4, Table 2).

Four variants share one 3D nnU-Net encoder-decoder and differ only in whether
RGFM is inserted at the input stage and whether the similarity-map channel
carries the report prior:

===========  =====  ==========
Variant      RGFM   Report
===========  =====  ==========
baseline     no     zeroed
rgfm         yes    zeroed
report       no     yes
rgfnet       yes    yes
===========  =====  ==========

Zeroing the channel rather than removing it keeps the input shape identical, so
the ablation isolates the prior rather than the network width.
"""

from __future__ import annotations

from typing import Literal

import torch
from torch import nn

Variant = Literal["baseline", "rgfm", "report", "rgfnet"]

VARIANTS: dict[str, dict[str, bool]] = {
    "baseline": {"use_rgfm": False, "use_report": False},
    "rgfm": {"use_rgfm": True, "use_report": False},
    "report": {"use_rgfm": False, "use_report": True},
    "rgfnet": {"use_rgfm": True, "use_report": True},
}


def variant_settings(variant: str) -> dict[str, bool]:
    """Return the RGFM and report-prior switches for a named variant."""
    try:
        return dict(VARIANTS[variant])
    except KeyError:
        raise ValueError(
            f"unknown variant {variant!r}; expected one of {', '.join(sorted(VARIANTS))}"
        ) from None


def build_unet(
    in_channels: int,
    *,
    dropout: float = 0.0,
    deep_supervision: bool = True,
) -> nn.Module:
    """Build the 3D nnU-Net PlainConvUNet backbone used by every variant."""
    from dynamic_network_architectures.architectures.unet import PlainConvUNet

    use_dropout = dropout > 0
    return PlainConvUNet(
        input_channels=in_channels,
        n_stages=5,
        features_per_stage=[32, 64, 128, 256, 320],
        conv_op=nn.Conv3d,
        kernel_sizes=[[3, 3, 3]] * 5,
        strides=[[1, 1, 1], [2, 2, 2], [2, 2, 2], [2, 2, 2], [2, 2, 2]],
        n_conv_per_stage=[2, 2, 2, 2, 2],
        n_conv_per_stage_decoder=[2, 2, 2, 2],
        conv_bias=True,
        norm_op=nn.InstanceNorm3d,
        norm_op_kwargs={"eps": 1e-5, "affine": True},
        dropout_op=nn.Dropout3d if use_dropout else None,
        dropout_op_kwargs={"p": dropout} if use_dropout else None,
        nonlin=nn.LeakyReLU,
        nonlin_kwargs={"inplace": True},
        deep_supervision=deep_supervision,
        num_classes=1,
    )


def _squeeze_class_axis(output: torch.Tensor) -> torch.Tensor:
    return output.squeeze(1) if output.dim() == 5 and output.size(1) == 1 else output


class RGFNet(nn.Module):
    """Report-Guided Fusion Network for binary csPCa segmentation.

    The forward pass returns every deep-supervision scale during training and
    only the full-resolution logits at inference.
    """

    def __init__(
        self,
        *,
        use_rgfm: bool = True,
        embed_dim: int = 64,
        n_sequences: int = 3,
        n_priors: int = 2,
        reduction: int = 4,
        embed_depth: int = 2,
        gate_kernel: int = 3,
        use_spatial_attention: bool = True,
        dropout: float = 0.0,
        deep_supervision: bool = True,
    ) -> None:
        super().__init__()
        from report_voxtell.segmentation.rgfm import ReportGuidedFusionModule

        self.in_channels = n_sequences + n_priors
        if use_rgfm:
            self.fusion: nn.Module | None = ReportGuidedFusionModule(
                embed_dim=embed_dim,
                n_sequences=n_sequences,
                n_priors=n_priors,
                reduction=reduction,
                embed_depth=embed_depth,
                gate_kernel=gate_kernel,
                use_spatial_attention=use_spatial_attention,
            )
            unet_channels = embed_dim
        else:
            self.fusion = None
            unet_channels = self.in_channels
        self.unet = build_unet(unet_channels, dropout=dropout, deep_supervision=deep_supervision)

    def forward(self, x: torch.Tensor) -> torch.Tensor | list[torch.Tensor]:
        if self.fusion is not None:
            x = self.fusion(x)
        logits = self.unet(x)
        if isinstance(logits, list | tuple):
            outputs = [_squeeze_class_axis(output) for output in logits]
            return outputs if self.training else outputs[0]
        return _squeeze_class_axis(logits)


def build_network(variant: str, **overrides: object) -> RGFNet:
    """Build the network for a named manuscript variant."""
    settings = variant_settings(variant)
    return RGFNet(use_rgfm=settings["use_rgfm"], **overrides)  # type: ignore[arg-type]
