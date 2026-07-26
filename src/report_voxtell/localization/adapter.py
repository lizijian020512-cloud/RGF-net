"""Report-conditioned VoxTell localizer (manuscript §3.3).

VoxTell consumes a single-channel volume and a text embedding. A learnable
1×1×1 projection, initialised to pass T2W through unchanged, lets the frozen
backbone see all three bpMRI sequences plus zonal anatomy.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as functional


class ChannelAdapter(nn.Module):
    """Project the stacked input channels to VoxTell's single input channel."""

    def __init__(self, input_channels: int = 4) -> None:
        super().__init__()
        if input_channels < 1:
            raise ValueError("input_channels must be positive")
        self.input_channels = input_channels
        self.projection = nn.Conv3d(input_channels, 1, kernel_size=1, bias=False)
        with torch.no_grad():
            self.projection.weight.zero_()
            self.projection.weight[0, 0, 0, 0, 0] = 1.0

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        if image.ndim != 5 or image.shape[1] != self.input_channels:
            raise ValueError(
                f"expected image of shape (B, {self.input_channels}, D, H, W), "
                f"got {tuple(image.shape)}"
            )
        return self.projection(image)


class ReportLocalizer(nn.Module):
    """Channel adapter followed by a single-channel VoxTell backbone."""

    def __init__(
        self,
        backbone: nn.Module,
        *,
        freeze_backbone: bool = True,
        input_channels: int = 4,
    ) -> None:
        super().__init__()
        self.adapter = ChannelAdapter(input_channels=input_channels)
        self.backbone = backbone
        if freeze_backbone:
            for parameter in self.backbone.parameters():
                parameter.requires_grad_(False)

    def forward(self, image: torch.Tensor, text_embedding: torch.Tensor) -> torch.Tensor:
        return self.backbone(self.adapter(image), text_embedding)

    def trainable_parameters(self) -> list[nn.Parameter]:
        return [parameter for parameter in self.parameters() if parameter.requires_grad]


def unfreeze_text_conditioning(model: ReportLocalizer, keywords: tuple[str, ...]) -> int:
    """Re-enable gradients for backbone parameters whose name matches a keyword."""
    count = 0
    for name, parameter in model.backbone.named_parameters():
        if any(keyword in name for keyword in keywords):
            parameter.requires_grad_(True)
            count += parameter.numel()
    return count


def resize_positional_embedding(backbone: nn.Module, target_size: tuple[int, int, int]) -> None:
    """Trilinearly resize VoxTell's cubic positional embedding to *target_size*."""
    positional = getattr(backbone, "pos_embed", None)
    if positional is None:
        raise AttributeError("backbone has no positional embedding to resize")

    edge = round(float(positional.shape[0]) ** (1 / 3))
    if edge**3 != positional.shape[0]:
        raise ValueError(f"expected a cubic positional embedding, got {tuple(positional.shape)}")

    channels = positional.shape[-1]
    volume = positional.detach()[:, 0].T.reshape(1, channels, edge, edge, edge)
    resized = functional.interpolate(
        volume, size=target_size, mode="trilinear", align_corners=False
    )
    flattened = resized.reshape(channels, -1).T[:, None].contiguous()
    if isinstance(positional, nn.Parameter):
        # Assigning a plain tensor over a registered parameter raises in nn.Module.
        backbone.pos_embed = nn.Parameter(flattened, requires_grad=positional.requires_grad)
    else:
        backbone.pos_embed = flattened
