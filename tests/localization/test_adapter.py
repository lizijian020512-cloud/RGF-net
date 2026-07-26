from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

from report_voxtell.localization.adapter import (  # noqa: E402
    ChannelAdapter,
    ReportLocalizer,
    resize_positional_embedding,
    unfreeze_text_conditioning,
)


class _Backbone(nn.Module):
    """Minimal stand-in for VoxTell: one image path and one text path."""

    def __init__(self) -> None:
        super().__init__()
        self.image_conv = nn.Conv3d(1, 1, 1)
        self.text_projection = nn.Linear(4, 1)
        self.pos_embed = nn.Parameter(torch.arange(8 * 3, dtype=torch.float32).reshape(8, 1, 3))

    def forward(self, image: torch.Tensor, text_embedding: torch.Tensor) -> torch.Tensor:
        scale = self.text_projection(text_embedding).view(-1, 1, 1, 1, 1)
        return self.image_conv(image) * scale


def test_adapter_passes_the_first_channel_through_at_initialisation() -> None:
    adapter = ChannelAdapter(input_channels=4)
    image = torch.randn(2, 4, 5, 5, 5)

    output = adapter(image)

    assert output.shape == (2, 1, 5, 5, 5)
    torch.testing.assert_close(output[:, 0], image[:, 0])


def test_adapter_rejects_a_wrong_channel_count() -> None:
    adapter = ChannelAdapter(input_channels=4)

    with pytest.raises(ValueError):
        adapter(torch.randn(1, 3, 5, 5, 5))
    with pytest.raises(ValueError):
        adapter(torch.randn(4, 5, 5, 5))


def test_adapter_rejects_a_nonpositive_channel_count() -> None:
    with pytest.raises(ValueError):
        ChannelAdapter(input_channels=0)


def test_localizer_freezes_the_backbone_but_trains_the_adapter() -> None:
    model = ReportLocalizer(_Backbone(), freeze_backbone=True)

    trainable = model.trainable_parameters()

    assert all(not parameter.requires_grad for parameter in model.backbone.parameters())
    assert list(model.adapter.parameters()) == trainable


def test_unfreezing_text_conditioning_reenables_matching_parameters() -> None:
    model = ReportLocalizer(_Backbone(), freeze_backbone=True)

    count = unfreeze_text_conditioning(model, ("text",))

    assert count == sum(p.numel() for p in model.backbone.text_projection.parameters())
    assert model.backbone.text_projection.weight.requires_grad
    assert not model.backbone.image_conv.weight.requires_grad


def test_localizer_output_depends_on_the_text_embedding() -> None:
    model = ReportLocalizer(_Backbone(), freeze_backbone=True).eval()
    image = torch.randn(1, 4, 4, 4, 4)

    first = model(image, torch.ones(1, 4))
    second = model(image, torch.full((1, 4), -1.0))

    assert first.shape == (1, 1, 4, 4, 4)
    assert not torch.allclose(first, second)


def test_resizing_the_positional_embedding_changes_its_length() -> None:
    backbone = _Backbone()

    resize_positional_embedding(backbone, (3, 3, 3))

    assert backbone.pos_embed.shape == (27, 1, 3)


def test_resizing_rejects_a_noncubic_embedding() -> None:
    backbone = _Backbone()
    backbone.pos_embed = nn.Parameter(torch.zeros(7, 1, 3))

    with pytest.raises(ValueError):
        resize_positional_embedding(backbone, (2, 2, 2))


def test_resizing_requires_a_positional_embedding() -> None:
    with pytest.raises(AttributeError):
        resize_positional_embedding(nn.Identity(), (2, 2, 2))
