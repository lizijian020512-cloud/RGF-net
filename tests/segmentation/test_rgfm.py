from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from report_voxtell.segmentation.rgfm import (  # noqa: E402
    ChannelAttention,
    CrossModalGating,
    PriorConditioning,
    ReportGuidedFusionModule,
    SequenceEmbedding,
    SpatialAttention,
)


def test_module_maps_five_channels_to_the_embedding_width() -> None:
    module = ReportGuidedFusionModule(embed_dim=8).eval()

    output = module(torch.randn(2, 5, 8, 8, 8))

    assert output.shape == (2, 8, 8, 8, 8)


def test_module_rejects_a_wrong_channel_count() -> None:
    module = ReportGuidedFusionModule(embed_dim=8)

    with pytest.raises(ValueError):
        module(torch.randn(1, 4, 8, 8, 8))
    with pytest.raises(ValueError):
        module(torch.randn(5, 8, 8, 8))


def test_output_responds_to_the_report_prior() -> None:
    module = ReportGuidedFusionModule(embed_dim=8).eval()
    sequences = torch.randn(1, 4, 8, 8, 8)
    empty = torch.zeros(1, 1, 8, 8, 8)
    prior = torch.zeros(1, 1, 8, 8, 8)
    prior[..., 2:5, 2:5, 2:5] = 1.0

    with torch.no_grad():
        without = module(torch.cat([sequences, empty], dim=1))
        with_prior = module(torch.cat([sequences, prior], dim=1))

    assert not torch.allclose(without, with_prior)


def test_every_input_channel_reaches_the_output() -> None:
    module = ReportGuidedFusionModule(embed_dim=8)
    volume = torch.randn(1, 5, 8, 8, 8, requires_grad=True)

    module(volume).sum().backward()

    assert volume.grad is not None
    per_channel = volume.grad.abs().sum(dim=(0, 2, 3, 4))
    assert (per_channel > 0).all()


def test_sequence_embedding_depth_adds_residual_blocks() -> None:
    shallow = SequenceEmbedding(1, 4, depth=1)
    deep = SequenceEmbedding(1, 4, depth=3)

    assert len(shallow.blocks) == 0
    assert len(deep.blocks) == 2
    assert deep(torch.randn(1, 1, 4, 4, 4)).shape == (1, 4, 4, 4, 4)


def test_sequence_embedding_rejects_zero_depth() -> None:
    with pytest.raises(ValueError):
        SequenceEmbedding(1, 4, depth=0)


def test_attention_blocks_preserve_shape_and_rescale() -> None:
    volume = torch.randn(2, 6, 4, 4, 4)

    channel = ChannelAttention(6)(volume)
    spatial = SpatialAttention(kernel_size=3)(volume)

    assert channel.shape == volume.shape
    assert spatial.shape == volume.shape
    assert not torch.allclose(channel, volume)


def test_cross_modal_gating_reduces_to_one_embedding_width() -> None:
    gating = CrossModalGating(3, 8, gate_kernel=3).eval()

    output = gating([torch.randn(1, 1, 4, 4, 4) for _ in range(3)])

    assert output.shape == (1, 8, 4, 4, 4)


def test_spatial_attention_can_be_disabled() -> None:
    gating = CrossModalGating(3, 8, use_spatial_attention=False)

    assert gating.spatial_attention is None


def test_prior_conditioning_is_residual_in_the_image_feature() -> None:
    conditioning = PriorConditioning(2, 8).eval()
    feature = torch.randn(1, 8, 4, 4, 4)

    output = conditioning(feature, torch.zeros(1, 2, 4, 4, 4))

    assert output.shape == feature.shape
