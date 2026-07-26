from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("dynamic_network_architectures")

from report_voxtell.segmentation.network import (  # noqa: E402
    VARIANTS,
    RGFNet,
    build_network,
    variant_settings,
)


@pytest.mark.parametrize("variant", sorted(VARIANTS))
def test_every_variant_maps_five_channels_to_one_logit_volume(variant: str) -> None:
    model = build_network(variant, embed_dim=8, deep_supervision=False).eval()

    output = model(torch.randn(1, 5, 32, 32, 32))

    assert output.shape == (1, 32, 32, 32)


def test_variant_settings_describe_the_ablation_grid() -> None:
    assert variant_settings("baseline") == {"use_rgfm": False, "use_report": False}
    assert variant_settings("rgfm") == {"use_rgfm": True, "use_report": False}
    assert variant_settings("report") == {"use_rgfm": False, "use_report": True}
    assert variant_settings("rgfnet") == {"use_rgfm": True, "use_report": True}


def test_unknown_variant_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown variant"):
        variant_settings("full")


def test_only_rgfm_variants_carry_a_fusion_module() -> None:
    assert build_network("rgfnet", embed_dim=8).fusion is not None
    assert build_network("report", embed_dim=8).fusion is None


def test_ablations_keep_the_same_input_width() -> None:
    assert build_network("baseline", embed_dim=8).in_channels == 5
    assert build_network("rgfnet", embed_dim=8).in_channels == 5


def test_deep_supervision_returns_multiple_scales_only_while_training() -> None:
    model = RGFNet(embed_dim=8, deep_supervision=True)
    volume = torch.randn(1, 5, 32, 32, 32)

    model.train()
    training_output = model(volume)
    model.eval()
    inference_output = model(volume)

    assert isinstance(training_output, list)
    assert len(training_output) > 1
    assert training_output[0].shape == (1, 32, 32, 32)
    assert isinstance(inference_output, torch.Tensor)
    assert inference_output.shape == (1, 32, 32, 32)


def test_rgfm_adds_few_parameters_relative_to_the_backbone() -> None:
    without = sum(p.numel() for p in build_network("report", embed_dim=64).parameters())
    with_rgfm = sum(p.numel() for p in build_network("rgfnet", embed_dim=64).parameters())

    assert with_rgfm > without
    assert (with_rgfm - without) / without < 0.1
