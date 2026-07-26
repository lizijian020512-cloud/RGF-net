from __future__ import annotations

import warnings

import numpy as np
import pytest

import report_voxtell.targets as targets
import report_voxtell.targets.perturb as perturb


def _two_lesions() -> np.ndarray:
    mask = np.zeros((48, 48, 48), dtype=np.uint8)
    mask[6:12, 6:12, 6:12] = 1
    mask[32:38, 32:38, 32:38] = 2
    return mask


def test_perturb_lesions_is_reproducible_and_preserves_its_input() -> None:
    mask = _two_lesions()
    original = mask.copy()
    config = targets.PerturbationConfig(min_mm=1.0, max_mm=3.0)

    first, first_provenance = targets.perturb_lesions(mask, (1.0, 1.0, 1.0), seed=17, config=config)
    second, second_provenance = targets.perturb_lesions(
        mask, (1.0, 1.0, 1.0), seed=17, config=config
    )

    assert first.dtype == np.bool_
    assert first.shape == mask.shape
    np.testing.assert_array_equal(first, second)
    assert first_provenance == second_provenance
    assert len(first_provenance.components) == 2
    assert [entry.component_index for entry in first_provenance.components] == [1, 2]
    assert all(1.0 <= entry.radius_mm <= 3.0 for entry in first_provenance.components)
    np.testing.assert_array_equal(mask, original)


@pytest.mark.parametrize(
    ("minimum", "maximum"),
    [(0.5, 4.0), (np.nan, 2.0), (2.5, 1.5)],
)
def test_perturbation_config_rejects_ranges_outside_one_to_three_mm(
    minimum: float, maximum: float
) -> None:
    with pytest.raises(ValueError, match="1 to 3 mm"):
        targets.PerturbationConfig(min_mm=minimum, max_mm=maximum)


def test_dilation_uses_physical_spacing_not_fixed_voxel_distance() -> None:
    component = np.zeros((9, 9, 9), dtype=bool)
    component[4, 4, 4] = True

    dilated = perturb._apply(
        component,
        spacing=(2.0, 1.0, 1.0),
        operation="dilate",
        radius_mm=1.1,
        rng=np.random.default_rng(1),
    )

    assert dilated[4, 5, 4]
    assert not dilated[5, 4, 4]


def test_erosion_of_a_small_component_falls_back_to_the_original_component() -> None:
    component = np.zeros((7, 7, 7), dtype=bool)
    component[3, 3, 3] = True

    eroded = perturb._apply(
        component,
        spacing=(1.0, 1.0, 1.0),
        operation="erode",
        radius_mm=1.0,
        rng=np.random.default_rng(1),
    )

    np.testing.assert_array_equal(eroded, component)


@pytest.mark.parametrize("spacing", [(1.0, 1.0), (1.0, 0.0, 1.0), (1.0, np.nan, 1.0)])
def test_perturb_lesions_rejects_invalid_spacing(spacing: tuple[float, ...]) -> None:
    with pytest.raises(ValueError, match="spacing"):
        targets.perturb_lesions(np.zeros((4, 4, 4)), spacing, seed=1)


@pytest.mark.parametrize(
    ("mask", "seed"),
    [
        (np.zeros((4, 4)), 1),
        (np.full((4, 4, 4), np.nan), 1),
        (np.zeros((4, 4, 4)), 1.25),
        (np.zeros((4, 4, 4)), "1"),
    ],
)
def test_perturb_lesions_rejects_invalid_masks_and_seeds_without_runtime_warnings(
    mask: np.ndarray, seed: object
) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises((TypeError, ValueError)):
            targets.perturb_lesions(mask, (1.0, 1.0, 1.0), seed=seed)


def test_empty_mask_returns_empty_boolean_mask_and_empty_provenance() -> None:
    mask = np.zeros((8, 8, 8), dtype=np.float32)

    result, provenance = targets.perturb_lesions(mask, (1.0, 2.0, 3.0), seed=4)

    assert result.dtype == np.bool_
    assert not result.any()
    assert provenance == targets.PerturbationProvenance(seed=4, components=())


class _DilationOnlyRng:
    def choice(self, values: tuple[str, ...]) -> str:
        assert values == ("dilate", "erode", "boundary")
        return "dilate"

    def uniform(self, minimum: float, maximum: float) -> float:
        assert (minimum, maximum) == (3.0, 3.0)
        return 3.0

    def normal(self, *, size: tuple[int, ...]) -> np.ndarray:
        return np.zeros(size)


def test_perturb_lesions_falls_back_to_original_components_when_dilations_merge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mask = np.zeros((12, 12, 12), dtype=bool)
    mask[3:5, 3:5, 3:5] = True
    mask[8:10, 3:5, 3:5] = True
    monkeypatch.setattr(perturb.np.random, "default_rng", lambda seed: _DilationOnlyRng())

    result, provenance = targets.perturb_lesions(
        mask,
        (1.0, 1.0, 1.0),
        seed=99,
        config=targets.PerturbationConfig(min_mm=3.0, max_mm=3.0),
    )

    np.testing.assert_array_equal(result, mask)
    assert all(item.fallback == "multiplicity_original" for item in provenance.components)
    assert all(not item.changed for item in provenance.components)


def test_targets_package_exports_the_public_perturbation_api() -> None:
    assert targets.PerturbationConfig is perturb.PerturbationConfig
    assert targets.ComponentPerturbation is perturb.ComponentPerturbation
    assert targets.PerturbationProvenance is perturb.PerturbationProvenance
    assert targets.MultiplicityError is perturb.MultiplicityError
    assert targets.perturb_lesions is perturb.perturb_lesions


class _ScriptedRng:
    def __init__(self, operations: list[str], radius_mm: float) -> None:
        self._operations = operations.copy()
        self._radius_mm = radius_mm

    def choice(self, values: tuple[str, ...]) -> str:
        assert values == ("dilate", "erode", "boundary")
        return self._operations.pop(0)

    def uniform(self, minimum: float, maximum: float) -> float:
        assert minimum == maximum == self._radius_mm
        return self._radius_mm

    def normal(self, *, size: tuple[int, ...]) -> np.ndarray:
        return np.ones(size)


def _dumbbell(mask: np.ndarray, start: tuple[int, int, int], side: int) -> None:
    x, y, z = start
    mask[x : x + side, y : y + side, z : z + side] = True
    mask[x + side + 4 : x + 2 * side + 4, y : y + side, z : z + side] = True
    mask[x + side : x + side + 4, y + side // 2, z + side // 2] = True


def test_perturb_lesions_falls_back_to_original_when_erosion_splits_a_component(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mask = np.zeros((32, 32, 32), dtype=bool)
    _dumbbell(mask, (4, 8, 8), side=7)
    monkeypatch.setattr(perturb.np.random, "default_rng", lambda seed: _ScriptedRng(["erode"], 1.0))

    result, provenance = targets.perturb_lesions(
        mask,
        (1.0, 1.0, 1.0),
        seed=1,
        config=targets.PerturbationConfig(1.0, 1.0),
    )

    np.testing.assert_array_equal(result, mask)
    assert provenance.components[0].fallback == "multiplicity_original"
    assert not provenance.components[0].changed


def test_perturb_lesions_records_original_fallback_when_two_results_touch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mask = np.zeros((16, 16, 16), dtype=bool)
    mask[3:5, 5:7, 5:7] = True
    mask[8:10, 5:7, 5:7] = True
    monkeypatch.setattr(
        perturb.np.random, "default_rng", lambda seed: _ScriptedRng(["dilate", "dilate"], 3.0)
    )

    result, provenance = targets.perturb_lesions(
        mask,
        (1.0, 1.0, 1.0),
        seed=1,
        config=targets.PerturbationConfig(3.0, 3.0),
    )

    np.testing.assert_array_equal(result, mask)
    assert all(item.fallback == "multiplicity_original" for item in provenance.components)


def test_perturb_lesions_falls_back_for_compensating_merge_and_split(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mask = np.zeros((60, 60, 60), dtype=bool)
    mask[4:8, 4:8, 4:8] = True
    mask[13:17, 4:8, 4:8] = True
    _dumbbell(mask, (24, 24, 24), side=10)
    monkeypatch.setattr(
        perturb.np.random,
        "default_rng",
        lambda seed: _ScriptedRng(["dilate", "dilate", "erode"], 3.0),
    )

    result, provenance = targets.perturb_lesions(
        mask,
        (1.0, 1.0, 1.0),
        seed=30,
        config=targets.PerturbationConfig(3.0, 3.0),
    )

    np.testing.assert_array_equal(result, mask)
    assert all(item.fallback == "multiplicity_original" for item in provenance.components)


def test_boundary_perturbation_changes_a_regular_component_and_records_it() -> None:
    mask = np.zeros((32, 32, 32), dtype=bool)
    mask[8:24, 8:24, 8:24] = True

    result, provenance = targets.perturb_lesions(
        mask,
        (1.0, 1.0, 1.0),
        seed=0,
        config=targets.PerturbationConfig(1.0, 1.0),
    )

    assert not np.array_equal(result, mask)
    assert provenance.components[0].operation == "boundary"
    assert provenance.components[0].changed
    assert provenance.components[0].fallback is None


def test_corner_erosion_uses_zero_background_outside_the_array(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mask = np.zeros((9, 9, 9), dtype=bool)
    mask[:4, :4, :4] = True
    monkeypatch.setattr(perturb.np.random, "default_rng", lambda seed: _ScriptedRng(["erode"], 1.0))

    result, _ = targets.perturb_lesions(
        mask,
        (1.0, 1.0, 1.0),
        seed=1,
        config=targets.PerturbationConfig(1.0, 1.0),
    )

    expected = np.zeros_like(mask)
    expected[1:3, 1:3, 1:3] = True
    np.testing.assert_array_equal(result, expected)


def test_corner_dilation_uses_zero_background_outside_the_array(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mask = np.zeros((9, 9, 9), dtype=bool)
    mask[0, 0, 0] = True
    monkeypatch.setattr(
        perturb.np.random, "default_rng", lambda seed: _ScriptedRng(["dilate"], 1.0)
    )

    result, _ = targets.perturb_lesions(
        mask,
        (1.0, 1.0, 1.0),
        seed=1,
        config=targets.PerturbationConfig(1.0, 1.0),
    )

    expected = np.zeros_like(mask)
    expected[0, 0, 0] = True
    expected[1, 0, 0] = True
    expected[0, 1, 0] = True
    expected[0, 0, 1] = True
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("value", [True, "1.0", np.array(1.0)])
def test_perturbation_config_rejects_non_scalar_numeric_yaml_types(value: object) -> None:
    with pytest.raises(ValueError, match="1 to 3 mm"):
        targets.PerturbationConfig(value, 2.0)


@pytest.mark.parametrize(
    "spacing", [(True, 1.0, 1.0), ("1", 1.0, 1.0), "111", {1: 1.0, 2: 1.0, 3: 1.0}]
)
def test_perturb_lesions_rejects_non_numeric_spacing_values(spacing: object) -> None:
    with pytest.raises(ValueError, match="spacing"):
        targets.perturb_lesions(np.zeros((4, 4, 4)), spacing, seed=1)  # type: ignore[arg-type]


def test_perturb_lesions_handles_extreme_spacing_without_runtime_warning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mask = np.zeros((9, 9, 9), dtype=bool)
    mask[3:6, 3:6, 3:6] = True
    monkeypatch.setattr(perturb.np.random, "default_rng", lambda seed: _ScriptedRng(["erode"], 1.0))

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        result, _ = targets.perturb_lesions(
            mask,
            (np.finfo(np.float64).max, 1.0, 1.0),
            seed=1,
            config=targets.PerturbationConfig(1.0, 1.0),
        )

    assert result.dtype == np.bool_


def test_boundary_fallback_does_not_cross_its_physical_radius() -> None:
    mask = np.zeros((7, 7, 7), dtype=bool)
    mask[3, 3, 3] = True

    result, provenance = targets.perturb_lesions(
        mask,
        (2.0, 2.0, 2.0),
        seed=0,
        config=targets.PerturbationConfig(1.0, 1.0),
    )

    np.testing.assert_array_equal(result, mask)
    component = provenance.components[0]
    assert component.operation == "boundary"
    assert not component.changed
    assert component.fallback == "boundary_noop_no_reachable_voxel"


def test_physical_edt_uses_a_single_zero_halo_layer(monkeypatch: pytest.MonkeyPatch) -> None:
    observed_shapes: list[tuple[int, ...]] = []

    def record_edt(values: np.ndarray, **_: object) -> np.ndarray:
        observed_shapes.append(values.shape)
        return np.zeros(values.shape, dtype=float)

    monkeypatch.setattr(perturb.ndimage, "distance_transform_edt", record_edt)

    perturb._physical_edt(
        np.ones((1, 1, 1), dtype=bool),
        spacing=(0.5, 0.5, 0.5),
        radius_mm=1.0,
    )

    assert observed_shapes == [(3, 3, 3)]


def test_boundary_uses_a_fast_resource_fallback_for_tiny_spacing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mask = np.zeros((9, 9, 9), dtype=bool)
    mask[4, 4, 4] = True
    real_pad = np.pad

    def require_single_layer(values: np.ndarray, pad_width: object, **kwargs: object) -> np.ndarray:
        assert pad_width == ((1, 1), (1, 1), (1, 1))
        return real_pad(values, pad_width, **kwargs)

    monkeypatch.setattr(perturb.np, "pad", require_single_layer)
    monkeypatch.setattr(
        perturb.np.random, "default_rng", lambda seed: _ScriptedRng(["boundary"], 3.0)
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        result, provenance = targets.perturb_lesions(
            mask,
            (0.01, 0.01, 0.01),
            seed=1,
            config=targets.PerturbationConfig(3.0, 3.0),
        )

    assert result.dtype == np.bool_
    assert provenance.components[0].changed
    assert provenance.components[0].fallback == "boundary_resource_limit"


def test_contact_checks_use_one_cumulative_union_dilation_per_new_component(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mask = np.zeros((32, 32, 32), dtype=bool)
    mask[3:8, 3:8, 3:8] = True
    mask[13:18, 3:8, 3:8] = True
    mask[23:28, 3:8, 3:8] = True
    real_binary_dilation = perturb.ndimage.binary_dilation
    calls = 0

    def count_binary_dilation(*args: object, **kwargs: object) -> np.ndarray:
        nonlocal calls
        calls += 1
        return real_binary_dilation(*args, **kwargs)

    monkeypatch.setattr(perturb.ndimage, "binary_dilation", count_binary_dilation)
    monkeypatch.setattr(
        perturb.np.random,
        "default_rng",
        lambda seed: _ScriptedRng(["erode", "erode", "erode"], 1.0),
    )

    result, provenance = targets.perturb_lesions(
        mask,
        (1.0, 1.0, 1.0),
        seed=1,
        config=targets.PerturbationConfig(1.0, 1.0),
    )

    assert result.dtype == np.bool_
    assert len(provenance.components) == 3
    assert calls == 2


def test_total_work_budget_rejects_twenty_96_cubed_components_before_apply(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mask = np.zeros((96, 96, 96), dtype=bool)
    for x in (4, 24, 44, 64, 84):
        for y in (4, 24, 44, 64):
            mask[x, y, 4] = True

    def fail_if_applied(*_: object, **__: object) -> tuple[np.ndarray, str | None]:
        raise AssertionError("component perturbation should not run after budget rejection")

    monkeypatch.setattr(perturb, "_apply_details", fail_if_applied)

    with pytest.raises(ValueError, match="resource|work budget"):
        targets.perturb_lesions(mask, (1.0, 1.0, 1.0), seed=1)
