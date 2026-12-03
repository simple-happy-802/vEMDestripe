import json

import numpy as np
import pytest

from vemdestripe.reference_quality import section_quality, select_spatial_references


def histogram(image):
    return np.bincount(image.ravel(), minlength=256) / image.size


def select(stack, count=16):
    histograms = np.stack([histogram(image) for image in stack])
    features = [section_quality(image) for image in stack]
    return select_spatial_references(histograms, features, count=count)


def tissue(rng):
    return np.rint(rng.normal(128, 16, (128, 128))).clip(0, 255).astype(np.uint8)


@pytest.mark.parametrize("patch_value", [36, 216])
def test_equal_histograms_with_a_broad_flat_patch_or_dispersed_pixels(patch_value):
    rng = np.random.default_rng(35)
    stack = []
    for _ in range(16):
        patched = tissue(rng)
        patched[32:96, 32:96] = patch_value
        dispersed = rng.permutation(patched.ravel()).reshape(patched.shape)
        np.testing.assert_array_equal(histogram(patched), histogram(dispersed))
        stack.extend([patched, dispersed])

    indices, _ = select(stack)
    assert indices == list(range(1, 32, 2))


def test_moderate_tissue_variation_usable_but_black_and_white_borders_excluded():
    rng = np.random.default_rng(84)
    y, x = np.ogrid[:128, :128]
    oval = ((x - 68) / 24)**2 + ((y - 50) / 36)**2 < 1
    stack = []
    for z in range(32):
        image = tissue(rng)
        image[oval] += 20
        if z % 2 == 0:
            image[:, :32] = (0, 255)[(z // 2) % 2]
        stack.append(image)

    indices, _ = select(stack)
    assert indices == list(range(1, 32, 2))


def test_global_brightness_and_contrast_outliers_are_avoided_across_depth():
    rng = np.random.default_rng(311)
    stack = []
    outliers = set()
    for sector in range(8):
        for position in range(5):
            image = tissue(rng).astype(float)
            if position == 0:
                image += (-45, 45)[sector % 2]
                outliers.add(len(stack))
            elif position == 2:
                image = 128 + (image - 128) * (0.35, 2.8)[sector % 2]
                outliers.add(len(stack))
            stack.append(np.rint(image).clip(0, 255).astype(np.uint8))

    indices, report = select(stack, count=8)
    assert indices == sorted(set(indices))
    assert len(indices) == 8
    assert not outliers.intersection(indices)
    assert {z // 10 for z in indices} == set(range(4))
    repeated, _ = select(stack, count=8)
    assert indices == repeated
    json.dumps(report, allow_nan=False)


def test_population_exposure_is_representative_despite_one_missing_depth_bin():
    rng = np.random.default_rng(7)
    stack = []
    bright = set()
    # The predominant exposure is present in 15 of 16 depth bins. The rare
    # bright exposure appears in every bin, including the entire final bin.
    for z in range(160):
        center = 120
        if z % 10 == 0 or z >= 150:
            center = 180
            bright.add(z)
        image = rng.normal(center, 12, (64, 64))
        stack.append(np.rint(image).clip(0, 255).astype(np.uint8))

    indices, _ = select(stack)
    assert not bright.intersection(indices)
    assert len({z // 10 for z in indices}) == 15


def test_severe_exposure_gradient_present_in_every_section_is_rejected():
    rng = np.random.default_rng(183)
    gradient = np.linspace(12, 240, 128)
    stack = []
    for z in range(20):
        image = np.rint(gradient + rng.normal(0, 3, (128, 128))).clip(0, 255)
        stack.append((image if z % 2 else image.T).astype(np.uint8))
    with pytest.raises(ValueError):
        select(stack)


@pytest.mark.parametrize("background", [22, 231])
def test_nearly_empty_field_with_only_a_corner_of_tissue_is_rejected(background):
    rng = np.random.default_rng(47)
    stack = []
    for _ in range(16):
        # Most pixels are unsaturated and tissue in one corner gives the whole
        # image a nontrivial SD even though it is unsuitable as a volume guide.
        image = np.rint(rng.normal(background, 1, (128, 128))).astype(np.uint8)
        image[:28, :28] = tissue(rng)[:28, :28]
        stack.append(image)
    with pytest.raises(ValueError):
        select(stack)


def test_short_stack_never_fills_slots_by_repeating_sections():
    rng = np.random.default_rng(55)
    clean = [tissue(rng) for _ in range(5)]
    with pytest.raises(ValueError):
        select(clean)
    assert select(clean, count=5)[0] == list(range(5))


def test_too_few_usable_sections_never_silently_backfills_known_defects():
    rng = np.random.default_rng(119)
    clean = [tissue(rng) for _ in range(15)]
    blank = [np.full((128, 128), value, np.uint8) for value in (0, 128, 255)]
    with pytest.raises(ValueError):
        select(clean + blank)
