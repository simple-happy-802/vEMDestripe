"""Select representative brightness guides using only the acquired XY sections."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from operator import index

import cv2
import numpy as np


@dataclass(frozen=True)
class SectionQuality:
    # Fractions and contrast-normalized changes in a coarse map of the native field.
    largest_suspect_region: float
    suspect_area: float
    peak_extreme_fraction: float
    broad_extreme_fraction: float
    directional_span: float
    field_span: float
    typical_tile_sd: float


def _largest_region(mask):
    if not mask.any():
        return 0.0
    _, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=4)
    return float(stats[1:, cv2.CC_STAT_AREA].max() / mask.size)


def section_quality(image: np.ndarray) -> SectionQuality:
    """Measure dark/bright clusters, locally flat areas and broad illumination changes.

    Tile means and standard deviations use native pixels. All spatial gates are
    relative to the field of view, so the grid applies to different image sizes.
    """
    image = np.asarray(image)
    if image.ndim != 2 or not image.size or image.dtype != np.uint8:
        raise ValueError("Reference screening requires a nonempty 2-D uint8 image")
    h, w = image.shape
    ny, nx = min(16, max(1, h // 8)), min(16, max(1, w // 8))
    ys = np.linspace(0, h, ny + 1, dtype=int)
    xs = np.linspace(0, w, nx + 1, dtype=int)
    means = np.empty((ny, nx))
    sds = np.empty_like(means)
    for iy in range(ny):
        for ix in range(nx):
            tile = image[ys[iy]:ys[iy + 1], xs[ix]:xs[ix + 1]]
            mu, sd = cv2.meanStdDev(tile)
            means[iy, ix], sds[iy, ix] = mu.item(), sd.item()
    def tail_map(lo, hi):
        binary = cv2.inRange(image, lo, hi)
        return cv2.resize(binary, (nx, ny), interpolation=cv2.INTER_AREA) / 255.0

    dark_tail, bright_tail = tail_map(0, 16), tail_map(239, 255)
    center, texture = np.median(means), float(np.median(sds))
    far = max(20.0, 1.5 * texture)
    flat = sds < max(2.5, 0.50 * texture)
    dark = (dark_tail >= 0.5) | (flat & (means < center - far))
    bright = (bright_tail >= 0.5) | (flat & (means > center + far))
    has_textured_tissue = np.mean(sds >= 5) >= 0.02
    blank = (sds < max(1.5, 0.12 * texture)) & has_textured_tissue
    blank |= ((means <= 32) | (means >= 223)) & (sds < 3.0)
    broad_grid = (min(8, nx), min(8, ny))
    broad_peak = max(cv2.resize(tail, broad_grid, interpolation=cv2.INTER_AREA).max()
                     for tail in (dark_tail, bright_tail))
    def spread(values):
        lo, hi = np.percentile(values, [10, 90])
        return float(hi - lo)

    # Row/column medians suppress isolated organelles in the directional measure.
    direction = max(spread(np.median(means, axis=0)), spread(np.median(means, axis=1)))
    return SectionQuality(
        largest_suspect_region=max(_largest_region(dark), _largest_region(bright), _largest_region(blank)),
        suspect_area=float(np.mean(dark | bright | blank)),
        peak_extreme_fraction=float(max(dark_tail.max(), bright_tail.max())),
        broad_extreme_fraction=float(broad_peak),
        directional_span=direction, field_span=spread(means), typical_tile_sd=texture,
    )


def _cohort(indices, brightness, log_contrast, sectors, count):
    """Find a joint brightness/contrast neighbourhood, anchored at an observed section."""
    mean_radius, log_radius = 8.0, np.log(1.20)
    coordinates = np.column_stack((brightness / mean_radius, log_contrast / log_radius))
    # Search representative observed points, at quarter-radius resolution.
    # Choose the point nearest each bin centre to avoid a preference for early Z.
    points = coordinates[indices]
    bins = np.rint(points * 4).astype(int)
    distance = np.sum((points * 4 - bins) ** 2, axis=1)
    order = np.argsort(distance, kind="stable")
    _, first = np.unique(bins[order], axis=0, return_index=True)
    anchors = indices[order[first]]
    mid = np.median(points, axis=0)
    best_key = None
    chosen = None
    # Qualified small cohorts are uncommon; search every observed centre before
    # declaring a shortfall if binning misses a feasible group.
    for candidates in (anchors, indices):
        for anchor in candidates:
            delta = np.abs(points - coordinates[anchor])
            group = indices[np.max(delta, axis=1) <= 1 + 1e-12]
            if len(group) < count:
                continue
            coverage = len(np.unique(sectors[group])) / count
            support = len(group) / len(indices)
            deviation = float(np.abs(coordinates[anchor] - mid).sum())
            # A rare exposure can occur at every depth. Prefer the jointly typical
            # exposure while rewarding support and longitudinal coverage.
            merit = (0.5 + 0.5 * coverage) * np.sqrt(support) / (1 + deviation)
            key = (merit, coverage, support, -int(anchor))
            if best_key is None or key > best_key:
                best_key, chosen = key, (int(anchor), group)
        if chosen is not None or len(anchors)==len(indices):
            break
    return chosen


def select_spatial_references(histograms, features, count=16):
    """Return selected native Z indices and a JSON-serializable selection report."""
    count = index(count)
    hist = np.asarray(histograms, dtype=np.float64)
    if (count < 1 or hist.ndim != 2 or hist.shape[1] != 256 or len(features) != len(hist)
            or not np.isfinite(hist).all() or np.any(hist < 0) or not np.allclose(hist.sum(1), 1)):
        raise ValueError("Expected one normalized 256-bin histogram and spatial record per section, and a positive count")
    if len(hist) < count:
        raise ValueError(f"Need {count} reference sections; only {len(hist)} sections were supplied")
    levels = np.arange(256, dtype=float)
    means = hist @ levels
    contrast = np.sqrt(np.maximum(0, hist @ (levels ** 2) - means ** 2))
    saturation = hist[:, [0, 1, 254, 255]].sum(1)
    def field(name):
        return np.array([getattr(record, name) for record in features])
    largest = field("largest_suspect_region")
    affected = field("suspect_area")
    broad_peak = field("broad_extreme_fraction")
    texture = field("typical_tile_sd")
    direction = field("directional_span")
    span = field("field_span")
    failures = {
        "low_contrast": contrast <= 2.0,
        "extreme_pixels": saturation >= 0.12,
        "large_suspect_region": largest >= 0.03125,
        "concentrated_extreme_pixels": broad_peak >= 0.5,
        "extensive_suspect_tiles": affected >= 0.12,
        "uneven_field": ((direction > np.maximum(40, 1.8 * texture)) |
                         (span > np.maximum(48, 3.5 * texture))),
    }
    eligible = np.flatnonzero(~np.logical_or.reduce(list(failures.values())))
    counts = {reason:int(mask.sum()) for reason,mask in failures.items()}
    if len(eligible) < count:
        reasons = ", ".join(f"{key}={val}" for key,val in counts.items() if val)
        raise ValueError(f"Need {count} usable references; {len(eligible)}/{len(hist)} passed spatial screening ({reasons})")
    sectors = np.arange(len(hist)) * count // len(hist)
    log_contrast = np.log(np.maximum(contrast, 1e-6))
    cohort = _cohort(eligible, means, log_contrast, sectors, count)
    if cohort is None:
        raise ValueError(f"{len(eligible)} sections passed spatial screening, but no group of {count} met the joint brightness and contrast limits")
    anchor, pool = cohort
    # Within the compact cohort, favour typical intensities, spatial uniformity,
    # and sections without locally concentrated tails even below the hard gates.
    spatial_cost = (24 * largest + 5 * affected + 2 * field("peak_extreme_fraction")
                    + 0.55 * direction / np.maximum(10,texture)
                    + 0.25 * span / np.maximum(10,texture))
    cdf = np.cumsum(hist, axis=1)
    central_span = np.argmax(cdf >= 0.90, axis=1) - np.argmax(cdf >= 0.10, axis=1)
    # Target the typical *usable input*, even when the most densely occupied
    # brightness bin is displaced from the centre of the volume.
    target = (np.median(means[eligible]), np.median(contrast[eligible]),
              np.median(central_span[eligible]))
    errors = np.array([np.abs(means-target[0])/2, np.abs(contrast-target[1])/1.5,
                       np.abs(central_span-target[2])/3])
    cost = (errors.max(axis=0) + 0.25*errors.sum(axis=0) + 0.35*spatial_cost + 4*saturation)
    selected = []
    for sector in np.unique(sectors[pool]):
        local = pool[sectors[pool] == sector]
        center = (sector + 0.5) * len(hist) / count - 0.5
        rank = cost[local] + 0.15 * np.abs(local-center) / (len(hist)/count)
        selected.append(int(local[np.argmin(rank)]))
    occupied = len(selected)
    while len(selected) < count:
        available = np.setdiff1d(pool, selected, assume_unique=True)
        nearest = np.min(np.abs(available[:, None]-np.array(selected)),axis=1)
        spread = available[nearest >= 0.75 * nearest.max()]
        selected.append(int(spread[np.argmin(cost[spread])]))
    selected.sort()
    report = {
        "version":"spatial-v1", "indices":selected, "total_sections":len(hist),
        "spatially_eligible":int(len(eligible)), "cohort_size":int(len(pool)),
        "rejections_by_reason":counts, "depth_bins_covered":occupied, "depth_bins_total":count,
        "cohort_anchor_z":anchor, "cohort_mean_radius":8.0, "cohort_contrast_factor":1.20,
        "selected":[{"z":i, "mean":float(means[i]), "sd":float(contrast[i]), "p90_minus_p10":int(central_span[i]),
                     "saturated_fraction":float(saturation[i]), **asdict(features[i])} for i in selected],
    }
    return selected, report
