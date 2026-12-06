"""Optional spatial photometric correction of registered native uint8 image stacks.

Apply after E1 and sigma16. Detect isolated half-fields from raw data. Estimate
two monotone tone curves from adjacent sections, then apply them to the current
section only. Coordinates and fixed lists of candidate planes are not inputs.
"""

import csv


import cv2
import numpy as np


def screen_volume(raw):
    N = 32
    small = np.stack(
        [cv2.resize(im, (N, N), interpolation=cv2.INTER_AREA) for im in raw]
    ).astype(np.float32)
    xy = (np.arange(N) + 0.5) / N - 0.5
    x, y = np.meshgrid(xy, xy)
    orient = []
    masks = []
    edges = []
    for deg in range(0, 180, 5):
        a = np.deg2rad(deg)
        u = np.cos(a) * x + np.sin(a) * y
        for offset in np.arange(-0.15, 0.151, 0.05):
            d = u - offset
            m = d > 0
            frac = m.mean()
            if not 0.35 <= frac <= 0.65:
                continue
            near0 = (d < 0) & (d >= -0.085)
            near1 = (d > 0) & (d <= 0.085)
            orient.append((deg, offset, frac))
            masks.append(m / m.sum() - (~m) / (~m).sum())
            edges.append(near1 / near1.sum() - near0 / near0.sum())
    M = np.stack(masks).reshape(-1, N * N).T.astype(np.float32)
    E = np.stack(edges).reshape(-1, N * N).T.astype(np.float32)
    center = np.median(small, axis=(1, 2))
    adj = small - center[:, None, None]
    ref = np.median(
        np.stack(
            [
                adj[np.clip(np.arange(len(raw)) + i, 0, len(raw) - 1)]
                for i in [-2, -1, 1, 2]
            ]
        ),
        axis=0,
    )
    resid = adj - ref
    A = small.reshape(-1, N * N) @ M
    B = resid.reshape(-1, N * N) @ M
    C = resid.reshape(-1, N * N) @ E
    R = np.sign(B) * A
    S = np.sign(B) * C
    score = np.minimum(np.abs(B), np.maximum(R, 0)) * np.clip(
        S / (np.abs(B) + 1), 0, 1.1
    )
    score *= np.clip(np.abs(B) / (2 * resid.std((1, 2))[:, None] + 1e-6), 0, 1)
    best = score.argmax(1)
    return [
        (float(score[z, j]), np.deg2rad(orient[j][0]), float(orient[j][1]))
        for z, j in enumerate(best)
    ]


def signed_distance(shape, a, offset):
    h, w = shape
    y, x = np.ogrid[:h, :w]
    return (
        np.cos(a) * ((x + 0.5) / w - 0.5) + np.sin(a) * ((y + 0.5) / h - 0.5) - offset
    )


def region_step(image, regions):
    return image[regions[1]].mean() - image[regions[0]].mean()


def find_edge(raw, z, angle, offset):
    h, w = raw.shape[1:]
    blur = cv2.GaussianBlur(raw[z], (0, 0), 2)
    edge = cv2.Canny(blur, 18, 38)
    lines = cv2.HoughLinesP(
        edge,
        1,
        np.pi / 720,
        threshold=70,
        minLineLength=max(16, round(0.23 * min(w, h))),
        maxLineGap=max(3, round(0.02 * min(w, h))),
    )
    matches = []
    for x1, y1, x2, y2 in [] if lines is None else np.asarray(lines).reshape(-1, 4):
        dx, dy = float(x2 - x1), float(y2 - y1)
        a = np.arctan2(dx / w, -dy / h)
        if np.cos(a - angle) < 0:
            a += np.pi
        off = np.cos(a) * (((x1 + x2) / 2 + 0.5) / w - 0.5) + np.sin(a) * (
            ((y1 + y2) / 2 + 0.5) / h - 0.5
        )
        da = abs(np.arctan2(np.sin(a - angle), np.cos(a - angle)))
        if da < np.deg2rad(17) and abs(off - offset) < 0.13:
            matches.append((np.hypot(dx, dy), a, off))
    return max(matches) if matches else None


def photometric_mask(raw, z, distance):
    # Fit region membership from the current section's brightness, local texture
    # and its low-frequency residual against nearby raw sections.
    now = raw[z].astype("float32")
    near = np.median(
        [
            cv2.GaussianBlur(raw[z + j].astype("float32"), (0, 0), 5)
            for j in (-2, -1, 1, 2)
        ],
        axis=0,
    )
    local = cv2.GaussianBlur(now, (0, 0), 4)
    delta = local - near
    tex = cv2.GaussianBlur(np.abs(now - local), (0, 0), 4)
    feature = np.uint8(np.clip(np.stack([local, 128 + delta, tex * 5], axis=2), 0, 255))
    anchors = [distance < -0.15, distance > 0.15]
    centers = np.array([np.median(delta[m]) for m in anchors])
    prediction = np.abs(delta - centers[1]) < np.abs(delta - centers[0])
    state = np.where(prediction, cv2.GC_PR_FGD, cv2.GC_PR_BGD).astype("uint8")
    for j, m in enumerate(anchors):
        confident = m & (
            np.abs(delta - centers[j]) < max(abs(np.diff(centers)[0]) * 0.22, 5)
        )
        state[confident] = cv2.GC_FGD if j else cv2.GC_BGD
    if not (np.any(state == cv2.GC_FGD) and np.any(state == cv2.GC_BGD)):
        return np.clip(distance * min(distance.shape) / 2 + 0.5, 0, 1)
    cv2.setRNGSeed(42)
    cv2.grabCut(
        feature,
        state,
        None,
        np.zeros((1, 65)),
        np.zeros((1, 65)),
        3,
        cv2.GC_INIT_WITH_MASK,
    )
    pos = ((state == 1) | (state == 3)).astype("uint8")
    # Keep the two macroscopic regions; small tissue-related islands don't define a field.
    for key in (1, 0):
        n, lab, stats, _ = cv2.connectedComponentsWithStats(
            (pos == key).astype("uint8")
        )
        ids = np.flatnonzero(stats[1:, cv2.CC_STAT_AREA] < 0.008 * pos.size) + 1
        if len(ids):
            pos[np.isin(lab, ids)] = 1 - key
    return cv2.GaussianBlur(pos.astype("float32"), (0, 0), 1.4)


def correct_plane(raw, full, z, entry):
    strength, coarse, c0 = entry

    img = full[z]
    info = dict(
        z=z,
        score=strength,
        status="below_threshold",
        line_length=0.0,
        gain_negative=1.0,
        gain_positive=1.0,
    )
    if strength < 25 or z < 2 or z >= len(raw) - 2:
        return img, info
    line = find_edge(raw, z, coarse, c0)
    if line is None:
        info["status"] = "no_matching_long_edge"
        return img, info
    length, a, offset = line
    d = signed_distance(raw.shape[1:], a, offset)
    region = [d < -0.035, d > 0.035]
    # A black acquisition border has no recoverable texture. Treat it as missing data.
    for side in region:
        pixels = raw[z][side]
        if (
            not pixels.size
            or np.mean((pixels <= 1) | (pixels >= 254)) > 0.20
            or np.ptp(np.percentile(pixels, [10, 90])) < 8
        ):
            info["status"] = "missing_or_flat_region"
            return img, info
    jumps = np.array(
        [region_step(raw[z], region) - region_step(raw[z + i], region) for i in (-1, 1)]
    )
    info["line_length"] = float(length)
    if jumps.prod() <= 0 or min(abs(jumps)) < 20:
        info["status"] = "inconsistent_neighbors"
        return img, info
    # Estimate a monotone intensity map per region from neighbour quantiles.
    # Only the current section supplies image pixels for the output.
    alpha = photometric_mask(raw, z, signed_distance(raw.shape[1:], coarse, c0))
    # For a confirmed artifact, the native plane retains grayscale levels that
    # the network and its 8-bit per-section lookup table may have merged.
    source = raw[z]
    curves = []
    for side in [alpha < 0.01, alpha > 0.99]:
        if np.count_nonzero(side) < 0.10 * img.size:
            info["status"] = "insufficient_region"
            return img, info
        quantiles = [1, 10, 50, 90, 99]
        current = np.percentile(source[side], quantiles)
        target = np.median(
            [np.percentile(full[z + j][side], quantiles) for j in (-2, -1, 1, 2)],
            axis=0,
        )
        knots = np.r_[0, current, 255]
        values = np.r_[0, target, 255]
        knots, idx = np.unique(knots, return_index=True)
        curves.append(np.interp(np.arange(256), knots, values[idx]))
    mixed = ((1 - alpha) * curves[0][source] + alpha * curves[1][source]).astype(
        "float32"
    )
    target_mean = np.median([full[z + j].mean() for j in (-2, -1, 1, 2)])
    lower, upper = -255.0, 255.0
    best = None
    best_error = float("inf")
    for _ in range(23):
        offset = (lower + upper) / 2
        trial = np.clip(np.rint(mixed + offset), 0, 255).astype("uint8")
        delta = trial.mean() - target_mean
        if abs(delta) < best_error:
            best, best_error = trial, abs(delta)
        if delta > 0:
            upper = offset
        else:
            lower = offset
    result = best
    info.update(
        status="applied",
        gain_negative=float((curves[0][190] - curves[0][65]) / 125),
        gain_positive=float((curves[1][190] - curves[1][65]) / 125),
    )
    return result, info


class _SectionStack:
    """Read ordered XY sections on demand while retaining native stack dimensions."""

    def __init__(self, shape, read):
        self.shape = shape
        self.read = read

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, z):
        return self.read(z)

    def __iter__(self):
        return (self.read(z) for z in range(len(self)))


def correct_restored_sections(selected, restored, staging, read_png):
    """All regional fits use immutable sigma16 neighbours, including adjacent candidates."""
    raw = _SectionStack(selected.shape, selected.read_checked)
    aligned = _SectionStack(
        selected.shape, lambda z: read_png(restored / selected.paths[z].name)[0]
    )
    patches = staging / "regional_patches"
    patches.mkdir()
    report = staging / "regional_decisions.csv"
    changed = []
    with report.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("z_index", "filename", "screen_score", "decision"))
        for z, entry in enumerate(screen_volume(raw)):
            name = selected.paths[z].name
            status = "below_threshold"
            if z < 2 or z >= len(raw) - 2:
                status = "end_section"
            elif entry[0] >= 25:
                plane, info = correct_plane(raw, aligned, z, entry)
                status = info["status"]
                if status == "applied":
                    ok, encoded = cv2.imencode(
                        ".png", plane, [cv2.IMWRITE_PNG_COMPRESSION, 1]
                    )
                    if not ok:
                        raise OSError(f"PNG encoding failed for {name}")
                    (patches / name).write_bytes(encoded.tobytes())
                    changed.append(name)
            writer.writerow((z, name, entry[0], status))
    for name in changed:
        (patches / name).replace(restored / name)
    return {
        "scheme": "native-anchored-half-field-v1",
        "applied_sections": len(changed),
        "decision_file": report.name,
    }
