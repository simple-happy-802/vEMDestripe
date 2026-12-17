"""Fixed E1 inference and volume postprocessing for native grayscale PNGs."""
from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import hashlib
from io import BytesIO
import json
import mmap
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
from natsort import natsorted
import numpy as np
import torch

from .batching import parse_batch_size, restore_batches
from .model import DEFAULT_CHECKPOINT, create_model
from .optimized_alignment import fit_volume_luts
from .reference import build_reference
from .reference_quality import section_quality, select_spatial_references


CHECKPOINT_SHA256 = "9dc1c35debd78256c35419fb36dd2111c4176a0b9da30f3bdabf537f43d82321"


def ordered_map(pool, function, items, limit):
    """Map in input order with a bounded number of pending sections."""
    iterator = iter(items)
    pending = deque()
    for item in iterator:
        pending.append(pool.submit(function, item))
        if len(pending) == limit:
            yield pending.popleft().result()
    while pending:
        yield pending.popleft().result()


def read_section(path):
    data = path.read_bytes()
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError(f"Expected a PNG file: {path.name}")
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None or image.ndim != 2 or image.dtype != np.uint8:
        raise ValueError(f"Expected an 8-bit grayscale PNG: {path.name}")
    return image, hashlib.sha256(data).hexdigest()


def histogram(image):
    if image.size <= 2**24:
        counts = cv2.calcHist([image], [0], None, [256], [0, 256]).ravel().astype(np.float64)
        if counts.sum() != image.size:
            raise ValueError("Histogram lost pixel mass")
    else:
        counts = np.bincount(image.ravel(), minlength=256)
    return counts / image.size


def select_references(histograms):
    """Historical histogram-only selector, retained for reproducing previous runs."""
    levels = np.arange(256)
    means = histograms @ levels
    stds = np.sqrt(np.maximum(0, histograms @ (levels**2) - means**2))
    saturation = histograms[:, [0, 1, 254, 255]].sum(axis=1)
    eligible = np.flatnonzero((stds > 2) & (saturation < 0.4))
    if len(eligible) < 16:
        raise ValueError("At least 16 usable reference sections are required")

    def deviation(values):
        center = np.median(values[eligible])
        distance = np.abs(values - center)
        return distance / max(1, np.median(distance[eligible]))

    rank = deviation(means) + deviation(stds) + 4 * saturation
    return [int(group[np.argmin(rank[group])]) for group in np.array_split(eligible, 16)]


def _volume_paths(input_dir, output_dir, workers, reference_selection):
    input_dir = Path(input_dir).resolve()
    output_dir = Path(output_dir).resolve()
    if output_dir == input_dir or input_dir in output_dir.parents:
        raise ValueError("Choose an output directory outside the input directory")
    if output_dir.exists():
        raise FileExistsError(f"Output already exists: {output_dir}")
    if workers < 1:
        raise ValueError("workers must be positive")
    if reference_selection not in {"quality", "legacy"}:
        raise ValueError("reference_selection must be 'quality' or 'legacy'")
    paths = natsorted(
        sorted(p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() == ".png"),
        key=lambda p: p.name,
    )
    if len(paths) < 16:
        raise ValueError("Provide at least 16 grayscale PNG sections")
    return paths, output_dir


@dataclass
class _ScreenedVolume:
    paths: list
    shape: tuple
    hashes: list
    histograms: np.ndarray
    indices: list
    selection: dict

    def read_checked(self, index):
        path = self.paths[index]
        image, digest = read_section(path)
        if digest != self.hashes[index]:
            raise ValueError(f"Input changed during processing: {path.name}")
        return image

    def metadata(self):
        return {
            "shape_zyx": list(self.shape),
            "input_files": [path.name for path in self.paths],
            "input_sha256": {p.name: h for p, h in zip(self.paths, self.hashes)},
            "reference_files": [self.paths[i].name for i in self.indices],
            "reference_selection": self.selection,
        }


def _screen_volume(paths, workers, reference_selection):
    def inspect(path):
        image, digest = read_section(path)
        if any(size < 32 or size % 8 for size in image.shape):
            raise ValueError("Each XY dimension must be at least 32 and divisible by 8")
        features = section_quality(image) if reference_selection == "quality" else None
        return image.shape, digest, histogram(image), features

    with ThreadPoolExecutor(max_workers=workers) as readers:
        records = list(ordered_map(readers, inspect, paths, workers))
    shape = records[0][0]
    if any(record[0] != shape for record in records):
        raise ValueError("All input sections must have identical XY dimensions")
    input_hist = np.stack([record[2] for record in records])
    if reference_selection == "quality":
        indices, selection_info = select_spatial_references(input_hist, [record[3] for record in records])
    else:
        indices = select_references(input_hist)
        selection_info = {"version": "histogram-v1", "indices": indices}
    return _ScreenedVolume(paths, (len(paths), *shape), [r[1] for r in records], input_hist,
                           indices, {**selection_info, "mode": reference_selection})


def preview_references(input_dir, output_dir, workers=4, *, reference_selection="quality"):
    """Export the production selection and a native-grey reference contact sheet."""
    paths, output = _volume_paths(input_dir, output_dir, workers, reference_selection)
    selected = _screen_volume(paths, workers, reference_selection)
    side, gap, label, columns = 192, 12, 26, 4
    nrows = (len(selected.indices) + columns - 1) // columns
    sheet = np.full((nrows * (side + label + gap) + gap, columns * (side + gap) + gap), 255,
                    dtype=np.uint8)
    for tile, z in enumerate(selected.indices):
        image = selected.read_checked(z)
        height, width = image.shape
        scale = side / max(height, width)
        width = max(1, round(width * scale))
        height = max(1, round(height * scale))
        thumbnail = cv2.resize(image, (width, height),
                               interpolation=cv2.INTER_AREA if scale <= 1 else cv2.INTER_NEAREST)
        row, col = divmod(tile, columns)
        x = gap + col * (side + gap) + (side - width) // 2
        y = gap + row * (side + label + gap) + (side - height) // 2
        sheet[y:y+height, x:x+width] = thumbnail
        origin = (gap + col * (side + gap), gap + row * (side + label + gap) + side + 18)
        cv2.putText(sheet, f"z = {z}", origin, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 0, 1, cv2.LINE_AA)

    ok, png = cv2.imencode(".png", sheet)
    if not ok:
        raise OSError("Could not encode reference-section preview")
    record = {**selected.metadata(), "preview": {"file": "reference_sections.png",
              "grey_limits": [0, 255], "index_base": 0}}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as staging:
        ready = Path(staging) / "review"
        ready.mkdir()
        (ready / "reference_sections.png").write_bytes(png.tobytes())
        (ready / "reference_selection.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        ready.rename(output)
    return record


def run_volume(input_dir, output_dir, checkpoint=DEFAULT_CHECKPOINT, device="cpu", workers=4,
               progress=None, *, reference_selection="quality", regional_correction=False,
               batch_size="auto"):
    """Restore a PNG directory and return the completed processing record.

    Each section keeps its input filename. Progress receives completed and total
    inference section counts. A completed output directory has processing.json.
    """
    batch_size = parse_batch_size(batch_size)
    batching = {}
    started = perf_counter()
    paths, output_dir = _volume_paths(input_dir, output_dir, workers, reference_selection)
    if regional_correction:
        indices = [re.search(r"(\d+)$", path.stem) for path in paths]
        if any(match is None for match in indices):
            raise ValueError("Regional correction requires consecutive numbered PNG sections")
        z_indices = [int(match.group()) for match in indices]
        if any(b != a + 1 for a, b in zip(z_indices, z_indices[1:])):
            raise ValueError("Regional correction requires consecutively numbered sections without gaps")
    device = torch.device(device)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("Choose a CPU or CUDA device")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Choose CPU or install a CUDA-enabled PyTorch build.")
    checkpoint_bytes = Path(checkpoint).read_bytes()
    digest = hashlib.sha256(checkpoint_bytes).hexdigest()
    if digest != CHECKPOINT_SHA256:
        raise ValueError("Checkpoint checksum differs from the released E1 block32 weights")
    weights = torch.load(BytesIO(checkpoint_bytes), map_location="cpu", weights_only=True)
    model = create_model()
    model.load_state_dict(weights["model_state_dict"], strict=True)
    model.to(device).eval()
    del weights, checkpoint_bytes
    selected = _screen_volume(paths, workers, reference_selection)
    input_hist = selected.histograms
    def tensor(image):
        return torch.from_numpy(image.astype(np.float32) / 255.0)[None, None].to(device)

    reference = tensor(build_reference([selected.read_checked(i) for i in selected.indices], block_size=32))
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    volume_shape = selected.shape
    with TemporaryDirectory(prefix=".processing-", dir=output_dir.parent) as scratch:
        scratch = Path(scratch)
        # A disk-backed byte spool keeps the volume out of the Python heap.
        # Use an explicit mmap lifetime so the scratch file can be removed on Windows.
        with (scratch / "network_raw.bin").open("w+b") as stream:
            stream.truncate(int(np.prod(volume_shape)))
            with mmap.mmap(stream.fileno(), 0) as mapping:
                spool = np.ndarray(volume_shape, dtype=np.uint8, buffer=mapping)
                try:
                    source_hist = np.empty_like(input_hist)
                    def store_batch(z, raw):
                        spool[z:z + len(raw)] = raw
                        for offset, section in enumerate(raw):
                            source_hist[z + offset] = histogram(section)

                    pending_writes = deque()
                    with (
                        ThreadPoolExecutor(max_workers=workers) as readers,
                        ThreadPoolExecutor(max_workers=1) as spool_writer,
                    ):
                        images = ordered_map(readers, selected.read_checked, range(len(paths)), workers)
                        for z, raw in restore_batches(model, reference, images, len(paths),
                                                      batch_size, batching):
                            if len(pending_writes) == 2:
                                pending_writes.popleft().result()
                            pending_writes.append(spool_writer.submit(store_batch, z, raw))
                            if progress is not None:
                                for i in range(z, z + len(raw)):
                                    progress(i + 1, len(paths))
                        while pending_writes:
                            pending_writes.popleft().result()
                    luts = fit_volume_luts(source_hist, input_hist)
                    restored = scratch / "restored"
                    restored.mkdir()

                    compression = 0 if device.type == "cuda" else 1
                    def save_section(z):
                        final = cv2.LUT(spool[z], luts[z])
                        ok, encoded = cv2.imencode(".png", final, [cv2.IMWRITE_PNG_COMPRESSION, compression])
                        if not ok:
                            raise OSError(f"PNG encoding failed for {paths[z].name}")
                        (restored / paths[z].name).write_bytes(encoded.tobytes())

                    with ThreadPoolExecutor(max_workers=workers) as writers:
                        for _ in ordered_map(writers, save_section, range(len(paths)), workers):
                            pass
                finally:
                    del spool

        ready = scratch / "complete"
        ready.mkdir()
        postprocessing = {"scheme": "trend_both_s16", "reference": "complete input volume"}
        if regional_correction:
            from .regional import correct_restored_sections

            regional = correct_restored_sections(selected, restored, scratch, read_section)
            postprocessing["regional"] = regional
            (scratch / regional["decision_file"]).rename(ready / regional["decision_file"])
        restored.rename(ready / "restored")
        record = {
            "status": "complete",
            "workflow": "fixed-e1-block32-v2" if reference_selection == "quality" else "fixed-e1-block32-v1",
            "checkpoint_sha256": digest,
            "device": str(device),
            "batching": batching,
            **selected.metadata(),
            "reference_block_size": 32,
            "postprocessing": postprocessing,
            "processing_seconds": perf_counter() - started,
        }
        (ready / "processing.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        ready.rename(output_dir)
    return record
