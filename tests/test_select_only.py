import json
import sys

import cv2
import numpy as np
import pytest

import infer_optimized as cli
from vemdestripe import optimized


def test_selection_only_uses_production_indices_without_checkpoint(tmp_path, monkeypatch):
    inputs = tmp_path / "input"
    inputs.mkdir()
    generator = np.random.default_rng(47)
    # Reverse insertion order also exercises natural filename sorting.
    for z in reversed(range(24)):
        image = np.clip(generator.normal(120 + z % 3, 20, (32, 64)), 0, 255).astype(np.uint8)
        if z in (4, 14):
            image[:, :32] = 0
        assert cv2.imwrite(str(inputs / f"slice_{z}.png"), image)
    preview_dir = tmp_path / "review"
    monkeypatch.setattr(sys, "argv", ["infer_optimized", "--select-only", "--input-dir", str(inputs),
                        "--output-dir", str(preview_dir), "--checkpoint", str(tmp_path / "missing.pth")])
    cli.main()
    review = json.loads((preview_dir / "reference_selection.json").read_text(encoding="utf-8"))
    report = review["reference_selection"]
    assert report["mode"] == "quality" and report["version"]
    assert len(report["indices"]) == len(set(report["indices"])) == 16
    assert not {4, 14}.intersection(report["indices"])
    assert review["reference_files"] == [f"slice_{z}.png" for z in report["indices"]]
    assert review["preview"]["grey_limits"] == [0, 255]
    assert cv2.imread(str(preview_dir / "reference_sections.png"), cv2.IMREAD_GRAYSCALE) is not None
    assert not (preview_dir / "restored").exists()
    # A real E1 run is also checked wherever the optional release weights are installed.
    if optimized.DEFAULT_CHECKPOINT.is_file():
        full = optimized.run_volume(inputs, tmp_path / "full")
        for key in ("shape_zyx", "input_files", "input_sha256", "reference_files", "reference_selection"):
            assert review[key] == full[key]
    with pytest.raises(FileExistsError):
        cli.main()


def test_selection_only_rejects_insufficient_usable_sections(tmp_path):
    inputs = tmp_path / "input"
    inputs.mkdir()
    for z in range(16):
        assert cv2.imwrite(str(inputs / f"slice_{z}.png"), np.zeros((32, 32), dtype=np.uint8))
    with pytest.raises(ValueError, match="usable references"):
        optimized.preview_references(inputs, tmp_path / "review")
    assert not (tmp_path / "review").exists()
