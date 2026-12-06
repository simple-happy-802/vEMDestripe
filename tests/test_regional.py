import csv
import json
import sys

import cv2
import numpy as np

import infer_optimized as cli


def test_optimized_cli_only_changes_isolated_half_field_when_enabled(tmp_path, monkeypatch):
    source = tmp_path / "input"
    source.mkdir()
    tissue = np.random.default_rng(38).integers(85, 170, size=(192, 192), dtype=np.uint8)
    for z in range(24):
        plane = tissue.copy()
        if z == 12:
            plane[:, :96] -= 55
            plane[:, 96:] += 55
        (source / f"slice_{z:04d}.png").write_bytes(cv2.imencode(".png", plane)[1].tobytes())

    default, regional = tmp_path / "default", tmp_path / "regional"
    for folder, flags in [(default, []), (regional, ["--regional-correction"])]:
        monkeypatch.setattr(sys, "argv", ["infer_optimized", "--input-dir", str(source),
                            "--output-dir", str(folder), "--device", "cpu", *flags])
        cli.main()

    assert not (default / "regional_decisions.csv").exists()
    assert "regional" not in json.loads((default / "processing.json").read_text())["postprocessing"]
    with (regional / "regional_decisions.csv").open(newline="") as stream:
        decisions = list(csv.DictReader(stream))
    assert [row["filename"] for row in decisions if row["decision"] == "applied"] == ["slice_0012.png"]
    assert len(decisions) == 24
    changed = [row["filename"] for row in decisions if
               (regional / "restored" / row["filename"]).read_bytes() !=
               (default / "restored" / row["filename"]).read_bytes()]
    assert changed == ["slice_0012.png"]
