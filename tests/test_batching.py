import json

import cv2
import numpy as np
import pytest
import torch

from vemdestripe import batching, optimized


def test_batch_size_policy():
    assert batching.parse_batch_size("auto") == "auto"
    assert batching.parse_batch_size("7") == 7
    for invalid in (None, 0, True, -3, "0", "16.0", "max", 1.5):
        with pytest.raises(ValueError):
            batching.parse_batch_size(invalid)
    choose = batching.auto_batch_size
    assert choose(0, 1024, 1024, 100) == 1
    assert choose(7 << 30, 1024, 1024, 100) == 4
    assert choose(11 << 30, 1024, 1024, 100) == 8
    assert choose(11 << 30, 2048, 2048, 100) == 2
    assert choose(23 << 30, 1024, 1024, 100) == 16
    assert choose(78 << 30, 1024, 1024, 100) == 32
    assert choose(78 << 30, 512, 512, 19) == 16


def test_oom_retry_keeps_pending_batch_and_decoded_tail(monkeypatch):
    calls = []

    class Pipeline:
        def submit(self, group):
            calls.append(list(group))
            if group[0] >= 8 and len(group) > 2:
                raise torch.cuda.OutOfMemoryError("CUDA out of memory")
            return group

        def collect(self, ticket):
            return ticket

    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    stats = dict(effective=8, oom_retries=0)
    result = list(batching._cuda_batches(Pipeline(), iter(range(19)), 19, stats))
    assert [z for z, _ in result] == [0, 8, 10, 12, 14, 16, 18]
    assert [x for _, group in result for x in group] == list(range(19))
    assert [len(x) for x in calls[:4]] == [8, 8, 4, 2]
    assert stats == dict(effective=2, oom_retries=2)


@pytest.mark.parametrize("size,error", [(1, torch.cuda.OutOfMemoryError), (8, RuntimeError)])
def test_unrecoverable_errors_propagate(size, error):
    class Pipeline:
        def submit(self, group):
            raise error("stop here")

    stats = dict(effective=size, oom_retries=0)
    with pytest.raises(error, match="stop here"):
        list(batching._cuda_batches(Pipeline(), iter(range(8)), 8, stats))
    assert stats["oom_retries"] == 0


def test_native_order_and_shared_reference():
    class Echo(torch.nn.Module):
        def forward(self, x):
            assert x.dtype == torch.float32
            assert torch.all(x[:, 1] == 0.25)
            return x[:, :1]

    images = np.arange(17 * 32 * 32, dtype=np.uint8).reshape(17, 32, 32)
    stats = {}
    batches = list(batching.restore_batches(Echo(), torch.full((1, 1, 32, 32), 0.25),
                                            images, len(images), 6, stats))
    assert [z for z, _ in batches] == [0, 6, 12]
    np.testing.assert_array_equal(np.concatenate([a for _, a in batches]), images)


@pytest.mark.skipif(not optimized.DEFAULT_CHECKPOINT.is_file(), reason="release checkpoint missing")
def test_whole_volume_calibration_and_progress(tmp_path):
    source = tmp_path / "png"
    source.mkdir()
    rng = np.random.default_rng(124)
    for i in reversed(range(19)):
        section = rng.integers(60, 180, size=(32, 64), dtype=np.uint8)
        assert cv2.imwrite(str(source / f"s{i}.png"), section)
    single = optimized.run_volume(source, tmp_path / "single", device="cpu")
    progress = []
    dest = tmp_path / "batch"
    batch = optimized.run_volume(source, dest, batch_size=4,
                                 progress=lambda i, n: progress.append((i, n)))
    assert single["batching"]["initial"] == 1
    assert batch["batching"]["effective"] == 4
    assert single["reference_files"] == batch["reference_files"]
    assert len(batch["reference_files"]) == 16
    assert batch["postprocessing"] == single["postprocessing"] == {
        "scheme": "trend_both_s16", "reference": "complete input volume"}
    assert progress == [(i, 19) for i in range(1, 20)]
    assert json.loads((dest / "processing.json").read_bytes())["batching"] == batch["batching"]
    assert sorted(p.name for p in (dest / "restored").glob("*.png")) == sorted(batch["input_files"])
