"""Ordered, memory-bounded FP32 inference for the released E1 model."""
from __future__ import annotations

from collections import deque
from itertools import islice
from numbers import Integral

import numpy as np
import torch


def parse_batch_size(value):
    if value == "auto":
        return value
    if isinstance(value, str) and value.isascii() and value.isdecimal():
        value = int(value)
    if isinstance(value, Integral) and not isinstance(value, bool) and value > 0:
        return int(value)
    raise ValueError("batch_size must be 'auto' or a positive integer")


def auto_batch_size(free_bytes, height, width, total):
    """Estimate an initial batch, allowing headroom for variable CUDA workspaces."""
    budget = max(0, int(free_bytes) - max(512 << 20, int(free_bytes) // 8))
    # FP32 E1, about 1.16 GiB per 1024 x 1024 section including activations.
    capacity = max(1, min(32, total, budget // (1184 * height * width)))
    return 1 << (int(capacity).bit_length() - 1)


@torch.inference_mode()
def _cpu_batch(model, reference, images):
    x = torch.from_numpy(np.stack(images).astype(np.float32) / np.float32(255))[:, None]
    inputs = torch.cat((x, reference.expand(len(images), -1, -1, -1)), dim=1)
    pixels = model(inputs)[:, 0].numpy()
    if not np.isfinite(pixels).all():
        raise ValueError("Nonfinite network output")
    return np.rint(np.clip(pixels * 255.0, 0, 255)).astype(np.uint8)


class _CudaPipeline:
    """Overlap byte transfers with FP32 compute, keeping two batches in flight."""

    def __init__(self, model, reference):
        self.model, self.reference = model, reference
        self.device = reference.device
        self.upload = torch.cuda.Stream(device=self.device)
        self.download = torch.cuda.Stream(device=self.device)
        # Match NumPy's FP32 normalization for every possible input byte.
        levels = np.arange(256, dtype=np.float32) / np.float32(255)
        self.levels = torch.from_numpy(levels).to(self.device)

    @torch.inference_mode()
    def submit(self, images):
        current = torch.cuda.current_stream(self.device)
        shape = (len(images), *images[0].shape)
        host = torch.empty(shape, dtype=torch.uint8, pin_memory=True)
        np.stack(images, out=host.numpy())
        target = torch.empty_like(host, pin_memory=True)
        with torch.cuda.stream(self.upload):
            data = host.to(self.device, non_blocking=True)
            uploaded = self.upload.record_event()
        current.wait_event(uploaded)
        data.record_stream(current)
        x = self.levels[data.long()].unsqueeze(1)
        ref = self.reference.expand(len(images), -1, -1, -1)
        # Do not leave the caller's math settings changed on failure or retry.
        previous = torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32
        try:
            torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
            with torch.autocast("cuda", enabled=False):
                pixels = self.model(torch.cat((x, ref), dim=1))[:, 0]
        finally:
            torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = previous
        finite = torch.isfinite(pixels).all()
        result = pixels.mul(255.0).clamp_(0, 255).round_().to(torch.uint8).contiguous()
        ready = current.record_event()
        with torch.cuda.stream(self.download):
            self.download.wait_event(ready)
            target.copy_(result, non_blocking=True)
            result.record_stream(self.download)
            done = self.download.record_event()
        return target, finite, done

    @staticmethod
    def collect(ticket):
        target, finite, done = ticket
        done.synchronize()
        if not finite.item():
            raise ValueError("Nonfinite network output")
        return target.numpy()


def _cuda_batches(pipeline, images, total, stats):
    pending = deque()
    buffered = []
    start = 0
    while start < total:
        size = min(stats["effective"], total - start)
        if len(buffered) < size:
            buffered.extend(islice(images, size - len(buffered)))
        if len(buffered) < size:
            raise ValueError("Missing input sections")
        try:
            ticket = pipeline.submit(buffered[:size])
        except RuntimeError as error:
            oom = (isinstance(error, torch.cuda.OutOfMemoryError)
                   or "cuda out of memory" in str(error).lower())
            if not oom or size == 1:
                raise
        else:
            pending.append((start, ticket))
            del buffered[:size]
            start += size
            if len(pending) == 2:
                z, completed = pending.popleft()
                yield z, pipeline.collect(completed)
            continue
        # Leave the exception scope before releasing cached allocations. Keep
        # all already-decoded sections in order, including the rejected tail.
        while pending:
            z, completed = pending.popleft()
            yield z, pipeline.collect(completed)
        torch.cuda.empty_cache()
        stats["effective"] = size // 2
        stats["oom_retries"] += 1
    while pending:
        z, completed = pending.popleft()
        yield z, pipeline.collect(completed)


def restore_batches(model, reference, images, total, batch_size, stats):
    """Yield (first Z, uint8 stack) and record the actual scheduling choices."""
    requested = parse_batch_size(batch_size)
    images = iter(images)
    cuda = reference.device.type == "cuda"
    free = int(torch.cuda.mem_get_info(reference.device)[0]) if cuda else None
    if requested == "auto":
        size = auto_batch_size(free, *reference.shape[-2:], total) if cuda else 1
    else:
        size = min(requested, total)
    stats.update(requested=requested, initial=size, effective=size, oom_retries=0,
                 free_bytes_at_start=free)
    if cuda:
        yield from _cuda_batches(_CudaPipeline(model, reference), images, total, stats)
    else:
        for start in range(0, total, size):
            count = min(size, total - start)
            group = list(islice(images, count))
            if len(group) != count:
                raise ValueError("Missing input sections")
            yield start, _cpu_batch(model, reference, group)
