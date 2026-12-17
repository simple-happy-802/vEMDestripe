"""Run fixed E1 inference and postprocessing on a directory of PNG sections."""
import argparse
from pathlib import Path

import cv2
import torch

from vemdestripe.batching import parse_batch_size
from vemdestripe.optimized import DEFAULT_CHECKPOINT, preview_references, run_volume


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--workers", type=int, default=4, help="PNG I/O workers")
    parser.add_argument("--batch-size", type=parse_batch_size, default="auto", metavar="auto|N",
                        help="Choose from free CUDA memory and section size (CPU: 1), or request N sections")
    parser.add_argument("--reference-selection", choices=("quality", "legacy"), default="quality",
                        help="Screen section quality (default) or reproduce the original histogram selector")
    parser.add_argument("--select-only", action="store_true",
                        help="Export reference filenames and a thumbnail sheet without loading network weights")
    parser.add_argument("--regional-correction", action="store_true",
                        help="Correct isolated XY half-field intensity steps after sigma16 (default: off)")
    args = parser.parse_args()
    if args.select_only and args.regional_correction:
        parser.error("--regional-correction requires inference; omit --select-only")
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    if args.select_only:
        record = preview_references(args.input_dir, args.output_dir, args.workers,
                                    reference_selection=args.reference_selection)
        print(f"Selected {len(record['reference_files'])} sections from {record['shape_zyx'][0]}")
        print(f"Preview: {args.output_dir / 'reference_sections.png'}")
        print(f"Selection: {args.output_dir / 'reference_selection.json'}")
        return
    record = run_volume(args.input_dir, args.output_dir, args.checkpoint, args.device, args.workers,
                        reference_selection=args.reference_selection, regional_correction=args.regional_correction,
                        batch_size=args.batch_size)
    stats = record["batching"]
    print(f"Batch size: {stats['initial']} initial, {stats['effective']} effective, "
          f"{stats['oom_retries']} OOM retries")
    print(f"Restored {record['shape_zyx'][0]} sections in {record['processing_seconds']:.3f} s")
    print(f"Results: {args.output_dir / 'restored'}")


if __name__ == "__main__":
    main()
