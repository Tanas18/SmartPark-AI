"""Fine-tune an ACPDS specialist without replacing the general detector.

Run from the repository root with the converted yolo_acpds dataset available.
Only train/val are passed to the trainer. Review validation metrics before export.
"""
from argparse import ArgumentParser
from pathlib import Path

import torch
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "dataset/yolo_acpds/data.yaml")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/acpds")
    args = parser.parse_args()
    if not args.data.is_file():
        parser.error(f"Missing dataset configuration: {args.data}")
    if args.output.exists():
        parser.error("Choose a new output folder to preserve existing checkpoints.")
    torch.set_num_threads(4)
    model = YOLO(str(ROOT / "models/smartpark_yolo_v3.pt"))
    model.train(
        data=str(args.data.resolve()), project=str(args.output.resolve().parent),
        name=args.output.name, device="cpu", imgsz=640, batch=4, epochs=4,
        freeze=10, workers=0, optimizer="AdamW", lr0=.00025, lrf=.15,
        warmup_epochs=.5, warmup_bias_lr=.0005, amp=False, plots=False,
        save_period=1, seed=42, scale=.2, translate=.04, degrees=6,
        mosaic=0, close_mosaic=0, verbose=False, cache=False,
    )


if __name__ == "__main__":
    main()
