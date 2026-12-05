"""Evaluate a trained CFMNet checkpoint."""

import argparse
from pathlib import Path

from ultralytics import RTDETR


ROOT = Path(__file__).resolve().parent


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a CFMNet checkpoint.")
    parser.add_argument(
        "--model",
        default=str(ROOT / "runs" / "detect" / "CFMNet" / "weights" / "best.pt"),
        help="Path to a trained model checkpoint.",
    )
    parser.add_argument("--data", default=str(ROOT / "data.yaml"), help="Path to the dataset YAML file.")
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--device", default="0", help="CUDA device, such as 0, or 'cpu'.")
    parser.add_argument("--project", default=str(ROOT / "runs" / "val"))
    parser.add_argument("--name", default="CFMNet")
    return parser.parse_args()


def main():
    args = parse_args()
    model = RTDETR(args.model)
    metrics = model.val(
        data=args.data,
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=args.project,
        name=args.name,
    )
    print(metrics.results_dict)


if __name__ == "__main__":
    main()

