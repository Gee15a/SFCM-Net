"""Run image or video inference with a trained CFMNet checkpoint."""

import argparse
from pathlib import Path

from ultralytics import RTDETR


ROOT = Path(__file__).resolve().parent


def parse_args():
    parser = argparse.ArgumentParser(description="Run CFMNet inference.")
    parser.add_argument(
        "--model",
        default=str(ROOT / "runs" / "detect" / "CFMNet" / "weights" / "best.pt"),
        help="Path to a trained model checkpoint.",
    )
    parser.add_argument("--source", required=True, help="Image, video, directory, or stream source.")
    parser.add_argument("--conf", type=float, default=0.5, help="Minimum confidence threshold.")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", default="0", help="CUDA device, such as 0, or 'cpu'.")
    parser.add_argument("--project", default=str(ROOT / "predict"))
    parser.add_argument("--name", default="CFMNet")
    return parser.parse_args()


def main():
    args = parse_args()
    model = RTDETR(args.model)
    model.predict(
        source=args.source,
        conf=args.conf,
        imgsz=args.imgsz,
        device=args.device,
        project=args.project,
        name=args.name,
        save=True,
    )


if __name__ == "__main__":
    main()

