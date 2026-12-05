"""Train the CFMNet RT-DETR model."""

import argparse
from pathlib import Path

from ultralytics import RTDETR


ROOT = Path(__file__).resolve().parent
MODEL_CONFIG = ROOT / "ultralytics" / "cfg" / "models" / "rt-detr" / "SFCM-Net.yaml"


def parse_args():
    parser = argparse.ArgumentParser(description="Train CFMNet on an Ultralytics detection dataset.")
    parser.add_argument("--data", default=str(ROOT / "data.yaml"), help="Path to the dataset YAML file.")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="0", help="CUDA device, such as 0, or 'cpu'.")
    parser.add_argument("--project", default=str(ROOT / "runs" / "detect"))
    parser.add_argument("--name", default="CFMNet")
    return parser.parse_args()


def main():
    args = parse_args()
    model = RTDETR(str(MODEL_CONFIG))
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        project=args.project,
        name=args.name,
    )


if __name__ == "__main__":
    main()

