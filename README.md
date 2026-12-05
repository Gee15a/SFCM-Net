# SFCM-Net

**Spatial-Frequency Contextual Multi-Scale Network for High-Aspect-Ratio Industrial Defect Detection**

SFCM-Net is an RT-DETR-based detector for industrial defects with high aspect ratios, weak local responses, and complex textured backgrounds. This repository contains the model configuration and a modified Ultralytics 8.3.59 implementation.

## Model

The model configuration is `ultralytics/cfg/models/rt-detr/SFCM-Net.yaml`. The implementation combines context-guided feature extraction, multi-scale feature processing, cross-scale fusion, and wavelet and frequency-aware downsampling.

## Repository contents

- `ultralytics/cfg/models/rt-detr/SFCM-Net.yaml`: SFCM-Net architecture.
- `ultralytics/nn/Addmodules/`: custom network modules.
- `train.py`, `val.py`, and `predict.py`: training, evaluation, and inference entry points.
- `data.yaml`: example configuration for a six-class fabric-defect dataset.

Dataset files and trained weights are not included.

## Installation

Use Python 3.10 or 3.11. Install a PyTorch version compatible with your CUDA setup, then install this repository in editable mode:

~~~bash
python -m venv .venv
# Activate the environment, then run:
python -m pip install --upgrade pip
python -m pip install -e .
~~~

## Dataset format

Update `data.yaml` with your dataset path, number of classes, and class names. The example expects the Ultralytics detection layout:

~~~text
dataset/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── labels/
    ├── train/
    ├── val/
    └── test/
~~~

## Training

~~~bash
python train.py --data data.yaml --epochs 300 --imgsz 640 --batch 8 --device 0
~~~

The default output directory is `runs/detect/SFCM-Net/`. The best checkpoint is normally saved to `runs/detect/SFCM-Net/weights/best.pt`.

## Evaluation

~~~bash
python val.py --model runs/detect/SFCM-Net/weights/best.pt --data data.yaml --split test --imgsz 640 --device 0
~~~

## Inference

~~~bash
python predict.py --model runs/detect/SFCM-Net/weights/best.pt --source path/to/image-or-video --conf 0.5
~~~

## License

This repository includes modified Ultralytics source code and is distributed under the GNU Affero General Public License v3.0 (AGPL-3.0). See `LICENSE` and `NOTICE.md` for details.

When using SFCM-Net in research, please cite the associated paper and the upstream Ultralytics project.