# CFMNet

This repository contains the CFMNet object detector implemented as an RT-DETR model in the modified Ultralytics codebase.

The model configuration is [CFMNet.yaml](ultralytics/cfg/models/rt-detr/CFMNet.yaml). Its implementation uses a context-guided backbone, FDPP multi-scale feature processing, MCSF cross-scale fusion, and the wavelet and spectral downsampling module defined in `ultralytics/nn/Addmodules/Down.py`.

## Repository contents

- `ultralytics/cfg/models/rt-detr/CFMNet.yaml`: model architecture.
- `ultralytics/nn/Addmodules/`: model components and other modules in this Ultralytics fork.
- `train.py`, `val.py`, `predict.py`: command-line training, evaluation, and inference entry points.
- `data.yaml`: example six-class dataset configuration. Dataset images and labels are not included.

This project is based on Ultralytics 8.3.59. See [NOTICE.md](NOTICE.md) and [LICENSE](LICENSE) for attribution and license information.

## Requirements and installation

Use Python 3.10 or 3.11 and install a PyTorch build that matches your CUDA version. From the repository root:

```bash
python -m venv .venv
# Activate the environment, then:
python -m pip install --upgrade pip
python -m pip install -e .
```

## Prepare a dataset

Use the Ultralytics detection format, with one label text file per image. Update `data.yaml` with your dataset root, class count, and class names. The included example expects:

```text
dataset/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── labels/
    ├── train/
    ├── val/
    └── test/
```

The dataset itself is not included in this repository.

## Train

```bash
python train.py --data path/to/data.yaml --epochs 300 --imgsz 640 --batch 8 --device 0
```

Training outputs are written under `runs/detect/CFMNet/`; the best checkpoint is normally saved to `runs/detect/CFMNet/weights/best.pt`.

## Evaluate

```bash
python val.py --model runs/detect/CFMNet/weights/best.pt --data path/to/data.yaml --split test --imgsz 640 --device 0
```

## Predict

```bash
python predict.py --model runs/detect/CFMNet/weights/best.pt --source path/to/image-or-video --conf 0.5
```

## License

This repository includes and modifies Ultralytics source code. It is distributed under the GNU Affero General Public License v3.0 (AGPL-3.0); see [LICENSE](LICENSE). Review the license requirements before redistributing modified versions or offering the software as a network service.

When using CFMNet in research, please cite the associated paper and the upstream Ultralytics work.

