# CFMNet

本仓库包含 CFMNet 目标检测模型，模型以修改后的 Ultralytics RT-DETR 代码实现。

网络结构配置位于 [CFMNet.yaml](ultralytics/cfg/models/rt-detr/CFMNet.yaml)。模型使用上下文引导骨干网络、FDPP 多尺度特征处理、MCSF 跨尺度融合，以及定义在 `ultralytics/nn/Addmodules/Down.py` 中的小波与频谱下采样模块。

## 仓库内容

- `ultralytics/cfg/models/rt-detr/CFMNet.yaml`：模型结构配置。
- `ultralytics/nn/Addmodules/`：模型组件及此 Ultralytics 分支中的其他模块。
- `train.py`、`val.py`、`predict.py`：训练、评估和推理入口脚本。
- `data.yaml`：六类别数据集配置示例。仓库不包含数据集图像和标签。

本项目基于 Ultralytics 8.3.59。上游署名和许可信息见 [NOTICE.md](NOTICE.md) 与 [LICENSE](LICENSE)。

## 环境与安装

建议使用 Python 3.10 或 3.11，并根据 CUDA 版本安装匹配的 PyTorch。进入仓库根目录后运行：

```bash
python -m venv .venv
# 激活虚拟环境后运行：
python -m pip install --upgrade pip
python -m pip install -e .
```

## 准备数据集

数据集使用 Ultralytics 目标检测格式：每张图像对应一个标签文本文件。请按需修改 `data.yaml` 中的数据集根目录、类别数和类别名称。当前示例默认目录结构为：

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

仓库不包含数据集本身。

## 训练

```bash
python train.py --data path/to/data.yaml --epochs 300 --imgsz 640 --batch 8 --device 0
```

训练输出保存在 `runs/detect/CFMNet/` 下；最佳权重通常位于 `runs/detect/CFMNet/weights/best.pt`。

## 评估

```bash
python val.py --model runs/detect/CFMNet/weights/best.pt --data path/to/data.yaml --split test --imgsz 640 --device 0
```

## 推理

```bash
python predict.py --model runs/detect/CFMNet/weights/best.pt --source path/to/image-or-video --conf 0.5
```

## 许可

本仓库包含并修改了 Ultralytics 源代码，按 GNU Affero General Public License v3.0（AGPL-3.0）发布，详见 [LICENSE](LICENSE)。再次分发修改版本或通过网络服务提供软件前，请阅读并遵守该许可要求。

使用 CFMNet 进行研究时，请引用对应论文及上游 Ultralytics 工作。

