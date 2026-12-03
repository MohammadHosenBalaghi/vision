# COCO Image Classification with PyTorch

This repository contains COCO 2017 image-classification experiments. It includes a PyTorch multilabel training script and a separate workflow for preparing class-specific image folders. This is an experimental project, not a validated benchmark.

## Repository map

| Path | Purpose |
| --- | --- |
| [`scripts/train_coco.py`](scripts/train_coco.py) | Multilabel COCO dataset and training entry point |
| [`notebooks/`](notebooks/) | Colab setup and historical experiment notebooks |
| [`results/`](results/) | Guide to local metrics, plots and checkpoints |
| [`vision_project/vision/`](vision_project/vision/) | Models, data preparation and evaluation utilities |
| [`codes/`](codes/) and [`modeles/`](modeles/) | Older folder-preparation and training scripts, kept at their existing paths |

## Setup and data

1. From the repository root, install the local package with `python -m pip install -e ./vision_project`. Install compatible versions of PyTorch, torchvision, pycocotools, Pillow and torchsummary separately.
2. Obtain COCO 2017 training and validation images and instance annotations from the [COCO dataset site](https://cocodataset.org/#download).
3. The training script reads `train2017/`, `val2017/`, and the two instance annotation files under `annotations/` relative to the working directory. With this layout in place, run `python scripts/train_coco.py` from the repository root. The old `python classefication_coco.py` command still points to the training script.
4. The separate folder-preparation workflow uses the base path in [`Config.py`](vision_project/vision/Config.py). See [`Create_Dataset.py`](vision_project/vision/Create_Dataset.py) and the [older workflow notes](codes/README.md).

## Evaluation notes

Notebooks and scripts cover different classification setups. Verify the label mapping, split and metric for the specific experiment before quoting or comparing scores.
