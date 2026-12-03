# COCO Image Classification with PyTorch

This repository contains experiments in image classification using COCO 2017. It includes a PyTorch dataset for multilabel classification and a separate workflow for preparing class-specific image folders. The training scripts are experimental rather than a packaged, reproducible benchmark.

## Where to start

| File or folder | Purpose |
| --- | --- |
| [`classefication_coco.py`](classefication_coco.py) | Multilabel dataset loading and training experiment |
| [`vision_project/vision/`](vision_project/vision/) | Model definitions, dataset preparation and evaluation utilities |
| [`codes/README.md`](codes/README.md) | Notes on the experimental scripts and training outputs |
| [`Github_colab_vision.ipynb`](Github_colab_vision.ipynb) | Colab notebook used for experimentation |

## Setup and data

1. Create a Python environment. From the repository root, install the local package with `python -m pip install -e ./vision_project`. The package metadata does not install all dependencies; the main experiment imports PyTorch, torchvision, pycocotools, Pillow and torchsummary.
2. Obtain the COCO 2017 training and validation images and instance annotations from the [COCO dataset site](https://cocodataset.org/#download).
3. Before running an experiment, check the paths in its entry point. The multilabel script uses working-directory-relative paths such as `train2017/` and `annotations/instances_train2017.json`. The separate folder-preparation workflow uses the base path in [`Config.py`](vision_project/vision/Config.py).
4. For class-specific folder preparation, see [`Create_Dataset.py`](vision_project/vision/Create_Dataset.py).

## Evaluation notes

The scripts explore different classification setups. Verify the label mapping, data split, and metric for the specific experiment before quoting or comparing a score.
