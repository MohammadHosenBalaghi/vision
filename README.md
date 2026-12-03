# COCO Image Classification with PyTorch

An image-level multilabel classification project on COCO 2017. The main workflow converts sparse COCO category IDs into consistent model targets, trains a compact CNN, and evaluates it on the official validation split using micro-F1. The original notebooks and model experiments remain available for comparison.

**Task:** predict which object categories are present in an image. This project does not predict bounding boxes or instance masks.

[View my selected AI projects](PORTFOLIO.md)

## Quick start

Use Python 3.10 or newer. For GPU use, install a PyTorch build compatible with your device.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e ./vision_project
python scripts/train_coco.py --help
python -m unittest discover -s tests -v
```

Download the [COCO 2017 train and validation images and instance annotations](https://cocodataset.org/#download) separately and arrange them as follows:

```text
coco/
├── train2017/
├── val2017/
└── annotations/
    ├── instances_train2017.json
    └── instances_val2017.json
```

```bash
# Verify the expected paths and annotation schema.
python scripts/train_coco.py --data-dir /path/to/coco --validate-only

# Small end-to-end debugging run; not a benchmark.
python scripts/train_coco.py --data-dir /path/to/coco \
  --output-dir results/debug --epochs 1 --limit 32 --device cpu

# Train and evaluate on the full local train/validation splits.
python scripts/train_coco.py --data-dir /path/to/coco \
  --output-dir results/coco-baseline --epochs 5
```

Choose a new output directory for each run. Each completed run writes validation metrics and configuration to `metrics.json` and the best validation micro-F1 checkpoint to `best.pt`.

## Repository map

| Path | Purpose |
| --- | --- |
| [`scripts/train_coco.py`](scripts/train_coco.py) | CLI entry point |
| [`vision_project/vision/`](vision_project/vision/) | Dataset, model training, and historical model utilities |
| [`tests/`](tests/) | Annotation, CLI, metrics and synthetic training checks |
| [`notebooks/`](notebooks/) | Historical experiment records |
| [`results/`](results/) | Evaluation and reporting guide |
| [`scripts/legacy_train_coco.py`](scripts/legacy_train_coco.py), [`codes/`](codes/), [`modeles/`](modeles/) | Original experiments, separate from the current baseline |

## Evaluation and status

Validation micro-F1 aggregates true positives, false positives and false negatives across all image/category pairs, using a sigmoid threshold of 0.5. It does not count true negatives or measure object detection. There is no separately reported held-out test score. Historical accuracy numbers from other experiments are not directly comparable; this README does not claim a full-COCO benchmark result.
