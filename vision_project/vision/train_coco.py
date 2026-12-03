"""Train a compact image-level multilabel baseline on COCO-format data."""

import argparse
import json
from pathlib import Path

from .coco_data import micro_f1, read_split


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("results/run"))
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--limit", type=int, help="Debug only: cap images per split")
    parser.add_argument("--validate-only", action="store_true", help="Check data layout without PyTorch")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1 or args.image_size < 8 or args.workers < 0 or (
        args.limit is not None and args.limit < 1
    ):
        parser.error("epochs and batch size must be positive; image size must be >= 8; workers cannot be negative; limit must be positive")
    return args


def read_data(data_dir, limit):
    splits = []
    expected_categories = None
    for split in ("train2017", "val2017"):
        categories, rows = read_split(data_dir / "annotations" / f"instances_{split}.json")
        if expected_categories is None:
            expected_categories = categories
        elif categories != expected_categories:
            raise ValueError("Training and validation categories do not match")
        rows = rows[:limit]
        folder = data_dir / split
        if not folder.is_dir():
            raise FileNotFoundError(folder)
        missing = next((folder / name for name, _ in rows if not (folder / name).is_file()), None)
        if missing is not None:
            raise FileNotFoundError(missing)
        splits.append((folder, rows))
    return expected_categories, splits


def train(args, categories, splits):
    import torch
    from torch import nn
    from torch.utils.data import DataLoader
    from .torch_data import CocoImageDataset

    torch.manual_seed(args.seed)
    category_ids = sorted(categories)
    class_index = {category_id: index for index, category_id in enumerate(category_ids)}
    device_name = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if device_name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; use --device cpu or install a compatible PyTorch build.")
    device = torch.device(device_name)
    loaders = [
        DataLoader(CocoImageDataset(folder, rows, class_index, args.image_size),
                   batch_size=args.batch_size, shuffle=index == 0, num_workers=args.workers)
        for index, (folder, rows) in enumerate(splits)
    ]
    model = nn.Sequential(
        nn.Conv2d(3, 32, 3, stride=2, padding=1), nn.ReLU(),
        nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
        nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.ReLU(),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(128, len(category_ids)),
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.BCEWithLogitsLoss()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    history = []
    best_f1 = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss = 0.0
        for images, targets in loaders[0]:
            images, targets = images.to(device), targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(images), targets)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * len(images)

        model.eval()
        val_loss = tp = fp = fn = 0
        with torch.inference_mode():
            for images, targets in loaders[1]:
                images, targets = images.to(device), targets.to(device)
                logits = model(images)
                val_loss += loss_fn(logits, targets).item() * len(images)
                predicted, actual = logits >= 0, targets.bool()
                tp += (predicted & actual).sum().item()
                fp += (predicted & ~actual).sum().item()
                fn += (~predicted & actual).sum().item()

        score = micro_f1(tp, fp, fn)
        entry = {
            "epoch": epoch,
            "train_loss": train_loss / len(loaders[0].dataset),
            "val_loss": val_loss / len(loaders[1].dataset),
            "val_micro_f1": score,
        }
        history.append(entry)
        print(json.dumps(entry), flush=True)
        if score > best_f1:
            best_f1 = score
            torch.save({"model_state_dict": model.state_dict(), "category_ids": category_ids,
                        "image_size": args.image_size, "epoch": epoch, "val_micro_f1": score},
                       args.output_dir / "best.pt")

    report = {"config": {**vars(args), "device_used": str(device), "torch_version": str(torch.__version__)},
              "classes": [{"id": key, "name": categories[key]} for key in category_ids],
              "train_images": len(loaders[0].dataset), "val_images": len(loaders[1].dataset),
              "prediction_threshold": 0.5, "epochs": history}
    (args.output_dir / "metrics.json").write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")


def main():
    args = parse_args()
    try:
        categories, splits = read_data(args.data_dir, args.limit)
        print(f"{len(categories)} classes | {len(splits[0][1])} training | {len(splits[1][1])} validation")
        if not args.validate_only:
            train(args, categories, splits)
    except (OSError, ValueError, KeyError, RuntimeError, ImportError) as exc:
        raise SystemExit(f"COCO training: {exc}") from exc


if __name__ == "__main__":
    main()
