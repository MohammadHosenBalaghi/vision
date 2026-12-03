"""COCO image-level classification labels; no ML dependencies required."""

import json
from pathlib import Path


def encode_labels(category_ids, category_to_index):
    target = [0] * len(category_to_index)
    for category_id in category_ids:
        if category_id not in category_to_index:
            raise ValueError(f"Unknown category ID: {category_id}")
        target[category_to_index[category_id]] = 1
    return target


def read_split(annotation_path):
    with Path(annotation_path).open(encoding="utf-8") as stream:
        data = json.load(stream)
    categories = {entry["id"]: entry["name"] for entry in data["categories"]}
    if not categories or len(categories) != len(data["categories"]):
        raise ValueError(f"Missing or duplicate categories: {annotation_path}")
    images = {entry["id"]: entry["file_name"] for entry in data["images"]}
    if not images or len(images) != len(data["images"]):
        raise ValueError(f"Missing or duplicate images: {annotation_path}")
    for filename in images.values():
        if Path(filename).is_absolute() or ".." in Path(filename).parts:
            raise ValueError(f"Image path must stay inside the split directory: {filename}")
    labels = {image_id: set() for image_id in images}
    for annotation in data["annotations"]:
        image_id = annotation["image_id"]
        category_id = annotation["category_id"]
        if image_id not in labels or category_id not in categories:
            raise ValueError(f"Annotation references an unknown image or category: {annotation_path}")
        labels[image_id].add(category_id)
    return categories, [(name, labels[image_id]) for image_id, name in images.items()]


def micro_f1(true_positives, false_positives, false_negatives):
    denominator = 2 * true_positives + false_positives + false_negatives
    return 2 * true_positives / denominator if denominator else 0.0
