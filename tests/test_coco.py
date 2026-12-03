import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from vision.coco_data import encode_labels, micro_f1, read_split


ROOT = Path(__file__).resolve().parents[1]


def fixture(root, extension, write_image):
    for split in ("train2017", "val2017"):
        folder = root / split
        folder.mkdir()
        rows = []
        for index in (1, 2):
            filename = f"image{index}.{extension}"
            write_image(folder / filename, index)
            rows.append({"id": index, "file_name": filename})
        annotation = {
            "categories": [{"id": 90, "name": "example"}, {"id": 1, "name": "other"}],
            "images": rows,
            "annotations": [{"image_id": 1, "category_id": 90}, {"image_id": 2, "category_id": 1}],
        }
        target = root / "annotations" / f"instances_{split}.json"
        target.parent.mkdir(exist_ok=True)
        target.write_text(json.dumps(annotation), encoding="utf-8")


class CocoTests(unittest.TestCase):
    def test_sparse_and_duplicate_ids(self):
        self.assertEqual(encode_labels([90, 90, 3], {1: 0, 3: 1, 90: 2}), [0, 1, 1])
        self.assertEqual(encode_labels([], {90: 0}), [0])
        with self.assertRaises(ValueError):
            encode_labels([2], {90: 0})

    def test_micro_f1(self):
        self.assertAlmostEqual(micro_f1(2, 1, 1), 2 / 3)
        self.assertEqual(micro_f1(0, 0, 0), 0)

    def test_annotation_and_cli_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture(root, "txt", lambda path, _: path.touch())
            cat, rows = read_split(root / "annotations/instances_val2017.json")
            self.assertEqual(cat[90], "example")
            self.assertEqual(rows[0], ("image1.txt", {90}))
            for entry in ("scripts/train_coco.py", "classefication_coco.py"):
                result = subprocess.run([sys.executable, str(ROOT / entry),
                                         "--data-dir", str(root), "--validate-only"],
                                        check=True, capture_output=True, text=True)
                self.assertIn("2 classes | 2 training | 2 validation", result.stdout)
            (root / "val2017/image2.txt").unlink()
            result = subprocess.run([sys.executable, str(ROOT / "scripts/train_coco.py"),
                                     "--data-dir", str(root), "--validate-only"],
                                    capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("image2.txt", result.stderr)

    @unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("PIL"),
                         "PyTorch and Pillow required for the training smoke test")
    def test_one_epoch_from_cli(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            fixture(root, "png", lambda path, i: Image.new("RGB", (8, 8), (i * 40, 0, 0)).save(path))
            output = root / "run"
            subprocess.run([sys.executable, str(ROOT / "scripts/train_coco.py"),
                            "--data-dir", str(root), "--output-dir", str(output),
                            "--epochs", "1", "--batch-size", "2", "--image-size", "8", "--device", "cpu"],
                           capture_output=True, text=True, check=True)
            report = json.loads((output / "metrics.json").read_text())
            self.assertEqual([c["id"] for c in report["classes"]], [1, 90])
            self.assertEqual(report["val_images"], 2)
            self.assertTrue(0 <= report["epochs"][0]["val_micro_f1"] <= 1)
            self.assertTrue((output / "best.pt").is_file())
