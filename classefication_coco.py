"""Compatibility entry point for the legacy COCO training command."""

from pathlib import Path
from runpy import run_path


if __name__ == "__main__":
    script = Path(__file__).resolve().parent / "scripts" / "train_coco.py"
    run_path(str(script), run_name="__main__")
