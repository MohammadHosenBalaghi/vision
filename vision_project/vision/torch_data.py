"""PyTorch image dataset for the portfolio baseline."""

import torch
from PIL import Image
from torch.utils.data import Dataset

from .coco_data import encode_labels


class CocoImageDataset(Dataset):
    def __init__(self, directory, rows, class_index, image_size):
        self.directory = directory
        self.rows = rows
        self.class_index = class_index
        self.image_size = image_size

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        filename, labels = self.rows[index]
        size = self.image_size
        with Image.open(self.directory / filename) as source:
            image = source.convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
            pixels = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
        image_tensor = pixels.reshape(size, size, 3).permute(2, 0, 1).float().div_(255)
        target = torch.tensor(encode_labels(labels, self.class_index), dtype=torch.float32)
        return image_tensor, target
