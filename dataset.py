"""
IMSFD (Indonesian Muslim Student Face Dataset) loader.

Dataset structure:
    IMSFD/
    ├── A1/
    │   ├── training/{identity_id}/tr_{identity_id} (N).{jpg,png}
    │   └── testing/{identity_id}/te_{identity_id} (N).{jpg,png}
    ├── A2/
    │   ├── training/...
    │   └── testing/...
    └── B1/
        ├── training/...
        └── testing/...

Each subset has different identities. Identity IDs are numeric strings like '13020220303'.
"""

import os
from pathlib import Path
from typing import Optional

from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


SUBSETS = ["A1", "A2", "B1"]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


class IMSFDDataset(Dataset):
    """PyTorch Dataset for IMSFD.

    Args:
        root: Path to the IMSFD directory.
        split: 'training' or 'testing'.
        subsets: List of subsets to include (e.g., ['A1', 'A2', 'B1']).
                 If None, uses all subsets.
        transform: Image transforms to apply.
    """

    def __init__(
        self,
        root: str,
        split: str = "testing",
        subsets: Optional[list[str]] = None,
        transform: Optional[transforms.Compose] = None,
    ):
        self.root = Path(root)
        self.split = split
        self.subsets = subsets or SUBSETS
        self.transform = transform

        self.samples = []       # (image_path, label_index)
        self.identity_ids = []  # unique identity strings
        self.identity_to_idx = {}
        self.subset_map = {}    # index -> subset name

        self._load_dataset()

    def _load_dataset(self):
        identity_set = []

        for subset in self.subsets:
            split_dir = self.root / subset / self.split
            if not split_dir.exists():
                print(f"Warning: {split_dir} does not exist, skipping.")
                continue

            for identity_dir in sorted(split_dir.iterdir()):
                if not identity_dir.is_dir():
                    continue
                identity_id = identity_dir.name
                # Create globally unique identity key (subset + id)
                global_id = f"{subset}/{identity_id}"

                if global_id not in self.identity_to_idx:
                    idx = len(self.identity_ids)
                    self.identity_ids.append(global_id)
                    self.identity_to_idx[global_id] = idx
                label = self.identity_to_idx[global_id]

                for img_file in sorted(identity_dir.iterdir()):
                    if img_file.suffix.lower() in IMAGE_EXTENSIONS:
                        sample_idx = len(self.samples)
                        self.samples.append((str(img_file), label))
                        self.subset_map[sample_idx] = subset

        print(
            f"IMSFD [{self.split}]: {len(self.samples)} images, "
            f"{len(self.identity_ids)} identities from subsets {self.subsets}"
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        img = Image.open(img_path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label, idx

    @property
    def num_identities(self):
        return len(self.identity_ids)

    def get_subset(self, idx):
        return self.subset_map[idx]


def get_iresnet_transform(image_size=112):
    """Standard transform for IResNet-based models (ArcFace, AdaFace, etc.).
    Normalize to [-1, 1] range.
    """
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])


def get_facenet_transform(image_size=160):
    """Transform for FaceNet (InceptionResNetV1).
    Expects fixed-point normalized images in [-1, 1].
    """
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])
