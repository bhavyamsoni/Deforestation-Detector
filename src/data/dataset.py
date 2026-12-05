"""PyTorch Dataset for slicing Sentinel-2 AOI rasters into training patches."""

from typing import List, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


def extract_patches(
    features: np.ndarray,
    mask: np.ndarray,
    valid_mask: np.ndarray,
    patch_size: int = 256,
    stride: int = 192,
    min_valid_fraction: float = 0.80,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    """Slice full-AOI arrays into overlapping (features, mask) training patches.

    Patches with fewer than `min_valid_fraction` cloud-free pixels are skipped
    so the U-Net only learns from clean, unoccluded observations.
    """
    _, h, w = features.shape
    patches: List[Tuple[np.ndarray, np.ndarray]] = []

    y_starts = list(range(0, max(1, h - patch_size + 1), stride))
    if y_starts[-1] + patch_size < h and h >= patch_size:
        y_starts.append(h - patch_size)

    x_starts = list(range(0, max(1, w - patch_size + 1), stride))
    if x_starts[-1] + patch_size < w and w >= patch_size:
        x_starts.append(w - patch_size)

    for y in y_starts:
        for x in x_starts:
            val_patch = valid_mask[y : y + patch_size, x : x + patch_size]
            if val_patch.shape != (patch_size, patch_size):
                continue
            if float(val_patch.mean()) < min_valid_fraction:
                continue

            feat_patch = features[:, y : y + patch_size, x : x + patch_size]
            mask_patch = mask[y : y + patch_size, x : x + patch_size]
            patches.append((feat_patch, mask_patch))

    return patches


class ForestPatchDataset(Dataset):
    """In-memory PyTorch Dataset of (C, H, W) Sentinel-2 patches and binary tree masks."""

    def __init__(
        self,
        patches: List[Tuple[np.ndarray, np.ndarray]],
        augment: bool = False,
    ) -> None:
        self.patches = patches
        self.augment = augment

    def __len__(self) -> int:
        return len(self.patches)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        feat, mask = self.patches[idx]
        feat = feat.copy()
        mask = mask.copy()

        if self.augment:
            # Random 90-degree rotations and flips preserve spectral values
            k = np.random.randint(0, 4)
            if k > 0:
                feat = np.rot90(feat, k, axes=(1, 2)).copy()
                mask = np.rot90(mask, k, axes=(0, 1)).copy()
            if np.random.rand() > 0.5:
                feat = np.flip(feat, axis=2).copy()
                mask = np.flip(mask, axis=1).copy()

        x_tensor = torch.from_numpy(feat).float()
        y_tensor = torch.from_numpy(mask).unsqueeze(0).float()
        return x_tensor, y_tensor
