"""Sliding-window U-Net inference over full Sentinel-2 AOI rasters."""

from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn as nn

from src.model.unet import build_unet


def load_trained_model(
    checkpoint_path: str | Path,
    cfg: Dict,
    device: torch.device | None = None,
) -> nn.Module:
    """Load a trained U-Net checkpoint on CPU (or specified device)."""
    if device is None:
        device = torch.device("cpu")

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model_cfg = cfg["model"]
    model = build_unet(
        encoder_name=ckpt.get("encoder_name", model_cfg["encoder_name"]),
        encoder_weights=None,
        in_channels=ckpt.get("in_channels", model_cfg["in_channels"]),
        classes=model_cfg["classes"],
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model


@torch.no_grad()
def predict_forest_probability(
    model: nn.Module,
    features: np.ndarray,
    patch_size: int = 256,
    stride: int = 192,
    device: torch.device | None = None,
) -> np.ndarray:
    """Run overlapping sliding-window inference to produce a seamless forest probability map.

    Args:
        model: Trained U-Net in eval() mode.
        features: Array of shape (C, H, W) float32 in [0, 1].
        patch_size: Tile size expected by the U-Net.
        stride: Step size between tiles (smaller than patch_size = overlap blending).

    Returns:
        2D float32 array of shape (H, W) with forest probabilities in [0, 1].
    """
    if device is None:
        device = torch.device("cpu")

    _, h, w = features.shape
    pad_h = max(0, patch_size - h)
    pad_w = max(0, patch_size - w)
    if pad_h > 0 or pad_w > 0:
        features = np.pad(features, ((0, 0), (0, pad_h), (0, pad_w)), mode="reflect")

    _, hp, wp = features.shape
    prob_sum = np.zeros((hp, wp), dtype=np.float32)
    weight_sum = np.zeros((hp, wp), dtype=np.float32)

    y_starts = list(range(0, hp - patch_size + 1, stride))
    if y_starts[-1] + patch_size < hp:
        y_starts.append(hp - patch_size)

    x_starts = list(range(0, wp - patch_size + 1, stride))
    if x_starts[-1] + patch_size < wp:
        x_starts.append(wp - patch_size)

    for y in y_starts:
        for x in x_starts:
            tile = features[:, y : y + patch_size, x : x + patch_size]
            tensor = torch.from_numpy(tile).unsqueeze(0).float().to(device)
            prob = torch.sigmoid(model(tensor)).squeeze(0).squeeze(0).cpu().numpy()
            prob_sum[y : y + patch_size, x : x + patch_size] += prob
            weight_sum[y : y + patch_size, x : x + patch_size] += 1.0

    prob_map = prob_sum / np.maximum(weight_sum, 1e-6)
    return prob_map[:h, :w]
