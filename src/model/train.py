"""Training script for U-Net forest cover segmentation using ESA WorldCover labels."""

import argparse
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.config import load_config
from src.data.dataset import ForestPatchDataset, extract_patches
from src.data.preprocess import fetch_sentinel2_aoi, fetch_worldcover_tree_mask
from src.data.stac_client import search_sentinel2_scenes, search_worldcover
from src.model.unet import build_unet


def dice_loss(logits: torch.Tensor, targets: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Soft Dice loss to directly optimize forest mask overlap (IoU/F1)."""
    probs = torch.sigmoid(logits)
    num = 2.0 * (probs * targets).sum(dim=(2, 3)) + eps
    den = probs.sum(dim=(2, 3)) + targets.sum(dim=(2, 3)) + eps
    return (1.0 - num / den).mean()


def compute_iou(logits: torch.Tensor, targets: torch.Tensor, threshold: float = 0.5) -> float:
    """Compute batch Intersection-over-Union (IoU) for binary forest segmentation."""
    preds = (torch.sigmoid(logits) >= threshold).float()
    intersection = (preds * targets).sum().item()
    union = ((preds + targets) > 0).float().sum().item()
    return intersection / union if union > 0 else 1.0


def train_model(
    cfg: Dict,
    start_date: str = "2021-01-01",
    end_date: str = "2021-04-30",
    max_scenes: int = 2,
) -> Path:
    """Fetch Sentinel-2 + ESA WorldCover data for the configured AOI and train U-Net."""
    aoi_bbox = cfg["aoi"]["bbox"]
    stac_cfg = cfg["stac"]
    prep_cfg = cfg["preprocessing"]
    model_cfg = cfg["model"]
    train_cfg = cfg["training"]

    print(f"Searching Sentinel-2 scenes for {cfg['aoi']['name']} ({start_date} to {end_date})...")
    scenes = search_sentinel2_scenes(
        bbox=aoi_bbox,
        start_date=start_date,
        end_date=end_date,
        max_cloud_cover=stac_cfg["max_cloud_cover"],
        limit=max_scenes,
        stac_url=stac_cfg["url"],
        collection=stac_cfg["collection"],
    )
    if not scenes:
        raise RuntimeError("No cloud-free Sentinel-2 scenes found for training.")

    wc_item = search_worldcover(
        bbox=aoi_bbox,
        year=2021,
        stac_url=stac_cfg["url"],
        collection=stac_cfg["worldcover_collection"],
    )
    if wc_item is None:
        raise RuntimeError("No ESA WorldCover item found for the configured AOI.")

    all_patches = []
    for scene in scenes:
        print(f"Loading scene {scene.scene_id} ({scene.datetime_str[:10]}, cloud={scene.cloud_cover:.1f}%)...")
        s2_aoi = fetch_sentinel2_aoi(
            scene.item,
            bbox=aoi_bbox,
            reflectance_scale=prep_cfg["reflectance_scale"],
            valid_scl_classes=prep_cfg["valid_scl_classes"],
            use_ndvi=prep_cfg["use_ndvi"],
        )
        tree_mask = fetch_worldcover_tree_mask(
            wc_item,
            bbox=aoi_bbox,
            dst_crs=s2_aoi.crs,
            dst_transform=s2_aoi.transform,
            dst_shape=s2_aoi.valid_mask.shape,
        )
        patches = extract_patches(
            s2_aoi.features,
            tree_mask,
            s2_aoi.valid_mask,
            patch_size=prep_cfg["patch_size"],
            stride=prep_cfg["patch_stride"],
        )
        print(f"  Extracted {len(patches)} clean {prep_cfg['patch_size']}x{prep_cfg['patch_size']} patches.")
        all_patches.extend(patches)

    if len(all_patches) < 2:
        raise RuntimeError(f"Not enough clean training patches ({len(all_patches)}).")

    rng = np.random.default_rng(42)
    indices = rng.permutation(len(all_patches))
    val_count = max(1, int(len(all_patches) * train_cfg["val_split"]))
    val_idx = set(indices[:val_count].tolist())
    train_patches = [all_patches[i] for i in range(len(all_patches)) if i not in val_idx]
    val_patches = [all_patches[i] for i in range(len(all_patches)) if i in val_idx]

    train_loader = DataLoader(
        ForestPatchDataset(train_patches, augment=True),
        batch_size=train_cfg["batch_size"],
        shuffle=True,
        num_workers=train_cfg["num_workers"],
    )
    val_loader = DataLoader(
        ForestPatchDataset(val_patches, augment=False),
        batch_size=train_cfg["batch_size"],
        shuffle=False,
        num_workers=train_cfg["num_workers"],
    )

    device = torch.device("cpu")
    model = build_unet(
        encoder_name=model_cfg["encoder_name"],
        encoder_weights=model_cfg["encoder_weights"],
        in_channels=model_cfg["in_channels"],
        classes=model_cfg["classes"],
    ).to(device)

    bce = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=train_cfg["learning_rate"])

    ckpt_path = Path(model_cfg["checkpoint_path"])
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    best_iou = -1.0

    for epoch in range(1, train_cfg["epochs"] + 1):
        model.train()
        train_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = 0.5 * bce(logits, y) + 0.5 * dice_loss(logits, y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * x.size(0)
        train_loss /= len(train_patches)

        model.eval()
        val_loss = 0.0
        val_iou = 0.0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                logits = model(x)
                loss = 0.5 * bce(logits, y) + 0.5 * dice_loss(logits, y)
                val_loss += loss.item() * x.size(0)
                val_iou += compute_iou(logits, y) * x.size(0)
        val_loss /= len(val_patches)
        val_iou /= len(val_patches)

        print(
            f"Epoch {epoch:02d}/{train_cfg['epochs']} | "
            f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | Val IoU: {val_iou:.4f}"
        )

        if val_iou > best_iou:
            best_iou = val_iou
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "encoder_name": model_cfg["encoder_name"],
                    "in_channels": model_cfg["in_channels"],
                    "val_iou": best_iou,
                },
                ckpt_path,
            )

    print(f"Saved best model (Val IoU={best_iou:.4f}) to {ckpt_path}")
    return ckpt_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train U-Net forest segmentation model.")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config.")
    parser.add_argument("--start-date", type=str, default="2021-01-01")
    parser.add_argument("--end-date", type=str, default="2021-04-30")
    parser.add_argument("--max-scenes", type=int, default=2)
    args = parser.parse_args()

    config = load_config(args.config)
    train_model(
        config,
        start_date=args.start_date,
        end_date=args.end_date,
        max_scenes=args.max_scenes,
    )
