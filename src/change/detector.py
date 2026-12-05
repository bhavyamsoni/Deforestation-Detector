"""Multi-date forest change detection with cloud masking and noise filtering."""

from collections import deque
from dataclasses import dataclass
from typing import Dict

import numpy as np


@dataclass
class ChangeResult:
    """Output of comparing two forest probability maps (T1 -> T2)."""

    forest_t1: np.ndarray  # (H, W) bool
    forest_t2: np.ndarray  # (H, W) bool
    cleared_mask: np.ndarray  # (H, W) bool (filtered deforestation)
    joint_valid: np.ndarray  # (H, W) bool (cloud-free on both dates)
    stats: Dict[str, float]


def filter_small_patches(mask: np.ndarray, min_pixels: int = 10) -> np.ndarray:
    """Remove isolated 8-connected components smaller than `min_pixels`."""
    mask_bool = mask.astype(bool)
    if min_pixels <= 1 or not np.any(mask_bool):
        return mask_bool

    h, w = mask_bool.shape
    visited = np.zeros((h, w), dtype=bool)
    kept = np.zeros((h, w), dtype=bool)

    ys, xs = np.nonzero(mask_bool)
    for start_y, start_x in zip(ys.tolist(), xs.tolist()):
        if visited[start_y, start_x]:
            continue
        queue = deque([(start_y, start_x)])
        visited[start_y, start_x] = True
        component = [(start_y, start_x)]

        while queue:
            cy, cx = queue.popleft()
            for dy in (-1, 0, 1):
                ny = cy + dy
                if ny < 0 or ny >= h:
                    continue
                for dx in (-1, 0, 1):
                    if dy == 0 and dx == 0:
                        continue
                    nx = cx + dx
                    if 0 <= nx < w and mask_bool[ny, nx] and not visited[ny, nx]:
                        visited[ny, nx] = True
                        queue.append((ny, nx))
                        component.append((ny, nx))

        if len(component) >= min_pixels:
            for py, px in component:
                kept[py, px] = True

    return kept


def detect_deforestation(
    prob_t1: np.ndarray,
    prob_t2: np.ndarray,
    valid_t1: np.ndarray,
    valid_t2: np.ndarray,
    forest_threshold: float = 0.55,
    non_forest_threshold: float = 0.40,
    min_cleared_pixels: int = 10,
    pixel_area_ha: float = 0.01,
) -> ChangeResult:
    """Compare T1 (baseline) and T2 (later) forest probabilities to flag newly cleared areas.

    Why two thresholds (hysteresis)?
    Requiring T1 >= 0.55 and T2 <= 0.40 avoids false alarms when a pixel hovers
    near 0.50 due to minor lighting or seasonal leaf-moisture differences.
    """
    joint_valid = valid_t1.astype(bool) & valid_t2.astype(bool)
    forest_t1 = joint_valid & (prob_t1 >= forest_threshold)
    forest_t2 = joint_valid & (prob_t2 >= forest_threshold)

    raw_cleared = joint_valid & (prob_t1 >= forest_threshold) & (prob_t2 <= non_forest_threshold)
    cleared_mask = filter_small_patches(raw_cleared, min_pixels=min_cleared_pixels)

    forest_t1_ha = float(forest_t1.sum()) * pixel_area_ha
    forest_t2_ha = float(forest_t2.sum()) * pixel_area_ha
    cleared_ha = float(cleared_mask.sum()) * pixel_area_ha
    loss_pct = (cleared_ha / forest_t1_ha * 100.0) if forest_t1_ha > 0 else 0.0

    stats = {
        "valid_pixels": float(joint_valid.sum()),
        "forest_t1_ha": round(forest_t1_ha, 2),
        "forest_t2_ha": round(forest_t2_ha, 2),
        "cleared_ha": round(cleared_ha, 2),
        "loss_pct": round(loss_pct, 2),
    }

    return ChangeResult(
        forest_t1=forest_t1,
        forest_t2=forest_t2,
        cleared_mask=cleared_mask,
        joint_valid=joint_valid,
        stats=stats,
    )
