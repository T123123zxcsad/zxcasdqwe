# -*- coding: utf-8 -*-
"""SAM-based building ROI refinement for Hotphoto3.

The existing SegFormer ROI is used as a coarse box/mask prompt; SAM refines the
building boundary.  If SAM is unavailable, callers must fall back to SegFormer.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
import torch


def _import_sam():
    from segment_anything import SamPredictor, sam_model_registry
    return SamPredictor, sam_model_registry


class SAMROIRefiner:
    def __init__(self, config, device: torch.device):
        self.config = config
        self.device = device
        self.predictor = None
        self.load_error: Optional[str] = None

        checkpoint = Path(str(getattr(config, "sam_checkpoint", "")))
        if not checkpoint.exists():
            self.load_error = f"SAM checkpoint not found: {checkpoint}"
            return

        try:
            predictor_cls, registry = _import_sam()
            model_type = str(getattr(config, "sam_model_type", "vit_b"))
            sam = registry[model_type](checkpoint=str(checkpoint))
            sam.to(device)
            sam.eval()
            self.predictor = predictor_cls(sam)
        except Exception as error:  # noqa: BLE001
            self.load_error = f"{type(error).__name__}: {error}"

    def _largest_component(self, mask: np.ndarray) -> np.ndarray:
        binary = (mask > 0.5).astype(np.uint8)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            binary, connectivity=8
        )
        if count <= 1:
            return binary.astype(np.float32)
        best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        return (labels == best).astype(np.float32)

    def refine(
        self,
        image_rgb: np.ndarray,
        coarse_roi: np.ndarray,
        coarse_confidence: float,
    ) -> Tuple[np.ndarray, float, bool, str]:
        """Return (mask, score, used_sam, note)."""
        if self.predictor is None:
            return coarse_roi, float(coarse_confidence), False, (
                self.load_error or "SAM not loaded"
            )

        coarse = (coarse_roi > 0.5).astype(np.uint8)
        if int(coarse.sum()) < 20:
            return coarse_roi, float(coarse_confidence), False, "coarse ROI empty"

        ys, xs = np.where(coarse > 0)
        height, width = coarse.shape[:2]
        pad = float(getattr(self.config, "sam_box_expand", 0.08))
        pad_x = int(round((xs.max() - xs.min() + 1) * pad))
        pad_y = int(round((ys.max() - ys.min() + 1) * pad))
        x1 = max(0, int(xs.min()) - pad_x)
        y1 = max(0, int(ys.min()) - pad_y)
        x2 = min(width - 1, int(xs.max()) + pad_x)
        y2 = min(height - 1, int(ys.max()) + pad_y)
        box = np.array([x1, y1, x2, y2], dtype=np.float32)

        try:
            self.predictor.set_image(image_rgb)
            masks, scores, _ = self.predictor.predict(
                box=box,
                multimask_output=True,
            )
        except Exception as error:  # noqa: BLE001
            return coarse_roi, float(coarse_confidence), False, (
                f"SAM predict failed: {error}"
            )

        coarse_f = coarse.astype(np.float32)
        # Do not let SAM expand to the whole scene: refine inside a slightly
        # dilated coarse ROI, then keep the largest connected component.
        margin = max(5, int(round(min(height, width) * 0.02)))
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (margin * 2 + 1, margin * 2 + 1)
        )
        coarse_dilated = cv2.dilate(coarse, kernel, iterations=1)

        best = None
        best_key = -1e9
        for mask, score in zip(masks, scores):
            m = ((mask > 0.5) & (coarse_dilated > 0)).astype(np.float32)
            area_ratio = float(m.mean())
            if not (
                float(getattr(self.config, "sam_min_area_ratio", 0.005))
                <= area_ratio
                <= float(getattr(self.config, "sam_max_area_ratio", 0.95))
            ):
                continue
            inter = float((m * coarse_f).sum())
            union = float(((m > 0.5) | (coarse > 0.5)).sum())
            iou = inter / max(union, 1.0)
            if iou < 0.45:
                continue
            # Prefer overlap with the coarse ROI, then SAM confidence.
            key = iou + 0.10 * float(score) - 0.10 * abs(
                area_ratio - float(coarse.mean())
            )
            if key > best_key:
                best_key = key
                best = (m, float(score), area_ratio, iou)

        if best is None:
            return coarse_roi, float(coarse_confidence), False, "SAM mask rejected"

        mask, score, area_ratio, iou = best
        min_score = float(getattr(self.config, "sam_score_threshold", 0.75))
        if score < min_score:
            return coarse_roi, float(coarse_confidence), False, (
                f"SAM score too low: {score:.3f}"
            )

        mask = self._largest_component(mask)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(
            (mask > 0.5).astype(np.uint8), cv2.MORPH_CLOSE, kernel
        ).astype(np.float32)
        if float(mask.mean()) < float(getattr(self.config, "sam_min_area_ratio", 0.005)):
            return coarse_roi, float(coarse_confidence), False, "SAM mask too small"

        # Do not let SAM over-shrink or over-expand the coarse ROI by more than
        # a fixed relative margin; otherwise keep the SegFormer mask.
        max_rel = float(getattr(self.config, "sam_max_relative_area_change", 0.25))
        coarse_area = float(coarse.mean())
        if abs(float(mask.mean()) - coarse_area) > max_rel * max(coarse_area, 1e-6):
            return coarse_roi, float(coarse_confidence), False, (
                f"SAM area change too large: {coarse_area:.3f}->{float(mask.mean()):.3f}"
            )

        return mask, float(score), True, f"SAM refined, area={area_ratio:.3f}"
