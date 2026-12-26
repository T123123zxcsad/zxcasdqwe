# -*- coding: utf-8 -*-
"""Final best heritage evaluation pipeline (360-image bottleneck formula).

Input:
    original image, reconstructed image (any size; reconstructed is aligned by
    the same SAM/SegFormer/ECC pipeline used in the paper)

Output:
    C  building-category preservation (12-class JS similarity)
    F  0.7 * HSCE + 0.3 * regional MS-SSIM
    N  neighborhood continuity / environment-ring fallback
    S  0.8 * min(C,F,N) + 0.2 * (0.2C + 0.5F + 0.3N)

Dependencies:
    vision_pipeline.py, timm, torch, cv2, skimage
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from skimage.metrics import structural_similarity

IDAL = Path(__file__).resolve().parent
HP_PATH = IDAL / "vision_pipeline.py"


def load_hp():
    spec = importlib.util.spec_from_file_location("hp_sam", str(HP_PATH))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ================= HSCE feature (inlined) =================
import timm
from dataclasses import dataclass
from torchvision import transforms

MODELS = {
    "convnextv2": "convnextv2_tiny.fcmae_ft_in22k_in1k",
    "swin": "swin_tiny_patch4_window7_224.ms_in1k",
    "vit": "vit_base_patch16_224.augreg2_in21k_ft_in1k",
}


def _bbox(mask: np.ndarray, pad: float = 0.06):
    ys, xs = np.where(mask > 127)
    if len(xs) < 10:
        return None
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    dx = int((x1 - x0 + 1) * pad); dy = int((y1 - y0 + 1) * pad)
    return (max(0, x0 - dx), max(0, y0 - dy),
            min(mask.shape[1], x1 + dx + 1), min(mask.shape[0], y1 + dy + 1))


def _lab_hist(img: np.ndarray):
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    h = [cv2.calcHist([lab], [i], None, [32], [0, 256]) for i in range(3)]
    h = np.concatenate(h).astype(np.float32)
    return h / max(h.sum(), 1e-8)


def _material_sim(a: np.ndarray, b: np.ndarray) -> float:
    ha, hb = _lab_hist(a), _lab_hist(b)
    d = cv2.compareHist(ha, hb, cv2.HISTCMP_BHATTACHARYYA)
    return float(max(0.0, min(1.0, 1.0 - d)))


@dataclass
class HSCEResult:
    hsce: float
    global_score: float
    worst_part: float
    mean_part: float
    material: float


class HSCE:
    def __init__(self, device: str | None = None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tf = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
        self.models = {}
        for key, name in MODELS.items():
            m = timm.create_model(name, pretrained=True, num_classes=0)
            m.eval().to(self.device)
            self.models[key] = m

    @torch.no_grad()
    def _embed(self, model, imgs):
        t = torch.stack([self.tf(x) for x in imgs]).to(self.device)
        f = model(t)
        if f.ndim > 2:
            f = f.mean(dim=1)
        return F.normalize(f, dim=1)

    def score(self, original_rgb: np.ndarray, repaired_rgb: np.ndarray,
              building_mask: np.ndarray) -> HSCEResult:
        box = _bbox(building_mask)
        if box is None:
            box = (0, 0, original_rgb.shape[1], original_rgb.shape[0])
        src = Image.fromarray(np.clip(original_rgb, 0, 255).astype(np.uint8))
        rec = Image.fromarray(np.clip(repaired_rgb, 0, 255).astype(np.uint8))
        sc, rc = src.crop(box), rec.crop(box)
        x0, y0, x1, y1 = box
        w, h = x1 - x0, y1 - y0
        sp, rp = [], []
        for i in range(3):
            for j in range(3):
                xa, xb = x0 + int(j * w / 3), x0 + int((j + 1) * w / 3)
                ya, yb = y0 + int(i * h / 3), y0 + int((i + 1) * h / 3)
                if xb > xa and yb > ya:
                    sp.append(src.crop((xa, ya, xb, yb)))
                    rp.append(rec.crop((xa, ya, xb, yb)))

        gs, ws, ms = [], [], []
        for m in self.models.values():
            a = self._embed(m, [sc]); b = self._embed(m, [rc])
            gs.append(float((a * b).sum().item()))
            if sp:
                pa = self._embed(m, sp); pb = self._embed(m, rp)
                cos = (pa * pb).sum(dim=1)
                ws.append(float(cos.min().item()))
                ms.append(float(cos.mean().item()))
        global_score = float(np.mean(gs))
        worst_part = float(np.mean(ws)) if ws else float("nan")
        mean_part = float(np.mean(ms)) if ms else float("nan")
        material = _material_sim(
            np.array(sc), np.array(rc)
        )
        # stable blend selected on the 360-image quality-stratified sample
        hsce = 0.5 * (0.4 * global_score + 0.2 * worst_part + 0.4 * mean_part) + 0.5 * material
        return HSCEResult(hsce, global_score, worst_part, mean_part, material)

# ================= end HSCE =================

def load_hsce():
    return HSCE


def bbox_from_mask(mask: np.ndarray, pad: float = 0.06):
    ys, xs = np.where(mask > 127)
    if len(xs) < 10:
        return (0, 0, mask.shape[1], mask.shape[0])
    x0, x1, y0, y1 = int(xs.min()), int(xs.max()), int(ys.min()), int(ys.max())
    dx = int((x1 - x0 + 1) * pad)
    dy = int((y1 - y0 + 1) * pad)
    return (max(0, x0 - dx), max(0, y0 - dy),
            min(mask.shape[1], x1 + dx + 1), min(mask.shape[0], y1 + dy + 1))


def ms_ssim(a: np.ndarray, b: np.ndarray, levels: int = 4) -> float:
    vals = []
    x, y = a.copy(), b.copy()
    for _ in range(levels):
        if min(x.shape[:2]) < 32:
            break
        vals.append(structural_similarity(x, y, data_range=255, channel_axis=2))
        x = cv2.resize(x, (x.shape[1] // 2, x.shape[0] // 2), interpolation=cv2.INTER_AREA)
        y = cv2.resize(y, (y.shape[1] // 2, y.shape[0] // 2), interpolation=cv2.INTER_AREA)
    if not vals:
        return float("nan")
    w = np.array([0.4, 0.3, 0.2, 0.1][:len(vals)])
    w = w / w.sum()
    return float(np.sum(np.array(vals) * w))


def class_js(original: np.ndarray, aligned: np.ndarray, mask: np.ndarray,
             model, hp, device: str) -> float:
    x0, y0, x1, y1 = bbox_from_mask(mask)
    a = Image.fromarray(original[y0:y1, x0:x1])
    b = Image.fromarray(aligned[y0:y1, x0:x1])
    with torch.no_grad():
        pa = F.softmax(model(hp.PREPROCESS(a).unsqueeze(0).to(device)), dim=1)[0].cpu().numpy()
        pb = F.softmax(model(hp.PREPROCESS(b).unsqueeze(0).to(device)), dim=1)[0].cpu().numpy()
    m = 0.5 * (pa + pb)
    js = 0.5 * np.sum(pa * np.log((pa + 1e-10) / (m + 1e-10))) + 0.5 * np.sum(
        pb * np.log((pb + 1e-10) / (m + 1e-10))
    )
    return float(max(0.0, min(1.0, 1.0 - max(0.0, js) / np.log(2.0))))


def heritage_score(C: float, Fv: float, N: float) -> float:
    C = float(np.clip(C, 0, 1))
    Fv = float(np.clip(Fv, 0, 1))
    N = float(np.clip(N, 0, 1))
    return float(0.8 * min(C, Fv, N) + 0.2 * (0.2 * C + 0.5 * Fv + 0.3 * N))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--original", required=True)
    ap.add_argument("--reconstructed", required=True)
    ap.add_argument("--category", required=True, help="one of the 12 class names")
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    hp = load_hp()
    HSCE = load_hsce()
    cfg = hp.CONFIG
    cfg.building_roi_mode = "auto_then_manual"
    cfg.roi_backend = "sam"
    cfg.classifier_tta = True
    cfg.building_seg_tta = True
    device = hp.choose_device(cfg.device_mode)
    model = hp.load_classification_model(cfg, device)
    layer = hp.find_target_layer(model, cfg)
    analyzer = hp.ReliabilityAnalyzer(model, device, layer, cfg)
    hsce = HSCE(device=device)

    orig = hp.read_rgb_image(Path(args.original))
    rec = hp.read_rgb_image(Path(args.reconstructed))
    if rec.shape != orig.shape:
        rec = cv2.resize(rec, (orig.shape[1], orig.shape[0]), interpolation=cv2.INTER_AREA)

    cfg.original_class_name = args.category
    res = analyzer.generate(orig, rec)
    aligned = res["repaired_rgb"]
    if aligned.shape != orig.shape:
        aligned = cv2.resize(aligned, (orig.shape[1], orig.shape[0]), interpolation=cv2.INTER_AREA)
    mask = res["building_roi"]
    if mask.shape != orig.shape[:2]:
        mask = cv2.resize(mask, (orig.shape[1], orig.shape[0]), interpolation=cv2.INTER_NEAREST)

    C = class_js(orig, aligned, mask, model, hp, device)
    h = hsce.score(orig, aligned, (mask * 255).astype(np.uint8))
    x0, y0, x1, y1 = bbox_from_mask((mask * 255).astype(np.uint8))
    Q = ms_ssim(orig[y0:y1, x0:x1], aligned[y0:y1, x0:x1])
    Fv = 0.7 * h.hsce + 0.3 * Q
    N = res.get("neighborhood_environment_score", np.nan)
    if not np.isfinite(N):
        N = res.get("neighborhood_boundary_score", np.nan)
    if not np.isfinite(N):
        N = 0.0
    S = heritage_score(C, Fv, N)

    out = {
        "C_class": round(C, 6),
        "F_feature": round(float(Fv), 6),
        "N_neighborhood": round(float(N), 6),
        "S_score": round(S, 6),
        "hsce": round(float(h.hsce), 6),
        "regional_ms_ssim": round(float(Q), 6),
        "material": round(float(h.material), 6),
        "roi_source": res.get("roi_source", ""),
        "roi_confidence": res.get("roi_confidence", ""),
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    if args.json:
        Path(args.json).write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    analyzer.close()


if __name__ == "__main__":
    main()

