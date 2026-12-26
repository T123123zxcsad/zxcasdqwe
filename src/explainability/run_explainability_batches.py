# -*- coding: utf-8 -*-
"""Re-run the three paper evaluation sets with the latest classifier."""
from __future__ import annotations

import argparse
import importlib.util
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA = PROJECT_ROOT / "data" / "explainability"
FULL = DATA / "full2160"
Q360 = DATA / "quality_360"
E100 = DATA / "diagnostic_100"
MODEL = Path(__file__).resolve().parent / "heritage_evaluator.py"
OUT = PROJECT_ROOT / "results" / "latest_explainability"
OUT.mkdir(parents=True, exist_ok=True)
PAPER_CASE_IDS = {"E100_011", "E100_022", "E100_036", "E100_027", "E100_018", "E100_019"}


def load_model_module():
    spec = importlib.util.spec_from_file_location("hbest", str(MODEL))
    mod = importlib.util.module_from_spec(spec)
    import sys
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def source_path(cat: str, idx: int) -> Path:
    root = DATA / "source_images"
    p = root / cat / f"{int(idx):02d}.jpg"
    if p.exists():
        return p
    for ext in (".jpeg", ".png", ".jfif"):
        q = p.with_suffix(ext)
        if q.exists():
            return q
    raise FileNotFoundError(p)


def classifier_probabilities(image_rgb, mask, model, hp, device):
    ys, xs = np.where(mask > 0.5)
    if len(xs) < 10:
        x0, y0, x1, y1 = 0, 0, image_rgb.shape[1], image_rgb.shape[0]
    else:
        dx = int((int(xs.max()) - int(xs.min()) + 1) * 0.06)
        dy = int((int(ys.max()) - int(ys.min()) + 1) * 0.06)
        x0 = max(0, int(xs.min()) - dx)
        y0 = max(0, int(ys.min()) - dy)
        x1 = min(image_rgb.shape[1], int(xs.max()) + dx + 1)
        y1 = min(image_rgb.shape[0], int(ys.max()) + dy + 1)
    crop = Image.fromarray(image_rgb[y0:y1, x0:x1])
    tensor = hp.PREPROCESS(crop).unsqueeze(0).to(device)
    with torch.no_grad():
        return F.softmax(model(tensor), dim=1)[0].cpu().numpy()


def save_paper_case_visuals(case_out, result, hp):
    case_out.mkdir(parents=True, exist_ok=True)
    image = result["repaired_aligned_rgb"].astype(np.uint8)
    mask = np.asarray(result["building_roi"], dtype=np.float32)
    if mask.shape != image.shape[:2]:
        mask = cv2.resize(mask, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST)
    roi_overlay = image.astype(np.float32)
    red = np.zeros_like(roi_overlay)
    red[:, :, 0] = 255
    alpha = np.clip(mask, 0, 1)[:, :, None] * 0.38
    roi_overlay = (roi_overlay * (1 - alpha) + red * alpha).clip(0, 255).astype(np.uint8)
    hp.save_rgb_image(case_out / "building_roi_overlay.png", roi_overlay)

    cam = np.asarray(result.get("cam"), dtype=np.float32)
    if cam.ndim == 3:
        cam = np.squeeze(cam)
    if cam.ndim == 2:
        if cam.shape != image.shape[:2]:
            cam = cv2.resize(cam, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LINEAR)
        cam = np.nan_to_num(cam, nan=0.0, posinf=0.0, neginf=0.0)
        if float(cam.max() - cam.min()) > 1e-8:
            cam = (cam - cam.min()) / (cam.max() - cam.min())
        color = cv2.applyColorMap((np.clip(cam, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_JET)
        color = cv2.cvtColor(color, cv2.COLOR_BGR2RGB)
        overlay = (0.55 * image + 0.45 * color).clip(0, 255).astype(np.uint8)
        hp.save_rgb_image(case_out / "gradcam_overlay.png", overlay)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", choices=["360", "100", "2160"], required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--ids", nargs="+", help="Evaluate only these image or case IDs.")
    ap.add_argument("--output-csv", type=Path, help="Write results to this CSV path.")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    mod = load_model_module()
    hp = mod.load_hp()
    cfg = hp.CONFIG
    cfg.building_roi_mode = "auto_then_manual"
    cfg.roi_backend = "sam"
    cfg.classifier_tta = True
    cfg.building_seg_tta = True
    cfg.save_cam_overlay = True
    device = hp.choose_device(cfg.device_mode)
    model = hp.load_classification_model(cfg, device)
    layer = hp.find_target_layer(model, cfg)
    analyzer = hp.ReliabilityAnalyzer(model, device, layer, cfg)
    hsce = mod.HSCE(device=device)
    print("Device:", device, flush=True)

    if args.set == "360":
        df = pd.read_csv(Q360 / "data" / "selected_360_quality.csv", encoding="utf-8-sig")
        rows = []
        for _, r in df.iterrows():
            cid = r["image_id"]
            src = Q360 / "cases" / cid / "source.jpg"
            rec = Q360 / "cases" / cid / "reconstructed.png"
            rows.append((cid, r["category"], src, rec, r.get("tier", ""), r.get("expert_composite", np.nan)))
    elif args.set == "100":
        df = pd.read_csv(E100 / "data" / "selected_100.csv", encoding="utf-8-sig")
        rows = []
        for _, r in df.iterrows():
            cid = r["case_no"]
            case_root = E100 / "cases" / str(cid)
            src = case_root / "source.jpg"
            rec = case_root / "reconstructed.png"
            bundled_case = OUT / "diagnostic_cases" / str(cid)
            if not src.is_file() or not rec.is_file():
                bundled_source = bundled_case / "source.jpg"
                bundled_reconstruction = bundled_case / "reconstructed.png"
                if bundled_source.is_file() and bundled_reconstruction.is_file():
                    src, rec = bundled_source, bundled_reconstruction
            rows.append((cid, r["category"], src, rec, "", r.get("expert_composite", np.nan)))
    else:
        df = pd.read_csv(FULL / "data" / "all_2160.csv", encoding="utf-8-sig")
        rows = []
        for _, r in df.iterrows():
            cid = r["image_id"]
            src = source_path(r["category"], int(r["index"]))
            rec = FULL / "aligned" / f"{cid}.jpg"
            rows.append((cid, r["category"], src, rec, f"{r['denoise']}-{r['version']}", r.get("expert_composite", np.nan)))

    if args.ids:
        requested = set(args.ids)
        rows = [row for row in rows if str(row[0]) in requested]
        found = {str(row[0]) for row in rows}
        missing = sorted(requested - found)
        if missing:
            raise ValueError(f"Requested IDs were not found in the selected set: {missing}")
    if args.limit:
        rows = rows[:args.limit]
    if not rows:
        raise ValueError("No evaluation rows were selected.")
    output_csv = args.output_csv or (OUT / f"best_{args.set}.csv")
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    out_rows = []
    completed = set()
    if args.resume and output_csv.exists():
        previous = pd.read_csv(output_csv, encoding="utf-8-sig")
        if "error" in previous:
            previous = previous[previous["error"].isna() | (previous["error"].astype(str).str.len() == 0)]
        out_rows = previous.to_dict("records")
        completed = set(previous["image_id"].astype(str))
        print(f"Resuming {len(completed)} completed rows from {output_csv}", flush=True)
    t0 = time.time()
    for i, (cid, cat, src, rec, meta, expert) in enumerate(rows, 1):
        if str(cid) in completed:
            continue
        try:
            if not src.is_file() or not rec.is_file():
                raise FileNotFoundError(f"source/reconstruction missing: {src} | {rec}")
            orig = hp.read_rgb_image(src)
            recomp = hp.read_rgb_image(rec)
            if recomp.shape != orig.shape:
                recomp = cv2.resize(recomp, (orig.shape[1], orig.shape[0]), interpolation=cv2.INTER_AREA)
            cfg.original_class_name = cat
            res = analyzer.generate(orig, recomp)
            aligned = res["repaired_rgb"]
            if aligned.shape != orig.shape:
                aligned = cv2.resize(aligned, (orig.shape[1], orig.shape[0]), interpolation=cv2.INTER_AREA)
            mask = res["building_roi"]
            if mask.shape != orig.shape[:2]:
                mask = cv2.resize(mask, (orig.shape[1], orig.shape[0]), interpolation=cv2.INTER_NEAREST)
            p_source = classifier_probabilities(orig, mask, model, hp, device)
            p_reconstructed = classifier_probabilities(aligned, mask, model, hp, device)
            midpoint = 0.5 * (p_source + p_reconstructed)
            js = 0.5 * np.sum(p_source * np.log((p_source + 1e-10) / (midpoint + 1e-10)))
            js += 0.5 * np.sum(p_reconstructed * np.log((p_reconstructed + 1e-10) / (midpoint + 1e-10)))
            C = float(np.clip(1.0 - max(0.0, js) / np.log(2.0), 0.0, 1.0))
            h = hsce.score(orig, aligned, (mask * 255).astype(np.uint8))
            x0, y0, x1, y1 = mod.bbox_from_mask((mask * 255).astype(np.uint8))
            Q = mod.ms_ssim(orig[y0:y1, x0:x1], aligned[y0:y1, x0:x1])
            Fv = 0.7 * h.hsce + 0.3 * Q
            N = res.get("neighborhood_environment_score", np.nan)
            if not np.isfinite(N):
                N = res.get("neighborhood_boundary_score", np.nan)
            if not np.isfinite(N):
                N = 0.0
            S = mod.heritage_score(C, Fv, N)
            out_rows.append({
                "image_id": cid, "category": cat, "meta": meta, "expert_composite": expert,
                "C_class": C, "F_feature": Fv, "N_neighborhood": float(N), "S_score": S,
                "hsce": h.hsce, "region_ms_ssim": Q, "material": h.material,
                "roi_source": res.get("roi_source", ""), "roi_confidence": res.get("roi_confidence", np.nan),
                "classifier_confidence": float(np.max(p_source)),
                "classifier_source_top1": hp.CONFIG.class_names[int(np.argmax(p_source))],
                "classifier_reconstruction_top1": hp.CONFIG.class_names[int(np.argmax(p_reconstructed))],
                "error": "",
            })
            if args.set == "100" and str(cid) in PAPER_CASE_IDS:
                case_out = OUT / "diagnostic_cases" / str(cid)
                saved_config_dir = cfg.output_dir
                cfg.output_dir = case_out
                hp.save_result(res, cfg)
                save_paper_case_visuals(case_out, res, hp)
                cfg.output_dir = saved_config_dir
        except Exception as error:
            print(f"ERROR {cid}: {type(error).__name__}: {error}", flush=True)
            out_rows.append({
                "image_id": cid, "category": cat, "meta": meta, "expert_composite": expert,
                "error": f"{type(error).__name__}: {error}",
            })
        if i % 10 == 0 or i == 1:
            print(f"{i}/{len(rows)} {cid} {time.time()-t0:.0f}s", flush=True)
        if i % 50 == 0:
            pd.DataFrame(out_rows).to_csv(output_csv, index=False, encoding="utf-8-sig")
    out = pd.DataFrame(out_rows)
    out.to_csv(output_csv, index=False, encoding="utf-8-sig")
    print("Wrote", output_csv, out.shape)
    analyzer.close()


if __name__ == "__main__":
    main()
