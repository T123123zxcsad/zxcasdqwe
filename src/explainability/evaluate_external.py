"""Score existing external source and reconstruction pairs for Figure 23."""
import argparse
from pathlib import Path
import sys

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_explainability_batches import classifier_probabilities, load_model_module


def cap_long_side(image_rgb,max_side=1536):
    h,w=image_rgb.shape[:2];scale=min(1.,float(max_side)/max(h,w))
    if scale>=1:return image_rgb
    return cv2.resize(image_rgb,(max(1,int(round(w*scale))),max(1,int(round(h*scale)))),interpolation=cv2.INTER_AREA)

def score_one(row, mod, hp, model, analyzer, hsce, device, roi_cache, sources):
    source_id=str(row["source_id"]);category=source_id.split("/",1)[0]
    source_path = sources / source_id
    generated_path = Path(row["output_path"])
    original=hp.read_rgb_image(source_path);reconstructed=hp.read_rgb_image(generated_path)
    if reconstructed.shape!=original.shape:
        reconstructed=cv2.resize(reconstructed,(original.shape[1],original.shape[0]),interpolation=cv2.INTER_AREA)
    original=cap_long_side(original);reconstructed=cap_long_side(reconstructed)
    cfg=hp.CONFIG;cfg.original_class_name=category
    if source_id in roi_cache:
        mask,confidence,roi_source=roi_cache[source_id]
        mask=mask.copy()
    else:
        mask,confidence,roi_source=analyzer.get_building_roi(original,reconstructed)
        if str(roi_source).startswith("auto_original"):
            roi_cache[source_id]=(mask.copy(),float(confidence),str(roi_source))
    aligned,_alignment=hp.align_repaired_image(original,reconstructed,cfg,roi_mask=mask)
    if aligned.shape!=original.shape:
        aligned=cv2.resize(aligned,(original.shape[1],original.shape[0]),interpolation=cv2.INTER_AREA)
    if mask.shape!=original.shape[:2]:
        mask=cv2.resize(mask,(original.shape[1],original.shape[0]),interpolation=cv2.INTER_NEAREST)
    if not np.any(mask>0.5):raise RuntimeError("Building ROI is empty.")
    repair_mask=hp.create_repair_mask(original,aligned,mask,cfg.diff_threshold,cfg.morphology_kernel_size,cfg.min_change_area_pixels)
    p_source=classifier_probabilities(original,mask,model,hp,device)
    p_rec=classifier_probabilities(aligned,mask,model,hp,device)
    midpoint=.5*(p_source+p_rec)
    js=.5*np.sum(p_source*np.log((p_source+1e-10)/(midpoint+1e-10)))+.5*np.sum(p_rec*np.log((p_rec+1e-10)/(midpoint+1e-10)))
    C=float(np.clip(1.-max(0.,js)/np.log(2.),0.,1.))
    h=hsce.score(original,aligned,(mask*255).astype(np.uint8))
    x0,y0,x1,y1=mod.bbox_from_mask((mask*255).astype(np.uint8))
    Q=mod.ms_ssim(original[y0:y1,x0:x1],aligned[y0:y1,x0:x1])
    Fv=float(.7*h.hsce+.3*Q)

    original_tensor=analyzer.make_input(original);repaired_tensor=analyzer.make_input(aligned)
    original_feature=analyzer.get_feature_map(original_tensor);repaired_feature=analyzer.get_feature_map(repaired_tensor)
    if original_feature.shape!=repaired_feature.shape:raise RuntimeError("Feature map dimensions differ.")
    _,fh,fw=repaired_feature.shape
    changed_feature=(cv2.resize(repair_mask,(fw,fh),interpolation=cv2.INTER_AREA)>.10)
    building_feature=(cv2.resize(mask,(fw,fh),interpolation=cv2.INTER_AREA)>.50)
    boundary=hp.create_boundary_mask(repair_mask,kernel_size=3)
    boundary_feature=(cv2.resize(boundary,(fw,fh),interpolation=cv2.INTER_AREA)>.10)
    neighborhood_map,neighborhood_valid=analyzer.neighborhood_continuity_map(
        original_feature,repaired_feature,changed_feature.astype(np.float32),
        building_feature.astype(np.float32),boundary_feature.astype(np.float32))
    valid=neighborhood_valid>.5
    boundary_score=float(neighborhood_map[valid].mean()) if np.any(valid) else float("nan")
    ring_kernel=np.ones((3,3),dtype=np.uint8)
    building_u8=building_feature.astype(np.uint8)
    ring=(cv2.dilate(building_u8,ring_kernel,iterations=1)-building_u8).astype(bool)
    preservation=analyzer.cosine_similarity_map(original_feature,repaired_feature)
    environment_score=float(preservation[ring].mean()) if np.any(ring) else float("nan")
    # Match the established independent-evaluation script's priority: environment, then boundary, then zero.
    N=environment_score if np.isfinite(environment_score) else boundary_score
    if not np.isfinite(N):N=0.
    S=mod.heritage_score(C,Fv,float(N))
    return {
      "image_id":source_id.rsplit("/",1)[0]+"_"+Path(source_id).stem+"_"+str(row["prompt_type"])+"_d"+f"{float(row['denoise']):.2f}",
      "source_id":source_id,"category":category,
      "prompt_type":str(row["prompt_type"]),"denoise":float(row["denoise"]),
      "C_class":C,"F_feature":Fv,"N_neighborhood":float(N),"S_score":float(S),
      "hsce":float(h.hsce),"regional_ms_ssim":float(Q),"material":float(h.material),
      "roi_source":str(roi_source),"roi_confidence":float(confidence),
      "classifier_source_top1":hp.CONFIG.class_names[int(np.argmax(p_source))],
      "classifier_reconstruction_top1":hp.CONFIG.class_names[int(np.argmax(p_rec))],"error":""
    }

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, required=True, help="External source photographs, by category")
    parser.add_argument("--reconstructions", type=Path, required=True, help="Existing reconstructions, by category")
    parser.add_argument("--out", type=Path, required=True, help="Path for the rescored CSV")
    parser.add_argument("--limit", type=int, choices=range(1, 721), metavar="1–720")
    args = parser.parse_args()
    sources = sorted(path for path in args.sources.glob("*/*")
                     if path.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if len(sources) != 120:
        parser.error(f"Expected 120 source photographs, found {len(sources)}.")
    rows = []
    for path in sources:
        source_id = path.relative_to(args.sources).as_posix()
        for prompt in ["baseline", "optimized"]:
            for denoise in [.50, .65, .75]:
                reconstructed = args.reconstructions / path.parent.name / (
                    f"{path.stem}_{prompt}_d{round(denoise*100):03d}.png")
                rows.append(dict(source_id=source_id, prompt_type=prompt, denoise=denoise,
                                 output_path=reconstructed))
    rows = rows[:args.limit]
    missing = [str(row["output_path"]) for row in rows if not row["output_path"].is_file()]
    if missing:
        parser.error(f"Missing {len(missing)} reconstruction inputs; first missing file: {missing[0]}")

    mod = load_model_module()
    hp = mod.load_hp()
    cfg = hp.CONFIG
    cfg.building_roi_mode = "auto_then_manual"
    cfg.roi_backend = "sam"
    cfg.classifier_tta = True
    cfg.building_seg_tta = True
    cfg.save_cam_overlay = False
    device = hp.choose_device(cfg.device_mode)
    model = hp.load_classification_model(cfg, device)
    layer = hp.find_target_layer(model, cfg)
    hsce = mod.HSCE(device=device)
    analyzer = hp.ReliabilityAnalyzer(model, device, layer, cfg)
    cache, scores = {}, []
    try:
        for row in rows:
            scores.append(score_one(row, mod, hp, model, analyzer, hsce, device, cache, args.sources))
    finally:
        analyzer.close()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(scores).to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
