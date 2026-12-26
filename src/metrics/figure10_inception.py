"""Compute the ImageNet Inception-V3 metrics reported in Figure 10."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import linalg


def load_extractor():
    import torch
    from PIL import Image
    from torchvision.models import Inception_V3_Weights, inception_v3

    model = inception_v3(weights=Inception_V3_Weights.DEFAULT).eval()
    model.AuxLogits = None
    features = {}

    def capture(_, __, output):
        features["pool"] = torch.flatten(output, 1)

    model.avgpool.register_forward_hook(capture)
    mean = torch.tensor([.485, .456, .406]).view(3, 1, 1)
    std = torch.tensor([.229, .224, .225]).view(3, 1, 1)

    @torch.no_grad()
    def extract(paths):
        batches = []
        for start in range(0, len(paths), 10):
            images = []
            for path in paths[start:start+10]:
                with Image.open(path) as image:
                    rgb = image.convert("RGB").resize((299, 299), Image.Resampling.BICUBIC)
                pixels = torch.from_numpy(np.array(rgb, dtype=np.float32)).permute(2, 0, 1) / 255
                images.append((pixels - mean) / std)
            model(torch.stack(images))
            batches.append(features["pool"].numpy())
        return np.concatenate(batches)

    return extract


def frechet(f1, f2):
    mu1, mu2 = f1.mean(0), f2.mean(0)
    s1, s2 = np.cov(f1, rowvar=False), np.cov(f2, rowvar=False)
    diff = mu1 - mu2
    covmean = linalg.sqrtm(s1 @ s2)
    if np.iscomplexobj(covmean):
        covmean = covmean.real
    return float(diff @ diff + np.trace(s1 + s2 - 2 * covmean))



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True, help="Category folders of numbered source images")
    parser.add_argument("--reconstructed", type=Path, required=True, help="Flat directory of <image_id>.png files")
    parser.add_argument("--manifest", type=Path, default=Path(__file__).resolve().parents[2] /
                        "data/explainability/full2160/data/all_2160.csv")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    groups = defaultdict(list)
    with args.manifest.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            version = "per-image" if row["version"] == "baseline" else row["version"]
            groups[row["category"], float(row["denoise"]), version].append(
                (int(row["index"]), args.reconstructed / (row["image_id"] + ".png")))
    if len(groups) != 72 or any(len(group) != 30 for group in groups.values()):
        parser.error("Expected 72 groups of 30 reconstructions from the paper manifest.")

    extract = load_extractor()
    references = {}
    scores, distances = [], []
    for (category, denoise, version), group in sorted(groups.items()):
        if category not in references:
            paths = sorted(p for p in (args.reference/category).iterdir()
                           if p.stem.isdigit() and p.suffix.lower() in {".jpg", ".png", ".jpeg"})
            if len(paths) != 30:
                parser.error(f"Expected 30 source images for {category}.")
            references[category] = extract(paths)
        source = references[category]
        indexes, paths = zip(*sorted(group))
        generated = extract(paths)
        fields = dict(category=category, denoise=denoise, version=version)
        scores.append(dict(**fields, fid=round(frechet(source, generated), 4), n=len(paths)))
        values = ((generated - source.mean(0)) ** 2).mean(1)
        distances.extend(dict(**fields, index=index, value=round(float(value), 6))
                         for index, value in zip(indexes, values))
    args.out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(scores).to_csv(args.out / "fid_true.csv", index=False)
    pd.DataFrame(distances).to_csv(args.out / "fid_proxy.csv", index=False)


if __name__ == "__main__":
    main()
