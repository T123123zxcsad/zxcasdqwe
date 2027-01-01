"""Export source tables for Figures 8, 10 and 11 without retraining or image access."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
GROUP = ["category", "denoise", "version"]
IMAGE = GROUP + ["index"]
VERSIONS = {"逐图": "baseline", "优化": "optimized", "per-image": "baseline"}
RATINGS = ["expert_type", "expert_struct", "expert_mat", "expert_aes"]


def classifier():
    source = ROOT / "results/classifier_training/Classifier_Rerun_Results_2026-12-14_92.94.json"
    runs = json.loads(source.read_text(encoding="utf-8-sig"))["experiments"]
    rows = []
    for run in runs:
        metrics = run["metrics"]
        row = {"configuration": run["settings"]["experiment_name"]}
        row.update({k: metrics[k] for k in ("accuracy", "macro_f1", "weighted_f1")})
        row.update({"f1_" + c["class_name"]: c["f1"] for c in metrics["per_class"]})
        rows.append(row)
    table = pd.DataFrame(rows)
    if table.shape != (10, 16) or table.configuration.nunique() != 10 or table.isna().any().any():
        raise ValueError("Expected ten configurations, three aggregate measures and 12 class F1 scores.")
    return table


def load(path, keys, expected):
    frame = pd.read_csv(ROOT / path, encoding="utf-8-sig")
    frame["version"] = frame.version.replace(VERSIONS)
    if len(frame) != expected or frame.duplicated(keys).any() or frame[keys].isna().any().any():
        raise ValueError(f"Invalid or missing keys in {path}")
    return frame.set_index(keys).sort_index()


def prompt_results():
    base = "results/image_similarity/"
    pixels = load(base + "metrics_denoise.csv", IMAGE, 2160)
    distance = load(base + "fid_proxy.csv", IMAGE, 2160)
    fid = load(base + "fid_true.csv", GROUP, 72)
    ratings = load("data/explainability/expert_ratings/expert_ratings_2160.csv", IMAGE, 2160)
    expected = pd.MultiIndex.from_product(
        [sorted(fid.index.unique("category")), [0.50, 0.65, 0.75], ["baseline", "optimized"], range(1, 31)],
        names=IMAGE,
    )
    for frame in (pixels, distance, ratings):
        pd.testing.assert_index_equal(frame.index, expected)
    pd.testing.assert_index_equal(fid.index, expected.droplevel("index").unique())
    if not fid.n.eq(30).all():
        raise ValueError("Each FID comparison must use 30 reconstructions.")
    measures = pixels[["psnr", "ssim"]].assign(centroid_distance=distance.value)
    scores = ratings[RATINGS + ["expert_composite"]]
    for table in (measures, scores, fid[["fid"]]):
        if not np.isfinite(table.to_numpy()).all():
            raise ValueError("Missing or invalid measurements.")
    np.testing.assert_allclose(scores[RATINGS].mean(axis=1), scores.expert_composite)
    means = measures.groupby(level=GROUP).mean().add_suffix("_mean")
    return fid[["n", "fid"]].join(means).reset_index(), scores.groupby(level=GROUP).mean().reset_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    out = parser.parse_args().out
    fig8 = classifier()
    fig10, fig11 = prompt_results()
    out.mkdir(parents=True, exist_ok=True)
    for name, data in [("fig08", fig8), ("fig10", fig10), ("fig11", fig11)]:
        data.to_csv(out / (name + ".csv"), index=False, float_format="%.12g")
    print("Verified 10 classifier configurations and 2,160 matched records in 72 settings.")


if __name__ == "__main__":
    main()
