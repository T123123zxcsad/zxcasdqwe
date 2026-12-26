"""Fixed-budget screening within each prompt and denoising setting."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata


SETTINGS = [(v, d) for v in ("baseline", "optimized") for d in (0.50, 0.65, 0.75)]
METRICS = {"F": "F_feature", "S": "S_score", "PSNR": "psnr_raw", "SSIM": "ssim_raw"}
REPLICATES = 5000
SEED = 20261219
BUDGET = 36


def membership(a, mass):
    """Share the remaining group mass equally among observations at the cutoff."""
    first = rankdata(a, method="min", axis=-1, nan_policy="omit") - 1
    last = rankdata(a, method="max", axis=-1, nan_policy="omit")
    frac = (mass - first) / (last - first)
    return np.nan_to_num(np.clip(frac, 0, 1), nan=0)


def estimate(cube):
    # shape: replicate x source x setting x score
    vals = cube.transpose(0, 2, 3, 1)
    y = vals[:, :, -1]
    size = np.isfinite(y).sum(axis=-1)
    target = membership(y, size[..., None] / 4)
    np.testing.assert_allclose(target.sum(axis=-1), size / 4)
    assert size.min() > BUDGET
    q = membership(vals[:, :, :-1], BUDGET)
    np.testing.assert_allclose(q.sum(axis=-1), BUDGET)
    hits = (q * target[:, :, None, :]).sum(axis=-1)
    return hits / BUDGET


def prepare(df):
    columns = [*METRICS.values(), "expert_composite"]
    assert len(df) == 2158 and df.source.nunique() == 360
    assert df[columns].notna().all(axis=None)
    assert df[["source", "version", "denoise"]].duplicated().sum() == 0
    assert set(zip(df.version, df.denoise)) == set(SETTINGS)
    roster = df[["category", "source"]].drop_duplicates().sort_values(["category", "source"])
    assert roster.source.nunique() == len(roster) == 360
    classes = roster.groupby("category", sort=True).size()
    assert len(classes) == 12 and classes.eq(30).all()
    ix = pd.MultiIndex.from_tuples([(s, v, d) for s in roster.source for v, d in SETTINGS],
                                  names=["source", "version", "denoise"])
    arr = df.set_index(["source", "version", "denoise"]).reindex(ix)[columns].to_numpy().reshape(360, 6, 5)
    assert np.isfinite(arr[:, :, -1]).sum() == len(df)
    return arr


def sensitivity_allocation(df):
    """Fixed-allocation null under the manuscript's original pooled target."""
    target = df.expert_composite.le(df.expert_composite.quantile(.25))
    x = df.assign(target=target)
    queue = x.nsmallest(216, "F_feature")
    assert queue.F_feature.max() == queue.F_feature.iloc[-1]
    assert (df.F_feature == queue.F_feature.max()).sum() == 1
    rates = x.groupby(["version", "denoise"]).target.mean()
    counts = queue.groupby(["version", "denoise"]).size().reindex(rates.index, fill_value=0)
    matched = float((counts * rates).sum() / len(queue))
    return dict(pooled_target_n=int(target.sum()), pooled_queue_n=len(queue), pooled_queue_hits=int(queue.target.sum()),
                matched_random_precision=matched,
                settings=[dict(version=v, denoise=d, global_target_rate=float(rates[v, d]), f_queue_n=int(counts[v, d]))
                          for v, d in SETTINGS])


def run(path, out):
    df = pd.read_csv(path, float_precision="round_trip")
    arr = prepare(df)
    point = estimate(arr[None])[0]
    rng = np.random.default_rng(SEED)
    ids = (rng.integers(0, 30, size=(REPLICATES, 12, 30)) + np.arange(12)[None, :, None] * 30).reshape(REPLICATES, 360)
    boot = np.concatenate([estimate(arr[ix]) for ix in np.array_split(ids, 50)])
    all_points = np.concatenate([point, point.mean(axis=0, keepdims=True)])
    all_boot = np.concatenate([boot, boot.mean(axis=1, keepdims=True)], axis=1)
    labels = SETTINGS + [("average", None)]
    counts = [int(np.isfinite(arr[:, k, -1]).sum()) for k in range(6)] + [len(df)]
    rows, contrasts = [], []
    for j, (version, strength) in enumerate(labels):
        base = dict(version=version, denoise=strength, n_images=counts[j], queue_n=BUDGET * (6 if j == 6 else 1))
        for k, metric in enumerate(METRICS):
            lo, hi = np.quantile(all_boot[:, j, k], [.025, .975])
            rows.append(dict(**base, metric=metric, precision=all_points[j, k], ci95_low=lo, ci95_high=hi))
        for k, cmp in enumerate(["random", *list(METRICS)[1:]]):
            ref = .25 if k == 0 else all_points[j, k]
            sims = .25 if k == 0 else all_boot[:, j, k]
            lo, hi = np.quantile(all_boot[:, j, 0] - sims, [.025, .975])
            contrasts.append(dict(**base, contrast=f"F minus {cmp}", difference=all_points[j, 0]-ref, ci95_low=lo, ci95_high=hi))
    out.mkdir(parents=True, exist_ok=True)
    stats, dif = pd.DataFrame(rows), pd.DataFrame(contrasts)
    stats.to_csv(out / "screening_by_setting.csv", index=False, float_format="%.9f")
    dif.to_csv(out / "paired_precision_contrasts.csv", index=False, float_format="%.9f")
    summary = dict(
        data_n=len(df), sources=int(df.source.nunique()), settings_n=6, bootstrap_reps=REPLICATES, bootstrap_seed=SEED,
        budget_per_setting=BUDGET, target_fraction=.25, random_precision=.25,
        tie_policy="Fractional membership at either cutoff; target and queue masses preserved.",
        inference="Pointwise percentile 95% intervals, resampling source photos within all 12 building classes, retaining their setting combinations.",
        allocation_diagnostic=sensitivity_allocation(df),
    )
    (out / "analysis_summary.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")
    print(stats[stats.version.eq("average")].round(5).to_string(index=False))
    print(dif[dif.version.eq("average")].round(5).to_string(index=False))
    print("Matched random, pooled target:", summary["allocation_diagnostic"]["matched_random_precision"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("--out", type=Path, required=True)
    opts = p.parse_args()
    run(opts.data, opts.out)
