"""Reproduce the two screening figures and the round B sensitivity analysis."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from analyze_external_expert_ratings import BOOTSTRAP, SEED, corr, membership
from plot_screening import render

ROOT = Path(__file__).resolve().parents[2]
REVIEW_SEED = 2026123131
DATA = ROOT / "data/explainability/external_validation"
METHODS = {"F": "F_feature", "PSNR": "psnr_raw", "SSIM": "ssim_raw", "S": "S_score"}


def internal(folder):
    scores = pd.read_csv(ROOT / "reproduce_external/data/internal_primary_scores.csv",
                         float_precision="round_trip")
    scores["low"] = scores.expert_composite.le(scores.expert_composite.quantile(.25))
    assert len(scores) == 2158 and scores.low.sum() == 548
    stats = json.loads((folder / "paper_statistics_summary.json").read_text(encoding="utf-8"))
    reference = pd.read_csv(ROOT / "results/latest_explainability/Figure_15_values.csv").set_index("score")
    budget = round(.10 * len(scores))
    rows = []
    for label, column in METHODS.items():
        rho = stats["rho"]["full"][column]
        low, high = stats["rho"]["ci_full"][column]
        auc = stats["auc_quartile"]["full"][column]
        hits = int(scores.nsmallest(budget, column).low.sum())
        ref = reference.loc[label]
        np.testing.assert_allclose(np.round([rho, low, high, auc], 3),
                                   [ref.spearman_rho, ref.ci95_low, ref.ci95_high, ref.auc])
        assert (hits, budget) == (ref.low_scoring_images, ref.queue_n)
        rows.append([label, *np.round([rho, low, high, auc], 3), hits/budget, hits, budget, "observed"])

    settings = ["version", "denoise"]
    counts = scores.nsmallest(budget, "F_feature").groupby(settings).size()
    expected = counts.mul(scores.groupby(settings).low.mean()).sum() / budget
    for label, rate in [("Matched random", expected), ("Simple random", scores.low.mean())]:
        rows.append([label, *([np.nan] * 4), rate, rate*budget, budget, "expected"])
    return pd.DataFrame(rows, columns=["method", "rho", "lo", "hi", "auc", "proportion",
                                       "count", "selected", "status"])


def estimates(frame, series, per_class, seed):
    # Keep complete source clusters together. Each source has the same six ordered settings.
    frame = frame.sort_values(["category", "source_id", "prompt_type", "denoise"])
    groups = ["source_id", "prompt_type", "denoise"]
    assert frame.category.nunique() == 12 and frame.groupby("category").source_id.nunique().eq(per_class).all()
    assert frame.groupby("source_id").size().eq(6).all() and not frame.duplicated(groups).any()
    assert len(frame[groups[1:]].drop_duplicates()) == 6
    rng = np.random.default_rng(seed)
    n = per_class
    # Preserve the original draw order of the two separate analyses.
    if n == 10:
        picks = rng.integers(n, size=(BOOTSTRAP, 12, n)) + np.arange(12)[None, :, None]*n
        picks = picks.reshape(BOOTSTRAP, -1)
    else:
        picks = np.hstack([rng.integers(n, size=(BOOTSTRAP, n)) + j*n for j in range(12)])
    draws = np.vstack([np.arange(12*n), picks])
    values = []
    for start in range(0, len(draws), 150):
        block = draws[start:start+150]
        ix = (block[:, :, None]*6 + np.arange(6)).reshape(len(block), -1)
        f = frame.F_feature.to_numpy()[ix]
        queue = membership(f, len(frame)/10)
        by_setting = queue.reshape(len(block), -1, 6).sum(axis=1)
        ranks = rankdata(f, axis=1)
        results = []
        for column in series.values():
            ratings = frame[column].to_numpy()[ix]
            low = membership(ratings, len(frame)/4)
            share = (queue*low).sum(axis=1) / queue.sum(axis=1)
            rate = low.reshape(len(block), -1, 6).mean(axis=1)
            matched = (by_setting*rate).sum(axis=1) / queue.sum(axis=1)
            rho = corr(ranks, rankdata(ratings, axis=1))
            results.append(np.column_stack([share, matched, share-matched, rho]))
        values.append(np.stack(results, axis=1))

    result = np.concatenate(values)
    for j, name in enumerate(series):
        share, matched, gain, rho = result[0, j]
        ci = np.quantile(result[1:, j], [.025, .975], axis=0)
        yield [name, len(frame), n*12, share, matched, gain, *ci[:, 0], *ci[:, 2], rho, *ci[:, 3]]


def sensitivity(frame):
    """Drop the 12 recovered B entries, retaining all other rows from their sources."""
    data = frame.loc[frame.B_recovered.eq(0)].sort_values(["category", "source_id"])
    assert len(data) == 564 and data.source_id.nunique() == 96
    f, y = data.F_feature.to_numpy(), data.B_composite.to_numpy()
    sources, codes = np.unique(data.source_id, return_inverse=True)
    assert np.array_equal(sources, data.source_id.unique())
    rows = [np.flatnonzero(codes == j) for j in range(len(sources))]
    rng = np.random.default_rng(REVIEW_SEED)
    draws = rng.integers(8, size=(BOOTSTRAP, 12, 8)) + np.arange(12)[None, :, None]*8
    # Source clusters are no longer all the same size. Batch draws of equal length.
    buckets = {}
    for pick in draws.reshape(BOOTSTRAP, -1):
        ix = np.concatenate([rows[j] for j in pick])
        buckets.setdefault(len(ix), []).append(ix)

    def measure(ix):
        x, r = f[ix], y[ix]
        q = membership(x, x.shape[1]/10)
        low = membership(r, r.shape[1]/4)
        return np.column_stack([corr(rankdata(x, axis=1), rankdata(r, axis=1)),
                                (q*low).sum(axis=1)/q.sum(axis=1)])

    point = measure(np.arange(len(data))[None, :])[0]
    samples = np.concatenate([measure(np.stack(group[j:j+200]))
                              for group in buckets.values() for j in range(0, len(group), 200)])
    ci = np.quantile(samples, [.025, .975], axis=0)
    return pd.DataFrame([["B", len(data), len(sources), *point, *ci[:, 0], *ci[:, 1]]],
                        columns=["round", "n", "sources", "rho", "F_share", "rho_low",
                                 "rho_high", "F_low", "F_high"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Root of the reproduce_paper.py run")
    run = parser.parse_args().run.resolve()
    out = run / "screening"
    out.mkdir(parents=True, exist_ok=True)
    internal(run / "internal_figures").to_csv(out / "fig15.csv", index=False)
    contrasts = pd.read_csv(run / "automated/figure23.csv")
    assert len(contrasts) == 12 and contrasts.n_sources.eq(120).all()
    contrasts.to_csv(out / "fig23ab.csv", index=False)

    expert = pd.read_csv(run / "external_expert/joined_rating_scores.csv")
    reviews = pd.read_csv(DATA / "calibrated_holdout.csv")
    holdout = expert.merge(reviews, on="task_id", validate="one_to_one")
    assert len(holdout) == len(reviews) == 576 and len(expert) == 720
    assert holdout.B_recovered.isin([0, 1]).all() and holdout.B_recovered.sum() == 12
    for letter in "ABC":
        columns = [letter + "_" + key for key in
                   ["type_form", "component_relationships", "material_appearance", "aesthetics"]]
        assert np.isfinite(holdout[columns]).all(axis=None)
        np.testing.assert_allclose(holdout[columns].mean(axis=1), holdout[letter + "_composite"])

    cols = {f"Expert {j}": f"RATER_{j}_expert_composite" for j in range(1, 5)}
    rounds = {"Review " + j: j + "_composite" for j in "ABC"}
    rows = list(estimates(expert, cols, 10, SEED))
    rows.extend(estimates(holdout, rounds, 8, REVIEW_SEED))
    result = pd.DataFrame(rows, columns=["series", "n", "sources", "F_share", "matched_share",
                                         "gain", "F_low", "F_high", "gain_low", "gain_high",
                                         "rho", "rho_low", "rho_high"])
    result.iloc[:, :10].to_csv(out / "fig23cd.csv", index=False)
    result[["series", "n", "sources", "rho", "rho_low", "rho_high"]].to_csv(
        out / "external_rank_correlations.csv", index=False)
    sensitivity(holdout).to_csv(out / "round_B_sensitivity.csv", index=False)
    render(out)
    print("Rebuilt Figures 15 and 23, all seven screening estimates and round B sensitivity.")


if __name__ == "__main__":
    main()
