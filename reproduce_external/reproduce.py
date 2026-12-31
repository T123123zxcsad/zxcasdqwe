"""Recompute internal screening results and the external automated comparison without images."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr

from plot_figure23 import FIELDS, METRICS, plot as plot23


ROOT = Path(__file__).resolve().parent


def check_table(actual, expected, keys):
    a, b = (x.set_index(keys).sort_index() for x in (actual, expected))
    assert a.index.equals(b.index)
    for c in a:
        if pd.api.types.is_numeric_dtype(a[c]):
            np.testing.assert_allclose(a[c], b[c], rtol=0, atol=1e-9, equal_nan=True)
        else:
            assert a[c].equals(b[c]), c


def automatic_contrasts(data):
    """Replicate the original source bootstrap, including its RNG draw order."""
    rng = np.random.default_rng(20261218)
    fields = ["C_class", "F_feature", "N_neighborhood", "S_score", "hsce", "regional_ms_ssim", "material"]
    names = {col: label for label, col in METRICS}

    def interval(x):
        return np.quantile(rng.choice(x, size=(5000, len(x)), replace=True).mean(axis=1), [.025, .975])

    for _, group in data.groupby(["prompt_type", "denoise"], sort=True):
        for col in fields:
            x = group[col].dropna().to_numpy()
            if len(x):
                interval(x)
    rows = []
    for d in sorted(data.denoise.unique()):
        base = data[data.denoise.eq(d) & data.prompt_type.eq("baseline")].set_index("source").sort_index()
        opt = data[data.denoise.eq(d) & data.prompt_type.eq("optimized")].set_index("source").sort_index()
        assert base.index.equals(opt.index) and len(base) == 120
        for col in fields:
            diff = (opt[col] - base[col]).dropna().to_numpy()
            if len(diff):
                lo, hi = interval(diff)
            if col in names:
                rows.append(dict(zip(FIELDS, [names[col], d, len(diff), base[col].mean(), opt[col].mean(), diff.mean(), lo, hi])))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="reproduced", type=Path)
    options = parser.parse_args()
    dest = options.out
    dest.mkdir(parents=True, exist_ok=True)
    i = pd.read_csv(ROOT / "data/internal_primary_scores.csv", float_precision="round_trip")
    assert len(i) == 2158 and i.source.nunique() == 360
    y = i.expert_composite
    low, high = y.quantile([.25, .75])
    below, above = y.le(low), y.ge(high)
    n = round(len(i) * .10)
    q = i.nsmallest(n, "F_feature")
    hits = int(q.expert_composite.le(low).sum())
    auc = mannwhitneyu(i.F_feature[above], i.F_feature[below]).statistic / (above.sum() * below.sum())
    rho = spearmanr(i.F_feature, y).statistic
    assert (low, high, int(below.sum()), int(above.sum()), hits, n) == (5.75, 7.25, 548, 695, 125, 216)
    assert round(auc, 3) == .755 and round(rho, 3) == .369
    primary = dict(n=len(i), sources=i.source.nunique(), low_cutoff=low, upper_cutoff=high,
                   n_low=int(below.sum()), n_high=int(above.sum()), f_queue_n=n, f_queue_hits=hits,
                   f_queue_precision=hits/n, random_reference=float(below.mean()), f_spearman=rho, f_quartile_auc=auc)
    (dest / "internal_primary.json").write_text(json.dumps(primary, indent=2), encoding="utf-8")

    t = pd.read_csv(ROOT / "data/external_scores.csv", float_precision="round_trip")
    assert len(t) == 720 and t.source.nunique() == 120
    assert all(n == 6 for n in t.groupby("source").size())
    paired = automatic_contrasts(t)
    check_table(paired, pd.read_csv(ROOT.parent / "results/external_automated/figure23.csv"), ["metric", "denoise"])
    paired.to_csv(dest / "figure23.csv", index=False)
    plot23(paired.to_dict(orient="records"), dest / "regional_contrasts")

    print("Verified internal F estimates and the Figure 23 automated contrasts.")


if __name__ == "__main__":
    main()
