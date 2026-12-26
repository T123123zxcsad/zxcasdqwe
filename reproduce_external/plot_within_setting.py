"""Draw the supplementary fixed-budget comparison from the result table."""
import argparse
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MultipleLocator, PercentFormatter
import numpy as np
import pandas as pd


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("table", type=Path)
    p.add_argument("--out", type=Path, required=True)
    opts = p.parse_args()
    d = pd.read_csv(opts.table)
    met = ["F", "S", "PSNR", "SSIM"]
    groups = [(v, s) for v in ["baseline", "optimized"] for s in [.5, .65, .75]]
    mat = d.set_index(["version", "denoise", "metric"]).precision
    val = np.array([[mat[v, s, m] for m in met] for v, s in groups])
    total = d[d.version.eq("average")].set_index("metric").loc[met]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8.2, "pdf.fonttype": 42,
                         "savefig.facecolor": "white", "axes.linewidth": .6})
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.10, 3.12), gridspec_kw={"width_ratios": [1.21, 1]})
    fig.subplots_adjust(left=.193, right=.98, top=.83, bottom=.172, wspace=.39)
    cmap = LinearSegmentedColormap.from_list("teal", ["#F4F8F7", "#B3D3CF", "#187A78"])
    a.imshow(val, vmin=.15, vmax=.65, cmap=cmap, aspect="auto", interpolation="nearest")
    a.set_xticks(range(4), labels=met)
    a.set_yticks(range(6), labels=[f"{v.capitalize()}  {s:.2f}" for v,s in groups])
    a.tick_params(axis="both", length=0, pad=6)
    a.set_xticks(np.arange(-.5,4), minor=True)
    a.set_yticks(np.arange(-.5,6), minor=True)
    a.tick_params(which="minor", length=0)
    a.grid(which="minor", color="white", linewidth=1)
    a.axhline(2.5, color="white", linewidth=2.5)
    for y in range(6):
        for x in range(4):
            a.text(x, y, f"{100*val[y,x]:.1f}", ha="center", va="center",
                   color="white" if val[y,x]>.47 else "#142527", fontweight="bold" if x == 0 else "normal")
    a.set_title("Precision within each setting (%)", fontsize=8.7, pad=9)
    a.text(0, 1.11, "a", transform=a.transAxes, fontsize=11, fontweight="bold", va="bottom", ha="left")
    for spine in a.spines.values():
        spine.set_visible(False)
    a.get_xticklabels()[0].set_fontweight("bold")

    b.axvline(.25, ls="--", lw=.85, color="#72787B")
    b.set_yticks(range(4), labels=met)
    b.set_ylim(3.56,-.56)
    b.set_xlim(.08,.58)
    b.set_xticks([.10,.25,.40,.55])
    b.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    b.set_xlabel("Precision (95% CI)")
    b.tick_params(axis="y", length=0, pad=5)
    b.tick_params(axis="x", length=2.5, pad=4)
    for spine in ("top","right","left"):
        b.spines[spine].set_visible(False)
    for i,(metric, row) in enumerate(total.iterrows()):
        color = "#187A78" if metric == "F" else "#596970"
        b.errorbar(row.precision, i, xerr=[[row.precision-row.ci95_low], [row.ci95_high-row.precision]],
                   color=color, fmt="D" if metric=="F" else "o", markersize=4, capsize=2.7, lw=1.05)
    b.get_yticklabels()[0].set_fontweight("bold")
    b.set_title("Average across six settings", fontsize=8.7, pad=9)
    b.text(0, 1.11, "b", transform=b.transAxes, fontsize=11, fontweight="bold", va="bottom", ha="left")
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    area_a, area_b = [ax.get_window_extent(renderer) for ax in (a,b)]
    assert max(abs(area_a.y0-area_b.y0), abs(area_a.y1-area_b.y1))*72/fig.dpi < 1.5
    labels = [t for ax in (a,b) for t in [ax.title, *ax.texts, *ax.get_xticklabels(), *ax.get_yticklabels(), ax.xaxis.label] if t.get_text().strip()]
    boxes = [(t.get_text(), t.get_window_extent(renderer)) for t in labels]
    for text, box in boxes:
        assert box.x0>=0 and box.x1<=fig.bbox.width and box.y0>=0 and box.y1<=fig.bbox.height, (text,box)
    for (t,r), (u,s) in combinations(boxes,2):
        assert not r.overlaps(s), (t,u)
    for suffix in [".png",".pdf"]:
        fig.savefig(opts.out.with_suffix(suffix), dpi=600)


if __name__ == "__main__":
    main()
