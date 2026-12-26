# -*- coding: utf-8 -*-
"""Recompute paper-facing statistics and figures from the latest classifier run."""
from __future__ import annotations

import argparse
import json
import shutil
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["font.family"] = "Arial"
matplotlib.rcParams["axes.unicode_minus"] = False
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr


ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "results/latest_explainability"
INPUTS = ROOT / "data/explainability/input_tables"
FULL_METRICS = INPUTS / "metrics_full_clean.csv"
S360_METRICS = INPUTS / "metrics_360_quality_clean.csv"
RNG = np.random.default_rng(20261216)
NBOOT = 1000

COLORS = {"S": "#8C4A3C", "PSNR": "#6F8FAF", "SSIM": "#93AD8C"}
COMPONENT_COLORS = {"C": "#C08A7A", "F": "#7C9AB5", "N": "#93AD8C"}


def auc_rank(score, label):
    score = np.asarray(score, dtype=float)
    label = np.asarray(label, dtype=bool)
    pos, neg = int(label.sum()), int((~label).sum())
    if not pos or not neg:
        return float("nan")
    ranks = rankdata(score)
    return float((ranks[label].sum() - pos * (pos + 1) / 2) / (pos * neg))


def merge_run(run_csv, metrics_csv):
    run = pd.read_csv(run_csv, encoding="utf-8-sig")
    run = run.loc[run.get("error", pd.Series("", index=run.index)).fillna("").astype(str).eq("")].copy()
    metrics = pd.read_csv(metrics_csv, encoding="utf-8-sig")
    common = [c for c in metrics.columns if c == "image_id" or c not in run.columns]
    return run.merge(metrics[common], on="image_id", how="left", validate="one_to_one")


def add_source(d):
    d = d.copy()
    if "source_key" in d:
        d["_source"] = d.source_key.astype(str)
    else:
        d["_source"] = d.category.astype(str) + "|" + d["index"].astype(str)
    return d


def cluster_bootstrap_correlations(d, score_columns, label_column="expert_composite"):
    clusters = d["_source"].astype(str).to_numpy()
    unique = np.unique(clusters)
    groups = {key: np.flatnonzero(clusters == key) for key in unique}
    point = {
        col: float(spearmanr(d[col], d[label_column]).statistic)
        for col in score_columns
    }
    boot = {col: [] for col in score_columns}
    for _ in range(NBOOT):
        picks = RNG.choice(unique, size=len(unique), replace=True)
        idx = np.concatenate([groups[key] for key in picks])
        sample = d.iloc[idx]
        for col in score_columns:
            boot[col].append(float(spearmanr(sample[col], sample[label_column]).statistic))
    cis = {
        col: np.nanpercentile(values, [2.5, 97.5]).tolist()
        for col, values in boot.items()
    }
    return point, cis, boot


def bootstrap_differences(d, label, score_columns):
    clusters = d["_source"].astype(str).to_numpy()
    unique = np.unique(clusters)
    groups = {key: np.flatnonzero(clusters == key) for key in unique}
    hi = d[label].to_numpy(dtype=bool)
    lo = d["low_expert"].to_numpy(dtype=bool)
    values = {"rho_S_minus_PSNR": [], "rho_S_minus_SSIM": [], "auc_S_minus_PSNR": [], "auc_S_minus_SSIM": []}
    for _ in range(NBOOT):
        picks = RNG.choice(unique, size=len(unique), replace=True)
        idx = np.concatenate([groups[key] for key in picks])
        sample = d.iloc[idx]
        y_hi = hi[idx]
        y_lo = lo[idx]
        extreme = y_hi | y_lo
        y = y_hi[extreme]
        if len(y) == 0 or y.all() or (~y).all():
            continue
        rho = {col: float(spearmanr(sample[col], sample.expert_composite).statistic) for col in score_columns}
        auc = {col: auc_rank(sample[col].to_numpy()[extreme], y) for col in score_columns}
        values["rho_S_minus_PSNR"].append(rho["S_score"] - rho["psnr_raw"])
        values["rho_S_minus_SSIM"].append(rho["S_score"] - rho["ssim_raw"])
        values["auc_S_minus_PSNR"].append(auc["S_score"] - auc["psnr_raw"])
        values["auc_S_minus_SSIM"].append(auc["S_score"] - auc["ssim_raw"])
    return {
        key: {"low": float(np.percentile(val, 2.5)), "high": float(np.percentile(val, 97.5))}
        for key, val in values.items()
    }, values


def plot_figure14(d360, dfull, stats):
    fig, axes = plt.subplots(1, 3, figsize=(15.34, 4.9), gridspec_kw={"width_ratios": [1, 1, 0.95]})
    for ax, data, title, color in [
        (axes[0], d360, "360 quality-stratified", "#B77E73"),
        (axes[1], dfull, f"{len(dfull)} full set", "#6F94B6"),
    ]:
        x = data.S_score.to_numpy()
        y = data.expert_composite.to_numpy()
        ax.scatter(x, y, s=8, alpha=0.30, color=color, edgecolors="none")
        bins = pd.qcut(x, 12, duplicates="drop")
        trend = data.assign(_bin=bins).groupby("_bin", observed=True).agg(x=("S_score", "median"), y=("expert_composite", "median"))
        ax.plot(trend.x, trend.y, "o-", color="#222222", lw=1.2, ms=3.4)
        label = "360" if len(data) < 500 else "full"
        rho = stats["rho"][label]
        auc = stats["auc"][label]
        auc_label = "A–D AUC" if label == "360" else "quartile AUC"
        ax.set_title(f"{title}\nρ = {rho:.3f}, {auc_label} = {auc:.3f}", fontsize=10, fontweight="bold")
        ax.set_xlabel("Proposed bottleneck score", fontsize=8)
        ax.set_ylabel("Expert composite score", fontsize=8)
        ax.grid(alpha=0.2)
        ax.tick_params(labelsize=7)
    ax = axes[2]
    x = np.arange(3)
    width = 0.25
    labels = ["Ours", "PSNR", "SSIM"]
    vals360 = [stats["rho"][f"360_{x}"] for x in ["S", "PSNR", "SSIM"]]
    valsfull = [stats["rho"][f"full_{x}"] for x in ["S", "PSNR", "SSIM"]]
    bars1 = ax.bar(x - 0.16, vals360, width=0.32, color="#B77E73", label="360")
    bars2 = ax.bar(x + 0.16, valsfull, width=0.32, color="#6F94B6", label=str(len(dfull)))
    for bars in (bars1, bars2):
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height()+0.008, f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=6.5)
    ax.set_xticks(x, labels, fontsize=7)
    ax.set_ylabel("Spearman ρ", fontsize=8)
    ax.set_title("Correlation with expert score", fontsize=10, fontweight="bold")
    ax.set_ylim(0, max(vals360 + valsfull) + 0.1)
    ax.grid(axis="y", alpha=0.2)
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout(pad=0.8, rect=[0, 0.05, 1, 1])
    fig.text(0.01, 0.008, "Figure 14. Score agreement with review ratings.", fontsize=10, fontweight="bold", color="#34404a")
    fig.savefig(RUN / "paper_figure14.png", dpi=100, facecolor="white")
    plt.close(fig)


def correlation_matrix(d):
    components = {"S overall": "S_score", "C class": "C_class", "F feature": "F_feature", "N neighborhood": "N_neighborhood"}
    dimensions = {"Type": "expert_type", "Structure": "expert_struct", "Material": "expert_mat", "Aesthetics": "expert_aes", "Overall": "expert_composite"}
    return pd.DataFrame(
        [[spearmanr(d[col], d[target]).statistic for target in dimensions.values()] for col in components.values()],
        index=components.keys(), columns=dimensions.keys(),
    )


def plot_figure15(d360, dfull):
    mats = [correlation_matrix(d360), correlation_matrix(dfull)]
    fig, axes = plt.subplots(1, 2, figsize=(15.43, 5.17), gridspec_kw={"width_ratios": [1, 1]})
    vmax = max(abs(x.to_numpy()).max() for x in mats)
    for ax, mat, title in zip(axes, mats, ["360 samples", f"{len(dfull)} samples"]):
        im = ax.imshow(mat.to_numpy(), cmap="YlOrBr", vmin=0, vmax=max(vmax, 0.01), aspect="auto")
        ax.set_xticks(np.arange(len(mat.columns)), mat.columns, fontsize=8)
        ax.set_yticks(np.arange(len(mat.index)), mat.index, fontsize=8)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                value = mat.iloc[i, j]
                ax.text(j, i, f"{value:.3f}", ha="center", va="center", fontsize=7,
                        color="white" if value > 0.34 else "#1f2933")
        ax.set_title(title, fontsize=12, fontweight="bold")
    fig.subplots_adjust(left=0.09, right=0.88, bottom=0.20, top=0.9, wspace=0.32)
    cax=fig.add_axes([0.915,0.20,0.014,0.68])
    fig.colorbar(im,cax=cax).ax.tick_params(labelsize=7)
    fig.text(0.003, 0.008, "Figure 15. Correlations across review dimensions.", fontsize=10, fontweight="bold", color="#34404a")
    fig.savefig(RUN / "paper_figure15.png", dpi=100, facecolor="white")
    plt.close(fig)


def plot_figure16(d360, dfull, out_stats):
    fig, axes = plt.subplots(1, 3, figsize=(15.71, 4.99), gridspec_kw={"width_ratios": [0.85, 1.3, 0.85]})
    tiers = [str(x) for x in ["A", "B", "C", "D"]]
    data = [d360.loc[d360.tier.astype(str) == t, "S_score"].dropna().to_numpy() for t in tiers]
    bp = axes[0].boxplot(data, tick_labels=tiers, patch_artist=True, widths=0.56, showfliers=False)
    for patch, color in zip(bp["boxes"], ["#BD887D", "#9EAF9A", "#84A0B8", "#B9A98D"]):
        patch.set_facecolor(color); patch.set_alpha(0.65)
    for i, values in enumerate(data, start=1):
        median = float(np.median(values))
        axes[0].text(i, median + 0.012, f"{median:.3f}", ha="center", va="bottom", fontsize=6.5)
    axes[0].set_title("(a) 360: tier distribution", fontsize=9, fontweight="bold", loc="left")
    axes[0].set_xlabel("Expert tier (high → low)", fontsize=8); axes[0].set_ylabel("Proposed score", fontsize=8)
    axes[0].grid(axis="y", alpha=0.2); axes[0].tick_params(labelsize=7)
    classes = []
    for cat, group in dfull.groupby("category", sort=False):
        if len(group) >= 10:
            classes.append((str(cat), float(spearmanr(group.S_score, group.expert_composite).statistic), len(group)))
    classes.sort(key=lambda x: x[1])
    ax = axes[1]
    display = {
        "Ancestral_Hall": "Ancestral hall", "Arch_Bridge": "Arch bridge",
        "Beijing_Courtyard_House": "Courtyard house", "Chinese_Pagoda": "Pagoda",
        "Chinese_Palace": "Palace", "Chinese_Pavilion": "Pavilion",
        "Fujian_Hakka_Tulou": "Tulou", "Guangxi_Ganlan_Style_Stilt_Houses": "Stilt house",
        "Memorial_Archway": "Archway", "Shanxi_Cave_Dwellings": "Cave dwelling",
        "Traditional_Opera_Stage": "Opera stage", "Yunnan_one_seal_Courtyard_Houses": "Yunnan courtyard",
    }
    labels = [display.get(x[0], x[0].replace("_", " ")) for x in classes]
    vals = [x[1] for x in classes]
    ax.barh(np.arange(len(labels)), vals, color="#7898B8")
    ax.set_yticks(np.arange(len(labels)), labels, fontsize=6.5)
    for i, v in enumerate(vals): ax.text(v + 0.008, i, f"{v:.2f}", va="center", fontsize=6)
    ax.set_xlim(0, max(vals) + 0.1); ax.set_xlabel("Spearman ρ", fontsize=8)
    ax.set_title(f"(b) {len(dfull)}: category-wise ρ", fontsize=9, fontweight="bold", loc="left")
    ax.grid(axis="x", alpha=0.2); ax.tick_params(axis="x", labelsize=7)
    ax = axes[2]
    gen = []
    for name, group in [("d=0.50", dfull[dfull.denoise == 0.5]), ("d=0.65", dfull[dfull.denoise == 0.65]), ("d=0.75", dfull[dfull.denoise == 0.75]),
                        ("Baseline", dfull[dfull.version.astype(str).str.lower() == "baseline"]),
                        ("Optimized", dfull[dfull.version.astype(str).str.lower() == "optimized"])]:
        gen.append((name, float(spearmanr(group.S_score, group.expert_composite).statistic)))
    out_stats["figure16_generation_setting_rho"] = dict(gen)
    ax.bar(np.arange(len(gen)), [x[1] for x in gen], color=["#B77E73"]*3+["#6F94B6"]*2)
    for i, (_, v) in enumerate(gen): ax.text(i, v+0.008, f"{v:.2f}", ha="center", fontsize=7)
    ax.set_xticks(np.arange(len(gen)), [x[0] for x in gen], rotation=32, ha="right", fontsize=7)
    ax.set_ylim(0, max(x[1] for x in gen)+0.12); ax.set_ylabel("Spearman ρ", fontsize=8)
    ax.set_title(f"(c) {len(dfull)}: generation settings", fontsize=9, fontweight="bold", loc="left")
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout(pad=0.8, rect=[0, 0.06, 1, 1])
    fig.text(0.003, 0.008, "Figure 16. Review-score patterns.", fontsize=10, fontweight="bold", color="#34404a")
    fig.savefig(RUN / "paper_figure16.png", dpi=100, facecolor="white")
    plt.close(fig)


def ablations(d):
    comps = d[["C_class", "F_feature", "N_neighborhood"]]
    scores = {
        "C only": d.C_class,
        "F only": d.F_feature,
        "N only": d.N_neighborhood,
        "Mean": comps.mean(axis=1),
        "Min": comps.min(axis=1),
        "No-min": 0.2*d.C_class + 0.5*d.F_feature + 0.3*d.N_neighborhood,
        "Full S": d.S_score,
    }
    return {name: float(spearmanr(score, d.expert_composite).statistic) for name, score in scores.items()}


def budget_points(d, low, budgets=(0.10, 0.20, 0.30)):
    out=[]
    for budget in budgets:
        n=max(1,int(round(len(d)*budget)))
        for name,col in [("S","S_score"),("PSNR","psnr_raw"),("SSIM","ssim_raw")]:
            picked=d.nsmallest(n,col)
            precision=float(low.loc[picked.index].mean())
            out.append({"budget":budget,"method":name,"n_selected":n,"precision":precision,
                        "low_hits":int(low.loc[picked.index].sum()),"lift":precision/float(low.mean())})
    return out


def figure20_statistics(d):
    dimensions = {"Type/form": "expert_type", "Components": "expert_struct", "Material appearance": "expert_mat"}
    value_columns = ["F_feature", *dimensions.values()]
    wide = d.pivot_table(index=["_source", "denoise"], columns="version", values=value_columns, aggfunc="first")
    wide.columns = [f"{a}_{b}" for a,b in wide.columns]
    wide = wide.reset_index()
    paired_rows=[]
    for label, col in dimensions.items():
        deteriorated = wide[f"{col}_optimized"] < wide[f"{col}_baseline"]
        f_drop = wide["F_feature_optimized"] < wide["F_feature_baseline"]
        paired_rows.append({"dimension":label,"deterioration_pairs":int(deteriorated.sum()),
                            "fraction_deterioration_with_F_drop":float(f_drop[deteriorated].mean())})

    source_ids = d["_source"].astype(str).unique()
    pair_by_source={key:wide[wide["_source"].astype(str)==key] for key in source_ids}
    boot_pair={label:[] for label in dimensions}
    boot_queue={label:[] for label in dimensions}
    for _ in range(NBOOT):
        chosen=RNG.choice(source_ids,size=len(source_ids),replace=True)
        wb=pd.concat([pair_by_source[k] for k in chosen],ignore_index=True)
        for label,col in dimensions.items():
            deteriorated=wb[f"{col}_optimized"] < wb[f"{col}_baseline"]
            f_drop=wb["F_feature_optimized"] < wb["F_feature_baseline"]
            if deteriorated.any():boot_pair[label].append(float(f_drop[deteriorated].mean()))
        selected_parts=[]
        for j,key in enumerate(chosen):
            part=d[d["_source"].astype(str)==key].copy()
            part["_bootstrap_source"]=j
            selected_parts.append(part)
        sample_d=pd.concat(selected_parts,ignore_index=True)
        n=max(1,int(round(len(sample_d)*0.10)))
        queue=sample_d.nsmallest(n,"F_feature")
        for label,col in dimensions.items():
            threshold=float(d[col].quantile(.25))
            boot_queue[label].append(float((queue[col] <= threshold).mean()))

    panel_a=[]
    for row in paired_rows:
        v=boot_pair[row["dimension"]]
        row["ci_low"]=float(np.percentile(v,2.5));row["ci_high"]=float(np.percentile(v,97.5))
        panel_a.append(row)
    n=max(1,int(round(len(d)*.10)))
    queue=d.nsmallest(n,"F_feature")
    panel_b=[]
    for label,col in dimensions.items():
        threshold=float(d[col].quantile(.25))
        observed=float((d[col] <= threshold).mean())
        selected=float((queue[col] <= threshold).mean())
        b=boot_queue[label]
        panel_b.append({"dimension":label,"all_images_fraction":observed,"low_F_queue_fraction":selected,
                        "low_F_queue_ci_low":float(np.percentile(b,2.5)),"low_F_queue_ci_high":float(np.percentile(b,97.5)),
                        "n_low_F":len(queue)})
    return pd.DataFrame(panel_a),pd.DataFrame(panel_b)


def plot_figure20(panel_a,panel_b):
    fig,axes=plt.subplots(1,2,figsize=(16.0,5.1),gridspec_kw={"width_ratios":[1,1]})
    labels=panel_a.dimension.tolist();y=np.arange(len(labels));ax=axes[0]
    values=panel_a.fraction_deterioration_with_F_drop.to_numpy()
    ax.barh(y,values,color="#7898B8",height=.56)
    ax.errorbar(values,y,xerr=[values-panel_a.ci_low.to_numpy(),panel_a.ci_high.to_numpy()-values],
                fmt="none",ecolor="#333333",capsize=3,lw=1)
    for i,v in enumerate(values):ax.text(v+0.018,i,f"{v:.2f}",va="center",fontsize=7)
    ax.set_yticks(y,labels,fontsize=8);ax.set_xlim(0,1);ax.set_xlabel("Fraction of deteriorated pairs with a lower F",fontsize=8)
    ax.set_title("(a) Rated deterioration indicated by F",fontsize=10,fontweight="bold",loc="left");ax.grid(axis="x",alpha=.2)
    ax=axes[1];x=np.arange(len(panel_b));width=.34
    allv=panel_b.all_images_fraction.to_numpy();queue=panel_b.low_F_queue_fraction.to_numpy()
    ax.bar(x-width/2,allv,width,color="#B77E73",label="All images")
    ax.bar(x+width/2,queue,width,color="#6F94B6",label="Lowest 10% by F")
    ax.errorbar(x+width/2,queue,yerr=[queue-panel_b.low_F_queue_ci_low.to_numpy(),panel_b.low_F_queue_ci_high.to_numpy()-queue],
                fmt="none",ecolor="#333333",capsize=3,lw=1)
    ax.set_xticks(x,panel_b.dimension.tolist(),fontsize=7);ax.set_ylim(0,1);ax.set_ylabel("Fraction of images",fontsize=8)
    ax.set_title("(b) Low-rated cases in the review queue",fontsize=10,fontweight="bold",loc="left");ax.legend(frameon=False,fontsize=7);ax.grid(axis="y",alpha=.2)
    fig.tight_layout(pad=.8,rect=[0,0.06,1,1])
    fig.text(0.003,0.008,"Figure 20. Score changes and review-queue prioritisation.",fontsize=10,fontweight="bold",color="#34404a")
    fig.savefig(RUN/"paper_figure20.png",dpi=100,facecolor="white");plt.close(fig)


def plot_figure17(d, label, diff_ci, ablation_values, topk_values, confidence, summary):
    fig, axes = plt.subplots(2, 2, figsize=(15.86, 10.11))
    ax=axes[0,0]
    items=[("Δρ vs PSNR","rho_S_minus_PSNR"), ("Δρ vs SSIM","rho_S_minus_SSIM"),
           ("ΔAUC vs PSNR","auc_S_minus_PSNR"), ("ΔAUC vs SSIM","auc_S_minus_SSIM")]
    point={"rho_S_minus_PSNR":summary["rho"]["S_score"]-summary["rho"]["psnr_raw"],
           "rho_S_minus_SSIM":summary["rho"]["S_score"]-summary["rho"]["ssim_raw"],
           "auc_S_minus_PSNR":summary["auc"]["S_score"]-summary["auc"]["psnr_raw"],
           "auc_S_minus_SSIM":summary["auc"]["S_score"]-summary["auc"]["ssim_raw"]}
    for i,(name,key) in enumerate(items):
        color=COLORS["PSNR"] if "PSNR" in name else COLORS["SSIM"]
        ci=diff_ci[key]; ax.plot([ci["low"],ci["high"]],[i,i],color=color,lw=2.2)
        ax.plot(point[key],i,"o",color=color,mec="white",mew=.7,ms=6)
        ax.text(ci["high"]+0.006,i,f"{point[key]:.3f} [{ci['low']:.3f}, {ci['high']:.3f}]",va="center",fontsize=6.0)
    ax.axvline(0,color="#666",ls="--",lw=.8);ax.set_yticks(range(4),[x[0] for x in items],fontsize=7)
    ax.invert_yaxis()
    ax.set_xlim(-0.02, max(diff_ci[key]["high"] for _,key in items) + 0.16)
    ax.set_xlabel("Difference (95% source-cluster bootstrap CI)",fontsize=8);ax.set_title(f"(a) Paired differences, {len(d)} images",fontsize=10,fontweight="bold",loc="left")
    ax.grid(axis="x",alpha=.2)
    ax=axes[0,1]; names=list(ablation_values); vals=list(ablation_values.values())
    ax.bar(np.arange(len(names)),vals,color=["#AAAAAA"]*6+[COLORS["S"]])
    for i,v in enumerate(vals):ax.text(i,v+0.008,f"{v:.3f}",ha="center",fontsize=7)
    ax.set_xticks(np.arange(len(names)),names,rotation=28,ha="right",fontsize=7);ax.set_ylabel("Spearman ρ with expert score",fontsize=8)
    ax.set_title(f"(b) Component ablation, {len(d)} images",fontsize=10,fontweight="bold",loc="left");ax.grid(axis="y",alpha=.2)
    ax=axes[1,0]
    methods=["S","PSNR","SSIM"]; budgets=sorted({x["budget"] for x in topk_values})
    for j,name in enumerate(methods):
        subset=[next(x for x in topk_values if x["method"]==name and x["budget"]==b) for b in budgets]
        y=[x["precision"]*100 for x in subset];ax.plot(np.array(budgets)*100,y,"o-",color=COLORS[name],label=name,lw=1.8,ms=5)
        label_offset={"S":2.2,"PSNR":1.1,"SSIM":-1.9}[name]
        for bx,by in zip(np.array(budgets)*100,y):ax.text(bx,by+label_offset,f"{by:.1f}",ha="center",fontsize=6.5)
    ax.axhline(float(d.low_expert.mean())*100,color="#777",ls="--",lw=.8);ax.set_xticks(np.array(budgets)*100,[f"{int(b*100)}%" for b in budgets],fontsize=8)
    ax.set_ylabel("Low-quartile hit rate (%)",fontsize=8);ax.set_xlabel("Review budget",fontsize=8)
    ax.set_title("(c) Low-quartile hit rate at review budgets",fontsize=10,fontweight="bold",loc="left");ax.legend(frameon=False,fontsize=7);ax.grid(alpha=.2)
    ax=axes[1,1]; labels=[x["bin"] for x in confidence]; vals=[x["rho"] for x in confidence]; ns=[x["n"] for x in confidence]
    ax.bar(np.arange(len(labels)),vals,color=["#C49A91","#86A2BD","#9CB19F"][:len(labels)])
    for i,(v,n) in enumerate(zip(vals,ns)):ax.text(i,v+0.012,f"{v:.3f}\n(n={n})",ha="center",fontsize=7)
    ax.set_xticks(np.arange(len(labels)),labels,fontsize=8);ax.set_ylabel("Spearman ρ",fontsize=8);ax.set_ylim(0,max(vals)+0.12)
    ax.set_title("(d) Classifier-confidence strata",fontsize=10,fontweight="bold",loc="left");ax.grid(axis="y",alpha=.2)
    fig.tight_layout(pad=1.2,h_pad=2.2,w_pad=1.6,rect=[0,0.04,1,1])
    fig.text(0.003,0.005,"Figure 17. Bootstrap comparisons and review-budget prioritization.",fontsize=10,fontweight="bold",color="#34404a")
    fig.savefig(RUN/"paper_figure17.png",dpi=100,facecolor="white")
    plt.close(fig)


def main():
    raw_full = pd.read_csv(RUN/"best_2160.csv",encoding="utf-8-sig")
    raw_360 = pd.read_csv(RUN/"best_360.csv",encoding="utf-8-sig")
    raw_100 = pd.read_csv(RUN/"best_100.csv",encoding="utf-8-sig")
    for name,raw,expected in [("2160",raw_full,2160),("360",raw_360,360),("100",raw_100,100)]:
        if len(raw)!=expected:
            raise RuntimeError(f"{name} evaluation row count mismatch: {len(raw)} != {expected}")
        if "error" in raw and raw.error.fillna("").astype(str).str.len().gt(0).any():
            bad=raw.loc[raw.error.fillna("").astype(str).str.len().gt(0),"image_id"].astype(str).tolist()[:10]
            raise RuntimeError(f"{name} contains failed rows, for example: {bad}")
    full=merge_run(RUN/"best_2160.csv",FULL_METRICS)
    d360=merge_run(RUN/"best_360.csv",S360_METRICS)
    d100=merge_run(RUN/"best_100.csv",FULL_METRICS)
    full=add_source(full).dropna(subset=["S_score","expert_composite","psnr_raw","ssim_raw"])
    d360=add_source(d360).dropna(subset=["S_score","expert_composite","psnr_raw","ssim_raw"])
    if len(full)!=2158:raise RuntimeError(f"Expected 2,158 valid full-set scores and two invalid ROI cases; found {len(full)} valid rows")
    if len(d360)!=360:raise RuntimeError(f"Quality-stratified set incomplete: {len(d360)} valid rows")
    if len(d100)!=100 or d100[["C_class","F_feature","N_neighborhood","S_score"]].isna().any().any():
        raise RuntimeError(f"100-case diagnostic set incomplete or contains missing scores: {len(d100)} valid rows")
    for frame_name,frame in [("2160",full),("360",d360),("100",d100)]:
        for column in ["C_class","F_feature","N_neighborhood","S_score"]:
            if not frame[column].between(0,1).all():
                raise RuntimeError(f"{frame_name} has out-of-range values in {column}")

    stats={"classifier_checkpoint":"models/classifier/ConvNeXtV2_Tiny_Full_92.94pct_state_dict.pth",
           "classifier_accuracy":0.9293563579277865,"bootstrap_replicates":NBOOT,"bootstrap_seed":20261216,
           "n_full_valid":len(full),"n_full_sources":int(full._source.nunique()),"n_360_valid":len(d360),"n_360_sources":int(d360._source.nunique())}
    cache_path=RUN/"bootstrap_statistics_cache.pkl"
    cached=None
    if cache_path.exists():
        try:
            with cache_path.open("rb") as f:cached=pickle.load(f)
            if cached.get("n_full")!=len(full) or cached.get("n_360")!=len(d360):cached=None
        except Exception:cached=None
    if cached is None:
        rho_full,cifull,_=cluster_bootstrap_correlations(full,["S_score","psnr_raw","ssim_raw"])
        rho_360,ci360,_=cluster_bootstrap_correlations(d360,["S_score","psnr_raw","ssim_raw"])
    else:
        rho_full,cifull=cached["rho_full"],cached["ci_full"]
        rho_360,ci360=cached["rho_360"],cached["ci_360"]
    stats["rho"]={"full":rho_full,"360":rho_360,"ci_full":cifull,"ci_360":ci360}
    full["high_expert"] = full.expert_composite >= full.expert_composite.quantile(.75)
    full["low_expert"] = full.expert_composite <= full.expert_composite.quantile(.25)
    both=full.high_expert|full.low_expert
    auc_full={col:auc_rank(full.loc[both,col],full.loc[both,"high_expert"]) for col in ["S_score","psnr_raw","ssim_raw"]}
    d360["high_expert"] = d360.expert_composite >= d360.expert_composite.quantile(.75)
    d360["low_expert"] = d360.expert_composite <= d360.expert_composite.quantile(.25)
    both360=d360.high_expert|d360.low_expert
    auc360={col:auc_rank(d360.loc[both360,col],d360.loc[both360,"high_expert"]) for col in ["S_score","psnr_raw","ssim_raw"]}
    q_ad=d360.tier.astype(str).isin(["A","D"])
    auc360_ad={col:auc_rank(d360.loc[q_ad,col],d360.loc[q_ad,"tier"].astype(str).eq("A"))
               for col in ["S_score","psnr_raw","ssim_raw"]}
    stats["auc_quartile"]={"full":auc_full,"360":auc360,"360_tier_A_vs_D":auc360_ad}
    diff_ci,diff_boot=bootstrap_differences(full,"high_expert",["S_score","psnr_raw","ssim_raw"])
    cache={"n_full":len(full),"n_360":len(d360),"rho_full":rho_full,"ci_full":cifull,
           "rho_360":rho_360,"ci_360":ci360,"diff_ci":diff_ci,
           "bootstrap_difference_labels":"top-versus-bottom expert quartiles"}
    with cache_path.open("wb") as f:pickle.dump(cache,f)
    stats["paired_differences_ci"]=diff_ci
    ablation_values=ablations(full);stats["ablation_spearman"]=ablation_values
    low=full.low_expert
    topk_values=budget_points(full,low)
    stats["review_budget"]=topk_values
    panel_a_path=RUN/"figure20_panel_a.csv"
    panel_b_path=RUN/"figure20_panel_b.csv"
    if panel_a_path.exists() and panel_b_path.exists():
        panel_a=pd.read_csv(panel_a_path,encoding="utf-8-sig")
        panel_b=pd.read_csv(panel_b_path,encoding="utf-8-sig")
        if len(panel_a)!=3 or len(panel_b)!=3:
            panel_a,panel_b=figure20_statistics(full)
    else:
        panel_a,panel_b=figure20_statistics(full)
    stats["figure20"]={"paired_deterioration_F_drop":panel_a.to_dict(orient="records"),
                        "low_F_queue":panel_b.to_dict(orient="records")}
    panel_a.to_csv(RUN/"figure20_panel_a.csv",index=False,encoding="utf-8-sig")
    panel_b.to_csv(RUN/"figure20_panel_b.csv",index=False,encoding="utf-8-sig")
    plot_figure20(panel_a,panel_b)
    conf=full.copy();conf["bin"]=pd.cut(conf.classifier_confidence,[0,.5,.8,1.0],labels=["<0.50","0.50–0.80",">0.80"])
    confidence=[]
    for label,group in conf.groupby("bin",observed=True):
        confidence.append({"bin":str(label),"n":len(group),"rho":float(spearmanr(group.S_score,group.expert_composite).statistic),"mean_S":float(group.S_score.mean()),"mean_expert":float(group.expert_composite.mean())})
    stats["classifier_confidence_strata"]=confidence
    stats["classwise_rho"]={str(cat):float(spearmanr(g.S_score,g.expert_composite).statistic) for cat,g in full.groupby("category")}
    stats["component_expert_correlations"] = {
        "full": correlation_matrix(full).to_dict(),
        "360": correlation_matrix(d360).to_dict(),
    }

    plot_figure14(d360,full,{
        "rho":{"360":rho_360["S_score"],"full":rho_full["S_score"],
               "360_S":rho_360["S_score"],"360_PSNR":rho_360["psnr_raw"],"360_SSIM":rho_360["ssim_raw"],
               "full_S":rho_full["S_score"],"full_PSNR":rho_full["psnr_raw"],"full_SSIM":rho_full["ssim_raw"]},
        "auc":{"360":auc360_ad["S_score"],"full":auc_full["S_score"]}})
    plot_figure15(d360,full)
    plot_figure16(d360,full,stats)
    plot_figure17(full,"high_expert",diff_ci,ablation_values,topk_values,confidence,
                  {"rho":rho_full,"auc":auc_full})
    corr_rows=[]
    for dataset, point, cis in [("full",rho_full,cifull),("360",rho_360,ci360)]:
        for metric,value in point.items():
            corr_rows.append({"dataset":dataset,"metric":metric,"n":len(full) if dataset=="full" else len(d360),
                              "rho":value,"ci_low":cis[metric][0],"ci_high":cis[metric][1]})
    pd.DataFrame(corr_rows).to_csv(RUN/"correlation_summary.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame([{"contrast":key,"point_difference":{
        "rho_S_minus_PSNR":rho_full["S_score"]-rho_full["psnr_raw"],
        "rho_S_minus_SSIM":rho_full["S_score"]-rho_full["ssim_raw"],
        "auc_S_minus_PSNR":auc_full["S_score"]-auc_full["psnr_raw"],
        "auc_S_minus_SSIM":auc_full["S_score"]-auc_full["ssim_raw"],
    }[key],"ci_low":v["low"],"ci_high":v["high"]} for key,v in diff_ci.items()]).to_csv(
        RUN/"paired_difference_bootstrap.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame([{"score":k,"spearman_rho":v} for k,v in ablation_values.items()]).to_csv(
        RUN/"component_ablation_2160.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(topk_values).to_csv(RUN/"review_budget_2160.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(confidence).to_csv(RUN/"classifier_confidence_strata.csv",index=False,encoding="utf-8-sig")
    pd.DataFrame(stats["component_expert_correlations"]["full"]).to_csv(RUN/"component_dimension_correlations_full.csv",encoding="utf-8-sig")
    pd.DataFrame(stats["component_expert_correlations"]["360"]).to_csv(RUN/"component_dimension_correlations_360.csv",encoding="utf-8-sig")
    (RUN/"paper_statistics_summary.json").write_text(json.dumps(stats,ensure_ascii=False,indent=2),encoding="utf-8")
    full.to_csv(RUN/"analysis_2160_joined.csv",index=False,encoding="utf-8-sig")
    d360.to_csv(RUN/"analysis_360_joined.csv",index=False,encoding="utf-8-sig")
    print(json.dumps(stats,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "reproduced" / "internal")
    args = parser.parse_args()
    output = args.out.resolve()
    if output == RUN.resolve() or RUN.resolve() in output.parents:
        parser.error("Choose an output directory outside the frozen results.")
    output.mkdir(parents=True, exist_ok=True)
    for filename in ("best_2160.csv", "best_360.csv", "best_100.csv",
                     "figure20_panel_a.csv", "figure20_panel_b.csv"):
        shutil.copyfile(RUN / filename, output / filename)
    RUN = output
    main()
