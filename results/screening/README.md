# Screening results

Run `python reproduce_paper.py --out reproduced/paper` from the repository root. The `screening` subdirectory of the run contains the tables below, both figures as PNG and PDF, and a panel-alignment check. The two PNGs here are the manuscript plots. Fonts and rendering can vary by platform.

## Internal benchmark · Figure 15

![Screening results for a 216-image review budget](Figure_15.png)

[Figure 15 data](fig15.csv) · [Internal scores](../../reproduce_external/data/internal_primary_scores.csv)

Among 2,158 complete records, 548 have ratings at or below the first quartile (5.75, ties included). With a 216-image budget, the lowest F scores select 125 low-rated reconstructions (57.9%). Matching the F queue's counts in the six prompt-by-denoising conditions gives an **expected** 82.93 (38.4%) under uniform random sampling within each condition. Unrestricted random sampling gives an expected 54.85 (25.4%). These are expectations, not observed draws. The F queue thus contains about 42 more low-rated cases than the matched expectation.

For each metric, the point estimate and 95% interval are Spearman correlations with composite ratings and source-cluster percentile intervals (1,000 resamples). AUC compares the upper and lower rating quartiles. The script checks these values against the frozen published precision in `results/latest_explainability/Figure_15_values.csv`. Supplementary Fig. S1 is a separate control with a fixed budget of 36 per setting.

## Independent external validation · Figure 23

**Reading the figure:** “Expert 1” and “Expert 2” denote the human reference series. “Expert 3”, “Expert 4” and rounds A–C are supplementary comparisons. Their labels do not establish additional human reviewers. See the [rating provenance notes](../../data/explainability/external_validation/README.md).

![External comparisons and low-rated shares by rating series and review round](Figure_23.png)

[Panels a–b](fig23ab.csv) · [Panels c–d](fig23cd.csv) · [F correlations](external_rank_correlations.csv) · [Round B sensitivity](round_B_sensitivity.csv) · [Coded inputs](../../data/explainability/external_validation/)

Panels a–b compare optimized and baseline generations paired by source and denoising strength. Panels c–d use each series’ own lower rating quartile. The lowest-F 10% queue and lower quartile both use fractional membership at ties. For each panel-d comparison, the expected share is the weighted mean of within-setting low-rating rates, weighted by the queue mass in that setting. The difference is recomputed in every bootstrap replicate. Multiply proportions and gains in the CSV by 100 for percentages and percentage points, respectively.

Each full-length series covers 720 reconstructions from 120 sources. Rounds A–C cover the same 576 reconstructions from 96 of those sources. All seven estimated gains were positive; 95% intervals excluded zero for series 1 and 4 and rounds B and C.

The external screening intervals use 5,000 source-cluster bootstrap resamples stratified by the 12 architectural classes (seeds 20261219 for the full-length series, 2026123131 for the calibrated rounds). Each source contributes all six conditions. The B sensitivity check excludes only the 12 recovered entries; resampling retains the remaining rows of each source (564 total before resampling). The main B analysis uses all 576 records.
