# Source tables for Figures 8, 10 and 11

Run `python src/analysis/export_figure_tables.py --out reproduced/figure_tables` from the repository root. The same step runs in `reproduce_paper.py`. It reads frozen outputs; it does not train a classifier, generate an image or assign ratings.

| File | Unit and source |
| --- | --- |
| [fig08.csv](fig08.csv) | One row for each of ten classifier configurations. Accuracy, macro-F1, weighted F1 and 12 class-wise F1 scores are proportions from the [training records](../classifier_training/Classifier_Rerun_Results_2026-12-14_92.94.json). |
| [fig10.csv](fig10.csv) | One row per class, denoising strength and prompt strategy (72 rows, 30 reconstructions each). FID is a group measure. The other three columns give arithmetic means. |
| [fig11.csv](fig11.csv) | Means of the four rating dimensions and their composite for each of the same 72 groups, from the [internal ratings](../../data/explainability/expert_ratings/expert_ratings_2160.csv). |

## Reading Figure 10

For panel a use [group FID](../image_similarity/fid_true.csv). For the distributions in panels b–d use the 2,160 individual [centroid distances](../image_similarity/fid_proxy.csv) and [PSNR and SSIM records](../image_similarity/metrics_denoise.csv), not the group means. A centroid distance is a squared feature distance to the class source mean divided by the number of features. It is not a per-image FID. The computation used for panels a–b is in [figure10_inception.py](../../src/metrics/figure10_inception.py).

The export maps `per-image` and `逐图` to `baseline`, and `优化` to `optimized`. It checks every category, denoising strength, strategy and source index before joining the tables. For the 100 diagnostic cases, the [case selection table](../../data/explainability/diagnostic_100/data/selected_100.csv) contains the paired PSNR and SSIM measurements; use [best_100.csv](../latest_explainability/best_100.csv) for the current regional scores.

Across classes, mean PSNR and SSIM were higher with optimized prompts at all three strengths. Among the 36 individual class-by-strength comparisons, FID was lower in 36, mean SSIM was higher in 36, and mean PSNR was higher in 33. The three PSNR exceptions were the Chinese Pagoda class at 0.50, 0.65 and 0.75.
