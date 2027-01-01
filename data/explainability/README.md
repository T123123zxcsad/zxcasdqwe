# Explainability data layout

The CSV tables in this directory are the portable, non-image inputs used by the paper. Source photographs and reconstructed images are excluded from the public package. Add authorized copies using the layouts below before running image-based scoring. File and folder names are case-sensitive on Linux.

## Internal benchmark, 2,160 reconstructions

- Source photographs: `source_images/<category>/<index>.jpg`, where `<category>` is one of the 12 category names in `data/prompts/stable_diffusion/` and `<index>` is the two-digit source index used in `full2160/data/all_2160.csv`. `.jpeg` and `.png` are also accepted by the batch runner.
- Aligned reconstructions: `full2160/aligned/<image_id>.jpg`, where `<image_id>` comes from `full2160/data/all_2160.csv`, for example `F2160_0001.jpg`.
- The batch command is `python src/explainability/run_explainability_batches.py --set 2160 --output-csv reproduced/best_2160.csv --resume`.

## Quality-stratified set, 360 reconstructions

For every `image_id` in `quality_360/data/selected_360_quality.csv`, create:

```text
quality_360/cases/<image_id>/source.jpg
quality_360/cases/<image_id>/reconstructed.png
```

Run with `python src/explainability/run_explainability_batches.py --set 360 --output-csv reproduced/best_360.csv --resume`.

## Typical-error set, 100 cases

For every `case_no` in `diagnostic_100/data/selected_100.csv`, create:

```text
diagnostic_100/cases/<case_no>/source.jpg
diagnostic_100/cases/<case_no>/reconstructed.png
```

Run with `python src/explainability/run_explainability_batches.py --set 100 --output-csv reproduced/best_100.csv --resume`. The six case folders used for manuscript visual diagnostics are written to `results/latest_explainability/diagnostic_cases/` when those cases are processed.

## Independent external validation, 120 sources and 720 reconstructions

For `src/explainability/evaluate_external.py`, use this layout:

```text
<external_sources>/<category>/<source_index>.jpg
<external_reconstructions>/<category>/<source_index>_baseline_d050.png
<external_reconstructions>/<category>/<source_index>_baseline_d065.png
<external_reconstructions>/<category>/<source_index>_baseline_d075.png
<external_reconstructions>/<category>/<source_index>_optimized_d050.png
<external_reconstructions>/<category>/<source_index>_optimized_d065.png
<external_reconstructions>/<category>/<source_index>_optimized_d075.png
```

There should be 120 source photographs, with 10 per category. The evaluator checks the six reconstruction files for each source and writes the regional scores to the path supplied with `--out`. For example:

```powershell
python src/explainability/evaluate_external.py `
  --sources path/to/external_sources `
  --reconstructions path/to/external_reconstructions `
  --out reproduced/external_scores.csv
```

The `task_manifest.csv` output names are coded identifiers for the frozen analysis. They are not local paths that the evaluator can open.

## Rating tables

The internal rating tables use the legacy mapping A = Expert 1 and B = Expert 2. The four full-length external series and their agreement analysis are documented in the [external data dictionary](external_validation/README.md).

External rounds A–C refer to three sets of scores on the same 576 holdout reconstructions. Their labels are unrelated to the internal A/B rater codes.
