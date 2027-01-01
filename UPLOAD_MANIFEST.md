# GitHub upload manifest

This repository contains code, coded inputs, frozen results, and model assets for the manuscript's evaluation analyses. It is not a complete end-to-end reproduction package: the image-generation workflow and images are excluded. See `MANUSCRIPT_COVERAGE.md` for the scope and missing inputs.

## Included

- `src/classifier/` contains the 12-class architectural classifier training and evaluation code.
- `src/explainability/` contains the C, F, N, and S explainability scoring pipeline, including region localization, feature preservation, neighborhood continuity, and external-score evaluation.
- `src/analysis/` contains the frozen-result analysis and figure reconstruction scripts.
- `src/metrics/` contains whole-image similarity metric code used by the manuscript.
- `data/explainability/` contains coded inputs and ratings for the 2,160-image benchmark, 360-image quality-stratified set, 100-case typical-error set and 120-source external set.
- `data/prompts/` contains the recorded baseline and optimized prompts for the 12 building categories.
- `results/` contains classifier, image-similarity, regional and external analyses, including agreement statistics for the four full-length series.
- [Figure tables](results/figure_tables/README.md) contains the summaries for Figures 8, 10 and 11, regenerated from the supplied records.
- [calibrated_holdout.csv](data/explainability/external_validation/calibrated_holdout.csv) contains rounds A–C on the same 576 reconstructions and the round B sensitivity flag. See the [data dictionary](data/explainability/external_validation/README.md) for the calibration split and scoring records.
- `results/screening/` contains the two statistical plots (Figures 15 and 23), source tables, matched random gains and round B sensitivity estimates.
- `reproduce_external/` contains CPU-based scripts that reproduce the frozen-table statistics without image generation.
- `models/` contains the local classifier, segmentation, SAM, WD14 tagger, and timm checkpoints used by the evaluation code. Large model files are tracked with Git LFS.
- `third_party/` contains the WD14 tagger integration retained for the architecture-aware tagging step.

## Excluded

- Stable Diffusion or ComfyUI image-generation workflows.
- Source photographs, reconstructed images, aligned image folders, and diagnostic case image folders.
- Manuscript drafts, original review decks, administrative keys, raw task identifiers and blind-code mappings.
- Local caches, logs, Python bytecode, virtual environments, and temporary outputs.

The excluded image folders are represented by `.gitkeep` placeholders where the scoring scripts expect the directory layout. Image-based scoring requires authorized local image copies.
