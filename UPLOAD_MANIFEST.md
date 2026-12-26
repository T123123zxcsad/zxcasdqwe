# GitHub upload manifest

This repository contains the code, coded inputs, frozen results, and model assets required for the manuscript's evaluation analyses.

## Included

- `src/classifier/` contains the 12-class architectural classifier training and evaluation code.
- `src/explainability/` contains the C, F, N, and S explainability scoring pipeline, including region localization, feature preservation, neighborhood continuity, and external-score evaluation.
- `src/analysis/` contains the frozen-result analysis and figure reconstruction scripts.
- `src/metrics/` contains whole-image similarity metric code used by the manuscript.
- `data/explainability/` contains the coded inputs and manual ratings for the 2,160-image benchmark, the 360-image quality-stratified set, the 100-case typical-error set, and the 120-source independent external validation.
- `data/prompts/` contains the recorded baseline and optimized prompts for the 12 building categories.
- `results/` contains the latest classifier, image-similarity, explainability, automated external, and two-expert external-validation results.
- `reproduce_external/` contains CPU-based scripts that reproduce the frozen-table statistics without image generation.
- `models/` contains the local classifier, segmentation, SAM, WD14 tagger, and timm checkpoints used by the evaluation code. Large model files are tracked with Git LFS.
- `third_party/` contains the WD14 tagger integration retained for the architecture-aware tagging step.

## Excluded

- Stable Diffusion or ComfyUI image-generation workflows.
- Source photographs, reconstructed images, aligned image folders, and diagnostic case image folders.
- Local caches, logs, Python bytecode, virtual environments, and temporary outputs.

The excluded image folders are represented by `.gitkeep` placeholders where the scoring scripts expect the directory layout. Image-based scoring requires authorized local image copies.
