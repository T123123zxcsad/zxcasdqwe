# Explainability tools

This directory contains the usable C, F, N, and S evaluation pipeline. It scores existing source and reconstructed images. It does not generate images.

## Requirements

Install the full environment from the repository root and fetch the Git LFS model files before running image-based scoring:

```powershell
python -m pip install -r requirements.txt
git lfs install
git lfs pull
```

The repository includes the classifier, SegFormer, SAM, WD14, and timm model assets. Source photographs and reconstructed images are not included. Add authorized images using the layouts in `data/explainability/README.md`.

## One image pair

```powershell
python src/explainability/heritage_evaluator.py `
  --original path/to/source.jpg `
  --reconstructed path/to/reconstructed.png `
  --category Ancestral_Hall `
  --json reproduced/single_evaluation/result.json
```

`--category` must be one of the 12 directory names under `data/prompts/stable_diffusion/`. The JSON output contains C, F, N, and S together with the component diagnostics and region information.

## Internal evaluation sets

```powershell
python src/explainability/run_explainability_batches.py --set 2160 --output-csv reproduced/best_2160.csv --resume
python src/explainability/run_explainability_batches.py --set 360 --output-csv reproduced/best_360.csv --resume
python src/explainability/run_explainability_batches.py --set 100 --output-csv reproduced/best_100.csv --resume
```

The expected image locations are documented in `data/explainability/README.md`. These commands require the corresponding image folders and can take substantial time. They are not part of the frozen-table reproduction.

## Independent external regional scoring

```powershell
python src/explainability/evaluate_external.py `
  --sources path/to/external_sources `
  --reconstructions path/to/external_reconstructions `
  --out reproduced/external_scores.csv
```

The external source and reconstruction naming convention is documented in `data/explainability/README.md`. The evaluator expects 120 source photographs and six reconstruction files per source.
