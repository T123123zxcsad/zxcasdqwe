# Prompt Optimization and Interpretable Review for Architectural Heritage Images
`UPLOAD_MANIFEST.md` lists the included evaluation assets and the excluded image-generation materials.

This folder contains the research code, coded inputs, frozen results, and supplementary analysis used by the current manuscript. The manuscript reports four experiments.

1. The internal benchmark contains 2,160 reconstructions from 360 source photographs. Complete C, F, N, and S scores are available for 2,158 reconstructions.
2. The quality-stratified set contains 360 reconstructions from 249 source photographs, with 90 reconstructions in each of four expert-rating tiers. It supports the development of F and N.
3. The 100-case typical-error set contains 100 reconstructions from 62 source photographs. All cases have an expert composite of 5.5 or below, and the latest diagnostic scoring gives every case an S score of 0.72 or below. The full-benchmark medians are 15.151 dB for PSNR and 0.3676 for SSIM. Ninety-eight cases meet or exceed at least one median; two fall below both.
4. The independent external validation contains 120 newly collected source photographs and 720 reconstructions. Both architectural experts manually rated all 720 reconstructions.

The expert ratings are manual. The external validation combines these ratings with the computed regional scores.

## Repository contents

- `src/classifier` contains classifier training and evaluation code.
- `src/explainability` contains C, F, N, and S scoring code.
- `src/metrics` contains whole-image metric code.
- `src/analysis` contains figure and statistical analysis code, including the external expert-rating analysis.
- `data` contains coded prompts, rating tables, and frozen evaluation inputs.
- `results` contains classifier, metric, internal explainability, external automated, and external expert-rating results.
- `models` contains model assets tracked through Git LFS. See `THIRD_PARTY_NOTICES.md` for third-party terms.
- `reproduce_external` contains CPU-based analysis of the frozen internal screening and external regional-score tables.

Source photographs and reconstruction images are not bundled. Authorized copies are needed for image-based scoring and case montages. The full image-creation pipeline is maintained separately.

## Download and run

The frozen-table reproduction uses the included score tables and does not need the model weights. To avoid downloading about 2.6 GB of Git LFS assets for this route, clone with LFS smudging disabled:

```powershell
$env:GIT_LFS_SKIP_SMUDGE = "1"
git clone https://github.com/T123123zxcsad/zxcasdqwe.git
Remove-Item Env:GIT_LFS_SKIP_SMUDGE
cd zxcasdqwe
python -m pip install -r reproduce_external/requirements.txt
python reproduce_paper.py --out reproduced/paper
```

This one-command run regenerates the frozen-table analyses, external-validation estimates, Supplementary Fig. S1, internal Figures 14–17 and 20, and Figure 23. It creates analysis tables and figures, not a Word manuscript. It was verified in a clean Python 3.13.13 virtual environment on Windows. The run does not require source or reconstruction images, model weights, or a GPU.

For image-based scoring and classifier training, download the model files after cloning. Git LFS downloads about 2.6 GB and uses the account's Git LFS bandwidth quota:

```powershell
git lfs install
git lfs pull
git lfs fsck
python -m pip install -r requirements.txt
```

Image-based C, F, N, and S scoring is documented in `src/explainability/README.md` and `data/explainability/README.md`. The image-based evaluation dependencies are listed in `requirements.txt` and target Python 3.12. Classifier training and image scoring also require the authorized image folders described in `data/README.md`.

## Research-use terms

Author-created code and research materials are available for non-commercial academic research and reproduction of the manuscript analyses under the limited terms in `RESEARCH_USE_TERMS.md`. You may download and run unmodified copies for those purposes. Modification, adaptation, redistribution, and commercial use require prior written permission. Third-party code and model files follow their own terms in `THIRD_PARTY_NOTICES.md`.

The repository is public, so GitHub users can view and fork it under GitHub's platform terms. Only the repository owner and collaborators with write access can update the original repository. The research-use terms govern the author's permission for reuse of author-created materials.

## Reproduce the frozen-table analyses

From this folder, install the lightweight analysis dependencies and run:

```powershell
python -m pip install -r reproduce_external/requirements.txt
python reproduce_external/reproduce.py --out reproduced
python reproduce_external/within_setting_control.py reproduce_external/data/internal_primary_scores.csv --out reproduced/s1
python reproduce_external/plot_within_setting.py reproduced/s1/screening_by_setting.csv --out reproduced/s1/Figure_S1
python src/analysis/analyze_external_expert_ratings.py --root . --similarity data/explainability/external_validation/external_similarity_input.csv --out reproduced/external_expert
```

The individual commands verify the internal F screening estimates, the paired regional-score contrasts for Figure 23, Supplementary Fig. S1, and the stored two-expert external-rating estimates. `reproduce_paper.py` runs those checks and rebuilds the internal paper figures in one command.

## Re-run image-based evaluations

The classifier and explainability batch scripts require the authorized image folders described in `data/README.md`. The stored results and manuscript figures were already completed. These commands are for reproducibility with the required image inputs.

```powershell
python -m pip install -r requirements.txt
python src/classifier/paper_classifier_experiments.py --mode all
python src/explainability/run_explainability_batches.py --set 2160 --output-csv reproduced/best_2160.csv --resume
python src/explainability/run_explainability_batches.py --set 360 --output-csv reproduced/best_360.csv --resume
python src/explainability/run_explainability_batches.py --set 100 --output-csv reproduced/best_100.csv --resume
```

To calculate the external regional scores from images, follow the data layout in `data/explainability/external_validation/README.md` and use `src/explainability/evaluate_external.py`.
