# Classifier-Guided Architectural Heritage Image Reconstruction and Review
`UPLOAD_MANIFEST.md` lists the included evaluation assets and the excluded image-generation materials.

See [manuscript reproducibility coverage](MANUSCRIPT_COVERAGE.md) for the connection between manuscript stages, repository files, and missing inputs. This repository does not contain the complete image-generation workflow or the source and reconstructed images; it supports frozen-table analyses and image-based evaluation when authorized images are supplied.

This folder contains the research code, coded inputs, frozen results, and supplementary analysis used by the current manuscript. The manuscript reports four experiments.

1. The internal benchmark contains 2,160 reconstructions from 360 source photographs. Complete C, F, N, and S scores are available for 2,158 reconstructions.
2. The quality-stratified set contains 360 reconstructions from 249 source photographs, with 90 reconstructions in each of four expert-rating tiers. It supports the development of F and N.
3. The 100-case typical-error set contains 100 reconstructions from 62 source photographs. All cases have an expert composite of 5.5 or below, and the latest diagnostic scoring gives every case an S score of 0.72 or below. The full-benchmark medians are 15.151 dB for PSNR and 0.3676 for SSIM. Ninety-eight cases meet or exceed at least one median; two fall below both.
4. The independent external validation contains 120 newly collected source photographs and 720 reconstructions. Four architectural experts each manually rated all 720 reconstructions.

Heritage conservation practitioners also reviewed the same 576 holdout reconstructions in three rounds (A–C), after 144 examples from 24 sources were set aside for scale familiarization. The four expert records and three practitioner rounds are manual assessments. The scores support prioritization for human inspection.

[Screening results and figures](results/screening/README.md) · [External data dictionary](data/explainability/external_validation/README.md) · [Upload manifest](UPLOAD_MANIFEST.md)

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

This command rebuilds the table-based analyses, Figures 14–19, Figure 23 and Supplementary Fig. S1. It does not need photographs, model weights or a GPU. The following paths are relative to the output directory.

| Output | Analysis |
| --- | --- |
| `internal_figures/` | Figure 14 (F agreement) and Figures 16–19 (dimensions, rating patterns, review budgets and screening). The frozen inputs named `figure20_panel_*.csv` correspond to the current Fig. 19. |
| `screening/` | Figures 15 and 23, matched and simple random expectations, external gains, rank correlations and round B sensitivity. |
| `automated/` | Internal F checks and the paired regional contrasts for Fig. 23a–b. |
| `external_expert/` | Four-expert estimates, pairwise associations and absolute-agreement ICCs. |
| `s1/` | Supplementary Fig. S1: 36 reconstructions per setting. |

Figure 13 is a workflow diagram containing image examples. The photo examples and case montages are not included. The verified manuscript plots for Figures 15 and 23 are in [results/screening](results/screening/).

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

## Run individual checks

To run selected checks separately after installing the analysis dependencies:

```powershell
python -m pip install -r reproduce_external/requirements.txt
python reproduce_external/reproduce.py --out reproduced/automated
python reproduce_external/within_setting_control.py reproduce_external/data/internal_primary_scores.csv --out reproduced/s1
python reproduce_external/plot_within_setting.py reproduced/s1/screening_by_setting.csv --out reproduced/s1/Figure_S1
python src/analysis/analyze_external_expert_ratings.py --root . --similarity data/explainability/external_validation/external_similarity_input.csv --out reproduced/external_expert
```

The commands above cover the automated contrasts, S1 and four-expert analysis only. Use the one-command run for the complete figures, the practitioner rounds and the matched random comparisons.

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
