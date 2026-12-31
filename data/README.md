# Data placement

Source images and reconstruction images are not bundled. Add only data that may be shared under the relevant rights and use terms.

## Reconstruction prompts

`prompts/stable_diffusion/<category>/` contains the recorded baseline and optimized prompt text for the 12 building categories. Each file contains 30 indexed entries. The three denoising strengths are generation settings.

## Internal expert ratings and explainability inputs

`explainability/expert_ratings/` contains the rating-only exports for the 2,160-record master table, the 360-case quality-stratified set, and the 100-case typical-error set. The internal ratings were provided by two architectural experts. Existing CSVs retain legacy rater codes A and B, which correspond to Expert 1 and Expert 2, respectively. The four manual dimensions are type and form, component relationships, material appearance, and aesthetics. Their arithmetic mean is the composite reference.

The latest typical-error set contains 100 reconstructions from 62 source photographs. The current selected-case table and latest direct scoring output match across all 100 case numbers. Every case has an expert composite score of 5.5 or below and a complete S score of 0.72 or below. Across the 2,160-image benchmark, the PSNR and SSIM medians are 15.151 dB and 0.3676, respectively. Ninety-eight selected cases meet or exceed at least one median; F2160_1908 and F2160_0218 fall below both. The 100-case input folder name `diagnostic_100` is retained for compatibility with the scoring scripts.

`explainability/external_validation/` contains coded non-image inputs for the independent external expert-rating analysis. It has 120 new source photographs represented by 720 reconstructions. Four architectural experts each manually rated all 720 reconstructions. The four coded expert tables and the three manual review rounds on 576 holdout reconstructions are included; no local image paths, blind-code crosswalks, or provider URLs are included.

The classifier experiment expects `classifier_dataset/train` and `classifier_dataset/test`, each with one folder per class. Explainability scoring requires the source and reconstruction images described in `explainability/README.md`.

Frozen results are under `results`. `reproduce_external` checks the internal screening statistics, the external regional-score comparisons in Figure 23, and Supplementary Fig. S1 from non-image tables.
