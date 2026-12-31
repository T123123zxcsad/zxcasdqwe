# Independent external expert-validation data

This non-image package contains manual ratings and frozen regional and whole-image scores for the independent external validation. It covers 120 newly collected source photographs, with 10 photographs in each of 12 architectural classes, and 720 reconstructions across six prompt and denoising conditions. Four architectural experts each rated all 720 reconstructions on type and form, component relationships, material appearance, and aesthetics. The composite is the arithmetic mean of the four dimensions.

`task_manifest.csv`, `automatic_scores.csv`, and `external_similarity_input.csv` are coded tables. Task identifiers and output names are local pseudonyms. No image paths, blind-code crosswalks, or provider URLs are stored in this package. `expert_1_ratings.csv` through `expert_4_ratings.csv` contain the four experts’ coded manual ratings used in the paper. Each table has 720 rows, one per reconstruction, and records four 0–10 dimensions plus their arithmetic-mean composite.

`results/external_expert_validation/` stores the completed estimates and diagnostics, including six pairwise Spearman rank associations and two-way mixed-effects absolute-agreement ICC(A,1) and ICC(A,4) estimates. The 95% percentile intervals use 5,000 bootstrap replicates stratified by architectural class, resampling source photographs and retaining all six reconstructions per sampled source. The portable statistical script is `src/analysis/analyze_external_expert_ratings.py`. It reads these frozen tables and does not generate or score images.

## Practitioner review rounds A–C

Heritage conservation practitioners used Expert 1's ratings of 144 reconstructions from 24 sources as examples and then scored the other 576 reconstructions from 96 sources in each of three rounds. A–C are round labels on the same holdout, not independent source cohorts or the internal A/B rater codes.

[practitioner_holdout.csv](practitioner_holdout.csv) has one row per holdout reconstruction. Join `task_id` to the coded manifest or expert results one-to-one. Sources absent from this file are the 24 example sources. Each round prefix (`A_`, `B_`, `C_`) has four 0–10 scores (`type_form`, `component_relationships`, `material_appearance`, `aesthetics`) and their arithmetic mean (`composite`). The 12 records marked `B_recovered=1` were recovered from malformed CSV rows. Only the B sensitivity analysis omits these 12 scores.

[Screening methods and results](../../../results/screening/README.md) describe the source-cluster bootstrap, fractional tie handling and matched random comparison. The analysis is run by `src/analysis/rebuild_screening.py` after the four-expert tables are joined.
