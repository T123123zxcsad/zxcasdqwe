# Independent external expert-validation data

This non-image package contains the manual ratings and frozen regional and whole-image scores for the independent external validation. It covers 120 newly collected source photographs, with 10 photographs in each of 12 architectural classes, and 720 reconstructions across six prompt and denoising conditions. Expert 1 and Expert 2 each rated all 720 reconstructions on type and form, component relationships, material appearance, and aesthetics. The composite is the arithmetic mean of the four dimensions.

`task_manifest.csv`, `automatic_scores.csv`, and `external_similarity_input.csv` are coded tables. Task identifiers and output names are local pseudonyms. No image paths or provider URLs are stored in this package. `expert_1_ratings.csv` and `expert_2_ratings.csv` contain the expert records used in the paper.

`results/external_expert_validation/` stores the already completed estimates and diagnostics. The portable statistical script is `src/analysis/analyze_external_expert_ratings.py`. It reads these frozen tables and does not generate or score images.
