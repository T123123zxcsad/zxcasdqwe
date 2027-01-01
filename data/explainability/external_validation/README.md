# External validation: data dictionary and rating provenance

The external set contains 120 new source photographs (10 per architectural class) and 720 reconstructions. Each source has two prompt strategies at three denoising strengths. The evaluation tables use coded identifiers; the photographs, reconstructed images, original task mapping and evaluation decks are not included.

## How to read Figure 23

Figure 23 uses the manuscript labels to identify the files below. The scoring records and later descriptions disagree about the origin of series 3–4 and rounds A–C. These five series are retained for numerical reproducibility only and cannot serve as evidence of additional independent human reviews.

| Plot labels | Records per series | Origin and interpretation |
| --- | ---: | --- |
| Expert 1, Expert 2 | 720 | The two original human reference series, stored as `expert_1_ratings.csv` and `expert_2_ratings.csv`. |
| Expert 3, Expert 4 | 720 | Supplementary series stored as `expert_3_ratings.csv` and `expert_4_ratings.csv`. The labels are file identifiers, not verified reviewer identities. |
| Rounds A, B, C | 576 | Three calibrated rounds on the same 96-source holdout. B and C each include replacement scoring after interruptions. |

Each full-length series has four 0–10 scores per reconstruction: type and form, component relationships, material appearance, and aesthetics. Their arithmetic mean is the composite. The [six pairwise correlations and ICC estimates](../../../results/external_expert_validation/) describe agreement across the four series. They do not establish agreement among four human experts.

## Files and matching

- [task_manifest.csv](task_manifest.csv) gives coded source and task identifiers, prompt strategy and denoising strength. Use `task_id` for one-to-one joins with the rating tables and [external_similarity_input.csv](external_similarity_input.csv). In [automatic_scores.csv](automatic_scores.csv) the corresponding field is `generation_task_id`.
- [calibrated_holdout.csv](calibrated_holdout.csv) contains 576 tasks. The 24 sources outside this file supplied 144 examples with Expert 1 ratings for calibration; they are excluded from all three holdout estimates. A–C are not the internal benchmark's A/B reviewer codes.
- Each round prefix (`A_`, `B_`, `C_`) has `type_form`, `component_relationships`, `material_appearance`, `aesthetics` and `composite` columns. In B, 264 records were completed in replacement passes; in C, 288 were. In addition, 12 existing B entries recovered from concatenated rows have `B_recovered=1`. Only the B sensitivity analysis excludes those entries (564 retained).

## Reproduction

Run `python reproduce_paper.py --out reproduced/paper` from the repository root. The [rating analysis](../../../src/analysis/analyze_external_expert_ratings.py) joins the four full-length series. The [screening analysis](../../../src/analysis/rebuild_screening.py) then adds the holdout rows. The 95% intervals for screening resample source photographs within classes 5,000 times and retain all six conditions for each sampled source. These intervals quantify uncertainty from sampling source photographs. See [screening methods and results](../../../results/screening/README.md) for tie handling, the matched random comparator and the sensitivity analysis.
