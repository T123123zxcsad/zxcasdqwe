# Expert ratings

These tables contain the manual expert scores used in the paper's explainability evaluation. They include the 2,160-record internal benchmark, the 360-case quality-stratified set, and the 100-case typical-error set.

The four dimensions are type and form, component relationships, material appearance, and aesthetics. Each composite score is the arithmetic mean of these four manual ratings. All six reconstructions from a given internal source photograph were reviewed by the same architectural expert. The 360- and 100-case exports match the corresponding records in the 2,160-row master table.

For compatibility with the existing analysis tables, the `rater` column uses legacy codes. **A corresponds to Expert 1, and B corresponds to Expert 2.** The same two architectural experts assessed the independent external validation set. They each manually rated all 720 external reconstructions. The file names `expert_ratings_2160.csv`, `expert_ratings_quality_360.csv`, and `expert_ratings_diagnostic_100.csv` refer to rating records and do not imply automated scoring.

The score exports contain no local image paths. The batch runner reads the 2,160-, 360-, and 100-case inputs from `full2160/data`, `quality_360/data`, and `diagnostic_100/data`.
