# Expert ratings

These tables contain the manual expert scores used in the paper's explainability evaluation. They include the 2,160-record internal benchmark, the 360-case quality-stratified set, and the 100-case typical-error set.

The four dimensions are type and form, component relationships, material appearance, and aesthetics. Each composite score is the arithmetic mean of these four manual ratings. All six reconstructions from a given internal source photograph were reviewed by the same architectural expert. The 360- and 100-case exports match the corresponding records in the 2,160-row master table.

The internal `rater` codes A and B denote Expert 1 and Expert 2. This directory contains only internal ratings. The four full-length external rating series are stored separately in [external_validation](../external_validation/README.md).

The score exports contain no local image paths. The batch runner reads the 2,160-, 360-, and 100-case inputs from `full2160/data`, `quality_360/data`, and `diagnostic_100/data`.

The calibrated external rounds A–C in [calibrated_holdout.csv](../external_validation/calibrated_holdout.csv) do not identify the internal raters.
