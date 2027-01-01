# Manuscript reproducibility coverage

This inventory refers to the manuscript “Classifier-Guided Prompt Optimization and Interpretable Review of Architectural Heritage Image Reconstructions”. It distinguishes supplied research materials from a complete end-to-end reproduction.

| Manuscript stage | Repository material | Reproduction boundary |
| --- | --- | --- |
| Classifier training and ablations (Figs. 5–8) | `src/classifier/`, `results/classifier_training/`, [Fig. 8 table](results/figure_tables/fig08.csv), checkpoint in `models/classifier/` | The ten runs can be compared from the recorded outputs. Training requires the original authorized dataset and split. The same test set was used to compare configurations and select the model. |
| WD14 tags and classifier-guided prompts (Fig. 3, Fig. 9) | Recorded prompts in `data/prompts/`; modified WD14 extension and its rules in `third_party/sd-webui-wd14-tagger/tagger/interrogator.py` | The extension includes the confidence and margin gates and architectural vocabulary, but requires its WebUI environment and configured models. The recorded prompts do not by themselves reproduce tagging from photographs. |
| Diffusion reconstruction | Recorded prompts and generation settings in the manuscript | The image-generation workflow, source photographs, and generated images are not supplied. End-to-end generation is therefore not reproducible from this repository alone. |
| Whole-image metrics and internal ratings (Figs. 10–12) | [Figure 10 and 11 tables and measurement definitions](results/figure_tables/README.md), `src/metrics/`, `results/image_similarity/` | Group summaries can be rebuilt from frozen tables. Image-level recalculation and the Fig. 12 examples require image pairs. |
| Regional scores and diagnostic examples (Figs. 13–22) | `src/explainability/`, coded tables and `results/latest_explainability/` | Frozen-table analysis can be rerun as described in README. Image-based scores and example montages require the original image pairs. |
| External validation and screening (Fig. 23, Fig. S1) | `reproduce_external/`, `src/analysis/`, [coded ratings and provenance](data/explainability/external_validation/README.md) | The scripts reproduce statistics from existing records. The rating series include model assessments and cannot be interpreted as seven independent human reviews. |

The internal 360-image quality-stratified set was used to develop F and N and overlaps the 2,158-case internal evaluation. The external baseline and optimized generations used different seeds. The repository cannot eliminate these study-design limitations.

The score code and recorded prompts support the analyses described above; they do not establish historical authenticity. Exact reproduction can depend on package versions, model assets, image inputs, and platform. Consult `THIRD_PARTY_NOTICES.md` for third-party terms.
