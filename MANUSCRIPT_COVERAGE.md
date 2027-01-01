# Manuscript reproducibility coverage

This inventory refers to the manuscript “Classifier-Guided Prompt Optimization and Interpretable Review of Architectural Heritage Image Reconstructions”. It distinguishes supplied research materials from a complete end-to-end reproduction.

| Manuscript stage | Repository material | Reproduction boundary |
| --- | --- | --- |
| Classifier training and ablations (Figs. 5–8) | `src/classifier/`, `results/classifier_training/`, classifier checkpoint in `models/classifier/` | Training and testing require the original authorized image dataset and its exact split; photographs are not included. |
| WD14 tags and classifier-guided prompts (Fig. 3, Fig. 9) | Recorded prompts in `data/prompts/`; modified WD14 extension and its rules in `third_party/sd-webui-wd14-tagger/tagger/interrogator.py` | The extension includes the confidence and margin gates and architectural vocabulary, but requires its WebUI environment and configured models. The recorded prompts do not by themselves reproduce tagging from photographs. |
| Diffusion reconstruction | Recorded prompts and generation settings in the manuscript | The image-generation workflow, source photographs, and generated images are not supplied. End-to-end generation is therefore not reproducible from this repository alone. |
| Whole-image metrics (Fig. 10) | `src/metrics/`, `results/image_similarity/` | Recalculation from images requires the authorized source and reconstruction images and the relevant dependencies. |
| Regional scores and diagnostic examples (Figs. 13–22) | `src/explainability/`, coded tables and `results/latest_explainability/` | Frozen-table analysis can be rerun as described in README. Image-based scores and example montages require the original image pairs. |
| External validation and screening (Fig. 23, Fig. S1) | `reproduce_external/`, `src/analysis/`, coded ratings and score tables | The included analyses operate on frozen tables, not independently collected images or newly generated ratings. |

The internal 360-image quality-stratified set was used to develop F and N and overlaps the 2,158-case internal evaluation. The external baseline and optimized generations used different seeds. The repository cannot eliminate these study-design limitations.

The score code and recorded prompts support the analyses described above; they do not establish historical authenticity. Exact reproduction can depend on package versions, model assets, image inputs, and platform. Consult `THIRD_PARTY_NOTICES.md` for third-party terms.
