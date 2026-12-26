# Model assets

- classifier/ contains the ConvNeXtV2-Tiny Full classifier used for the latest
  paper explainability run and the WD14 architecture-aware tagger.
- segformer/ contains the local semantic-segmentation model used to propose
  building regions.
- sam/ contains the SAM ViT-B checkpoint used to refine accepted regions.
- wd14_tagger/ contains the local ONNX tagger checkpoint and its class/tag list.
- hf_hub_cache/ contains the timm pretrained checkpoints needed for classifier
  training and HSCE feature extraction.

SHA-256 values for the evaluation classifier and the other supplied assets are
recorded in the explainability and classifier reproduction manifests. Model
terms differ by source; see THIRD_PARTY_NOTICES.md before redistribution.
