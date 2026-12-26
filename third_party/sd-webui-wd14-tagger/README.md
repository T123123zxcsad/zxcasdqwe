# WD14 tagger integration

This is the user-provided WD14 tagger extension with the paper's
architecture-aware prompt integration. It is intended to run inside
AUTOMATIC1111 Stable Diffusion WebUI.

The extension reads its models from the repository root:

- models/wd14_tagger/model.onnx
- models/wd14_tagger/selected_tags.csv
- models/classifier/ConvNeXtV2_Tiny_Full_92.94pct_state_dict.pth

Install this folder under the WebUI extensions directory, then restart WebUI.
The extension source and model weights retain their respective third-party
terms; see the repository's THIRD_PARTY_NOTICES.md.
