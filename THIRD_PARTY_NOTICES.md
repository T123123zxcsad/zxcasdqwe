# Third-party notices

## WD14 tagger extension

The extension was copied from a user-provided working tree. Its upstream
remote is the Akegarasu sd-webui-wd14-tagger repository and its
local Git commit was 711ba0afb4b5d7aaca4a3439db1cd883f16c1433.
The supplied working tree contained local modifications in tagger/interrogator.py,
tagger/ui.py, and tagger/utils.py. These customizations were retained, translated
to English, and pointed to repository-local model files. Git metadata, IDE files,
and Python bytecode caches were not copied.

The upstream README describes its code as public domain except for borrowed
parts such as dbimutils.py. Preserve upstream attribution and verify the terms
for borrowed files before redistribution.

## Model files

The repository includes ConvNeXtV2-Tiny classifier weights, WD14 ONNX weights,
SegFormer weights, SAM weights, and pretrained timm checkpoints. These assets
come from separate projects. Their terms may differ from the code licenses.
Review the original model-card and checkpoint terms before public
redistribution. No project license has been added.

## Repository reuse

No project-level license is supplied for the manuscript code or the assembled data package. Public visibility of the repository does not grant permission to redistribute these materials. Reuse should follow the author's permission and the separate terms of each third-party code and model asset.
