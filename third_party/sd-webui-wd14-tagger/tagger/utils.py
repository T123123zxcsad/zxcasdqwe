import os
from pathlib import Path
from typing import List, Dict

from modules import shared, scripts

from tagger.preset import Preset

from tagger.interrogator import (
    Interrogator,
    WaifuDiffusionInterrogator,
    ArchStyleCNNInterrogator,
    CombinedWD14ArchInterrogator,
)

# ============================================================
# Path configuration
# ============================================================

# WD14 model directory
PROJECT_ROOT = Path(__file__).resolve().parents[3]
LOCAL_MODEL_DIR = PROJECT_ROOT / "models" / "wd14_tagger"

# Building-classifier model directory
ARCH_MODEL_DIR = PROJECT_ROOT / "models" / "classifier"

# ============================================================
# Presets and model registry
# ============================================================

preset = Preset(
    Path(
        scripts.basedir(),
        "presets"
    )
)

interrogators: Dict[str, Interrogator] = {}

# ============================================================
# Refresh model registry
# ============================================================

def refresh_interrogators() -> List[str]:
    global interrogators

    interrogators = {}

    # --------------------------------------------------------
    # WD14 models
    # --------------------------------------------------------

    interrogators["wd14-convnextv2-v2"] = WaifuDiffusionInterrogator(
        name="wd14-convnextv2-v2",
        model_path="model.onnx",
        tags_path="selected_tags.csv",
        repo_id="SmilingWolf/wd-v1-4-convnextv2-tagger-v2",
        revision="v2.0",
    )

    interrogators["wd14-vit-v2"] = WaifuDiffusionInterrogator(
        name="wd14-vit-v2",
        model_path="model.onnx",
        tags_path="selected_tags.csv",
        repo_id="SmilingWolf/wd-v1-4-vit-tagger-v2",
        revision="v2.0",
    )

    interrogators["wd14-convnext-v2"] = WaifuDiffusionInterrogator(
        name="wd14-convnext-v2",
        model_path="model.onnx",
        tags_path="selected_tags.csv",
        repo_id="SmilingWolf/wd-v1-4-convnext-tagger-v2",
        revision="v2.0",
    )

    interrogators["wd14-swinv2-v2"] = WaifuDiffusionInterrogator(
        name="wd14-swinv2-v2",
        model_path="model.onnx",
        tags_path="selected_tags.csv",
        repo_id="SmilingWolf/wd-v1-4-swinv2-tagger-v2",
        revision="v2.0",
    )

    interrogators["wd14-vit"] = WaifuDiffusionInterrogator(
        name="wd14-vit",
        model_path="model.onnx",
        tags_path="selected_tags.csv",
        repo_id="SmilingWolf/wd-v1-4-vit-tagger",
    )

    interrogators["wd14-convnext"] = WaifuDiffusionInterrogator(
        name="wd14-convnext",
        model_path="model.onnx",
        tags_path="selected_tags.csv",
        repo_id="SmilingWolf/wd-v1-4-convnext-tagger",
    )

    # --------------------------------------------------------
    # Architectural-style CNN
    # --------------------------------------------------------

    # Use the latest paper classifier checkpoint validated on the held-out test set.
    # The older final_model_state_dict.pth was damaged and could fail silently.
    model_path = ARCH_MODEL_DIR / "ConvNeXtV2_Tiny_Full_92.94pct_state_dict.pth"

    # Class names and order must match the training code.
    class_names = [
        "Ancestral_Hall",
        "Arch_Bridge",
        "Beijing_Courtyard_House",
        "Chinese_Pagoda",
        "Chinese_Palace",
        "Chinese_Pavilion",
        "Fujian_Hakka_Tulou",
        "Guangxi_Ganlan_Style_Stilt_Houses",
        "Memorial_Archway",
        "Shanxi_Cave_Dwellings",
        "Traditional_Opera_Stage",
        "Yunnan_one_seal_Courtyard_Houses",
    ]

    if model_path.exists():
        print()
        print("[WD14] Registering the architectural classifier:")
        print(f"  Model path: {model_path}")
        print(f"  Number of classes: {len(class_names)}")

        interrogators["arch_style_cnn"] = ArchStyleCNNInterrogator(
            model_path=model_path,
            class_names=class_names,
            backbone="convnextv2_tiny",
            name=f"ArchStyle_CNN_{len(class_names)}classes",
        )
    else:
        print()
        print("[WD14] ERROR: classifier checkpoint not found:")
        print(f"  {model_path}")

    # --------------------------------------------------------
    # Combined model
    # --------------------------------------------------------

    if (
        "wd14-convnext-v2" in interrogators
        and "arch_style_cnn" in interrogators
    ):
        interrogators["convnext+arch_style"] = (
            CombinedWD14ArchInterrogator(
                name="convnext+arch_style",
                primary_name="wd14-convnext-v2",
                style_name="arch_style_cnn",
            )
        )

        print(
            "[WD14] Combined interrogator registered: "
            "convnext+arch_style"
        )
    else:
        print(
            "[WD14] Skipping combined interrogator "
            "(WD14 or CNN model is unavailable)"
        )

    return sorted(interrogators.keys())

# ============================================================
# String utilities
# ============================================================

def split_str(value: str, separator=",") -> List[str]:
    return [
        item.strip()
        for item in value.split(separator)
        if item.strip()
    ]