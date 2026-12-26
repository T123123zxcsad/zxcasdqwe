# -*- coding: utf-8 -*-

import os

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_DATASETS_OFFLINE"] = "1"

import json
import re
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("HF_HUB_CACHE", str(PROJECT_ROOT / "models" / "hf_hub_cache"))
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
import timm
import torch
import torch.nn.functional as F

from PIL import Image
from torchvision import transforms
from transformers import (
    AutoImageProcessor,
    AutoModelForSemanticSegmentation,
)

# ============================================================
# Configuration
# ============================================================

@dataclass
class Config:

    # --------------------------------------------------------
    # Classifier
    # --------------------------------------------------------

    model_path: Path = Path(
        str(Path(__file__).resolve().parents[2] / "models" / "classifier" / "ConvNeXtV2_Tiny_Full_92.94pct_state_dict.pth")
    )

    backbone_name: str = "convnextv2_tiny"

    device_mode: str = "auto"

    class_names: Tuple[str, ...] = (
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
    )

    # None enables automatic selection.
    target_layer_name: Optional[str] = None

    # For formal evaluations, specify the manually verified class.
    # Example: "Fujian_Hakka_Tulou"
    #
    # If None, use the source image's top-1 class.
    original_class_name: Optional[str] = None

    # --------------------------------------------------------
    # Images
    # --------------------------------------------------------

    original_image_path: Path = Path(
        str(Path(__file__).resolve().parents[2] / "data" / "examples" / "source.jpg")
    )

    repaired_image_path: Path = Path(
        str(Path(__file__).resolve().parents[2] / "data" / "examples" / "reconstruction.png")
    )

    output_dir: Path = Path(
        str(Path(__file__).resolve().parents[2] / "results" / "single_evaluation")
    )

    # --------------------------------------------------------
    # Building semantic segmentation
    # --------------------------------------------------------

    segmentation_model_path: Path = Path(
        str(Path(__file__).resolve().parents[2] / "models" / "segformer")
    )

    # auto: 
    #   Automatic building segmentation
    #
    # manual: 
    #   Use a fixed, manually defined ROI
    #
    # auto_then_manual: 
    #   Fall back to the manual ROI if automatic segmentation fails
    building_roi_mode: str = "auto"

    building_segmentation_threshold: float = 0.30
    building_min_probability: float = 0.20

    building_morphology_kernel_size: int = 5
    building_morphology_close_iterations: int = 2
    building_morphology_open_iterations: int = 1

    building_min_component_ratio: float = 0.002

    # 0 disables the limit on the number of connected building regions.
    max_building_components: int = 0

    bottom_exclusion_ratio: float = 0.03

    min_building_area_ratio: float = 0.005
    max_building_area_ratio: float = 0.95

    # --------------------------------------------------------
    # SAM ROI refinement
    # --------------------------------------------------------
    # auto: SegFormer coarse ROI -> SAM box-prompt refinement
    # segformer: only the original SegFormer ROI
    roi_backend: str = "sam"
    sam_checkpoint: str = str(Path(__file__).resolve().parents[2] / "models" / "sam" / "sam_vit_b_01ec64.pth")
    sam_model_type: str = "vit_b"
    sam_box_expand: float = 0.08
    sam_score_threshold: float = 0.75
    sam_min_area_ratio: float = 0.005
    sam_max_area_ratio: float = 0.95
    sam_max_relative_area_change: float = 0.25

    # Classifier test-time augmentation (horizontal flip + softmax average)
    classifier_tta: bool = True
    # Segmentation test-time augmentation (horizontal flip, probability average)
    building_seg_tta: bool = True

    fallback_building_polygon: Tuple[Tuple[float, float], ...] = (
        (0.00, 0.15),
        (1.00, 0.15),
        (1.00, 0.86),
        (0.00, 0.86),
    )

    # --------------------------------------------------------
    # ECC alignment (improved)
    # --------------------------------------------------------

    # ecc_affine: ROI mask, image pyramid, phase-correlation initialization, Euclidean-to-affine refinement, and two passes
    # resize_only: resize only
    # none: no alignment
    alignment_mode: str = "ecc_affine"

    alignment_number_of_iterations: int = 500
    alignment_termination_eps: float = 1e-7
    alignment_gaussian_kernel: int = 5
    alignment_use_edges: bool = True
    alignment_use_clahe: bool = True

    # Building ROI mask and context expansion
    alignment_use_roi_mask: bool = True
    alignment_roi_expand_ratio: float = 0.12
    alignment_mask_min_pixels: int = 100

    # Image pyramid and initialization
    alignment_use_pyramid: bool = True
    alignment_pyramid_scales: Tuple[float, ...] = (0.25, 0.50, 1.00)
    alignment_phase_init: bool = True
    alignment_phase_min_response: float = 0.05
    alignment_gauss_filt_size: int = 5

    # Pass two excludes major changes so that a full-building replacement does not bias the transform.
    alignment_two_pass: bool = True
    alignment_change_exclusion_dilate: int = 15
    alignment_two_pass_min_mask_ratio: float = 0.10

    # Diagnostics and reliability
    alignment_min_correlation: float = 0.70
    alignment_max_chamfer_increase_ratio: float = 1.05
    alignment_min_correlation_for_chamfer_pass: float = 0.85

    # False: continue with the resized or phase-initialized result if ECC fails.
    alignment_fail_is_error: bool = False

    alignment_max_translation_ratio: float = 0.15
    alignment_max_rotation_degree: float = 10.0
    alignment_min_scale: float = 0.85
    alignment_max_scale: float = 1.15

    # --------------------------------------------------------
    # Changed regions
    # --------------------------------------------------------

    diff_threshold: float = 24.0
    morphology_kernel_size: int = 3
    min_change_area_pixels: int = 64

    # --------------------------------------------------------
    # Composite-score weights
    # --------------------------------------------------------

    # Weights of the three metrics in the composite score
    class_preservation_weight: float = 0.30
    feature_preservation_weight: float = 0.45
    neighbor_continuity_weight: float = 0.25

    # Internal weights for building-category preservation
    #
    # S_class =
    #     0.30 * S_CAM
    #     + 0.70 * P_theta(x_hat, c_0)
    #
    # S_CAM: 
    #   Mean Grad-CAM response inside the building ROI
    #
    # P_theta(x_hat, c_0): 
    #   Probability that the reconstruction belongs to the source building class
    class_cam_weight: float = 0.30
    class_probability_weight: float = 0.70

    heatmap_weight: float = 0.40

CONFIG = Config()

# ============================================================
# Preprocessing
# ============================================================

PREPROCESS = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225],
    ),
])

# ============================================================
# Core utilities
# ============================================================

def normalize_class_name(name: Any) -> str:
    return re.sub(
        r"[^a-z0-9]+",
        "_",
        str(name).lower().strip(),
    ).strip("_")

def find_class_index(
    class_names: Tuple[str, ...],
    value: Any,
) -> int:

    if isinstance(value, int):
        if 0 <= value < len(class_names):
            return int(value)

        raise ValueError(f"Class index is out of range: {value}")

    text = str(value).strip()

    if text.isdigit():
        return find_class_index(
            class_names,
            int(text),
        )

    normalized = normalize_class_name(text)

    for index, name in enumerate(class_names):
        if normalize_class_name(name) == normalized:
            return index

    raise ValueError(
        f"Class not found: {text}\n"
        f"Available classes: {class_names}"
    )

def safe_float(value: Any) -> Optional[float]:
    if value is None:
        return None

    array = np.asarray(value, dtype=np.float32)

    if array.size == 0:
        return None

    result = float(array.mean())

    if not np.isfinite(result):
        return None

    return result

def choose_device(mode: str) -> torch.device:
    mode = str(mode).lower().strip()

    if mode == "cpu":
        return torch.device("cpu")

    if mode == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested, but it is unavailable."
            )

        return torch.device("cuda")

    if mode != "auto":
        raise ValueError(
            "device_mode must be auto, cpu, or cuda."
        )

    return torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

def read_rgb_image(path: Path) -> np.ndarray:
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Image not found: {path}"
        )

    print(f"[Image] Reading image: {path}")

    try:
        with Image.open(path) as image:
            return np.asarray(
                image.convert("RGB"),
                dtype=np.uint8,
            ).copy()

    except Exception as error:
        print(f"[Image] PIL failed to read the image: {error}")

    image_bgr = cv2.imread(
        str(path),
        cv2.IMREAD_COLOR,
    )

    if image_bgr is None:
        raise RuntimeError(
            f"Unable to read image: {path}"
        )

    return cv2.cvtColor(
        image_bgr,
        cv2.COLOR_BGR2RGB,
    )

def ensure_rgb_uint8(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image)

    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(
            f"Image must have shape H×W×3; received: {image.shape}"
        )

    image = np.nan_to_num(
        image,
        nan=0.0,
        posinf=255.0,
        neginf=0.0,
    )

    return np.clip(
        image,
        0,
        255,
    ).astype(np.uint8)

def save_rgb_image(
    path: Path,
    image_rgb: np.ndarray,
) -> Path:

    path = Path(path)
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    Image.fromarray(
        ensure_rgb_uint8(image_rgb),
        mode="RGB",
    ).save(str(path))

    print(f"[Image] Saved successfully: {path}")

    return path

def save_gray_image(
    path: Path,
    image: np.ndarray,
) -> Path:

    path = Path(path)
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    image = np.nan_to_num(
        image,
        nan=0.0,
        posinf=255.0,
        neginf=0.0,
    )

    image = np.clip(
        image,
        0,
        255,
    ).astype(np.uint8)

    Image.fromarray(
        image,
        mode="L",
    ).save(str(path))

    print(f"[Image] Saved successfully: {path}")

    return path

# ============================================================
# ECC alignment
# ============================================================

def resize_to_reference(
    image_rgb: np.ndarray,
    reference_rgb: np.ndarray,
) -> np.ndarray:

    height, width = reference_rgb.shape[:2]

    if image_rgb.shape[:2] == (height, width):
        return image_rgb.copy()

    print(
        "[Alignment] Resizing reconstruction: "
        f"{image_rgb.shape[1]}x{image_rgb.shape[0]} -> "
        f"{width}x{height}"
    )

    return cv2.resize(
        image_rgb,
        (width, height),
        interpolation=cv2.INTER_AREA,
    )


def _odd_kernel(value: int) -> int:
    value = max(1, int(value))
    return value if value % 2 == 1 else value + 1


def _resize_alignment_array(
    array: np.ndarray,
    scale: float,
    interpolation: int,
) -> np.ndarray:
    if abs(scale - 1.0) < 1e-8:
        return array.copy()
    height, width = array.shape[:2]
    new_width = max(8, int(round(width * scale)))
    new_height = max(8, int(round(height * scale)))
    return cv2.resize(
        array,
        (new_width, new_height),
        interpolation=interpolation,
    )


def _build_alignment_mask(
    roi_mask: Optional[np.ndarray],
    image_shape: Tuple[int, int],
    config: Config,
) -> np.ndarray:
    """Return a uint8 0/255 mask: building ROI expanded into its context."""
    height, width = image_shape[:2]
    full = np.full((height, width), 255, dtype=np.uint8)

    if (
        roi_mask is None
        or not config.alignment_use_roi_mask
    ):
        return full

    mask = np.asarray(roi_mask, dtype=np.float32)
    if mask.shape[:2] != (height, width):
        mask = cv2.resize(
            mask,
            (width, height),
            interpolation=cv2.INTER_NEAREST,
        )

    binary = (mask > 0.5).astype(np.uint8)
    if int(binary.sum()) < config.alignment_mask_min_pixels:
        return full

    min_side = min(height, width)
    radius = max(
        3,
        int(round(float(config.alignment_roi_expand_ratio) * min_side)),
    )
    kernel_size = _odd_kernel(radius * 2 + 1)
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (kernel_size, kernel_size),
    )
    expanded = cv2.dilate(binary, kernel, iterations=1)
    return (expanded * 255).astype(np.uint8)


def _gray_for_alignment(
    image_rgb: np.ndarray,
    mask: np.ndarray,
    config: Config,
) -> np.ndarray:
    """CLAHE + gradient/edge + Gaussian; background is zeroed by mask."""
    image_rgb = ensure_rgb_uint8(image_rgb)
    gray = cv2.cvtColor(
        image_rgb,
        cv2.COLOR_RGB2GRAY,
    ).astype(np.float32)

    gray = cv2.GaussianBlur(gray, (3, 3), 0)

    if config.alignment_use_clahe:
        clahe = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(8, 8),
        )
        gray = clahe.apply(
            np.clip(gray, 0, 255).astype(np.uint8)
        ).astype(np.float32)

    gray = gray / 255.0

    if config.alignment_use_edges:
        grad_x = cv2.Sobel(
            gray,
            cv2.CV_32F,
            1,
            0,
            ksize=3,
        )
        grad_y = cv2.Sobel(
            gray,
            cv2.CV_32F,
            0,
            1,
            ksize=3,
        )
        magnitude = cv2.magnitude(grad_x, grad_y)
        high = float(np.percentile(magnitude, 99.0))
        if high > 1e-8:
            magnitude = magnitude / high
        gray = np.clip(magnitude, 0.0, 1.0)

    kernel_size = _odd_kernel(config.alignment_gaussian_kernel)
    if kernel_size > 1:
        gray = cv2.GaussianBlur(
            gray,
            (kernel_size, kernel_size),
            0,
        )

    if mask is not None:
        gray = gray * (mask > 0).astype(np.float32)

    return np.ascontiguousarray(gray.astype(np.float32))


def _phase_correlation_init(
    template_gray: np.ndarray,
    input_gray: np.ndarray,
    mask: np.ndarray,
    config: Config,
) -> Tuple[np.ndarray, float, Dict[str, float]]:
    """Coarse translation initialization. Returns full-scale 2x3 warp."""
    identity = np.eye(2, 3, dtype=np.float32)
    info = {
        "phase_response": 0.0,
        "phase_shift_x": 0.0,
        "phase_shift_y": 0.0,
    }

    valid = mask > 0
    if int(valid.sum()) < max(50, config.alignment_mask_min_pixels):
        return identity, 0.0, info

    height, width = template_gray.shape[:2]
    window = cv2.createHanningWindow(
        (width, height),
        cv2.CV_32F,
    )

    try:
        (dx, dy), response = cv2.phaseCorrelate(
            template_gray * window,
            input_gray * window,
        )
    except cv2.error:
        return identity, 0.0, info

    response = float(response)
    info.update({
        "phase_response": response,
        "phase_shift_x": float(dx),
        "phase_shift_y": float(dy),
    })

    if response < float(config.alignment_phase_min_response):
        return identity, response, info

    max_shift_x = width * config.alignment_max_translation_ratio
    max_shift_y = height * config.alignment_max_translation_ratio
    if abs(dx) > max_shift_x or abs(dy) > max_shift_y:
        return identity, response, info

    # phaseCorrelate returns the shift of input relative to template;
    # the warp that maps input back to template needs the negative shift.
    warp = np.array(
        [[1.0, 0.0, -dx], [0.0, 1.0, -dy]],
        dtype=np.float32,
    )
    return warp, response, info


def _scale_warp_translation(
    warp: np.ndarray,
    scale: float,
) -> np.ndarray:
    out = np.asarray(warp, dtype=np.float32).copy()
    out[0, 2] *= scale
    out[1, 2] *= scale
    return out


def _unscale_warp_translation(
    warp: np.ndarray,
    scale: float,
) -> np.ndarray:
    out = np.asarray(warp, dtype=np.float32).copy()
    out[0, 2] /= max(scale, 1e-8)
    out[1, 2] /= max(scale, 1e-8)
    return out


def warp_image_affine(
    image_rgb: np.ndarray,
    warp_matrix: np.ndarray,
    output_size: Tuple[int, int],
) -> np.ndarray:
    width, height = output_size
    aligned = cv2.warpAffine(
        image_rgb,
        np.asarray(warp_matrix, dtype=np.float32),
        (width, height),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REFLECT101,
    )
    return ensure_rgb_uint8(aligned)


def _find_ecc(
    template_gray: np.ndarray,
    input_gray: np.ndarray,
    mask: np.ndarray,
    init_warp: np.ndarray,
    motion_type: int,
    config: Config,
) -> Tuple[np.ndarray, float]:
    criteria = (
        cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
        int(config.alignment_number_of_iterations),
        float(config.alignment_termination_eps),
    )
    warp = np.asarray(init_warp, dtype=np.float32).copy()
    correlation, warp = cv2.findTransformECC(
        templateImage=template_gray,
        inputImage=input_gray,
        warpMatrix=warp,
        motionType=motion_type,
        criteria=criteria,
        inputMask=mask,
        gaussFiltSize=_odd_kernel(config.alignment_gauss_filt_size),
    )
    return warp.astype(np.float32), float(correlation)


def _edge_chamfer(
    original_gray: np.ndarray,
    aligned_gray: np.ndarray,
    mask: np.ndarray,
) -> float:
    """Symmetric edge Chamfer distance (lower is better)."""
    e1 = cv2.Canny(original_gray, 50, 150)
    e2 = cv2.Canny(aligned_gray, 50, 150)

    valid = mask > 0
    e1 = np.where(valid, e1, 0).astype(np.uint8)
    e2 = np.where(valid, e2, 0).astype(np.uint8)

    if int(e1.sum()) < 20 or int(e2.sum()) < 20:
        return float("nan")

    d1 = cv2.distanceTransform(
        (1 - (e1 > 0).astype(np.uint8)).astype(np.uint8),
        cv2.DIST_L2,
        3,
    )
    d2 = cv2.distanceTransform(
        (1 - (e2 > 0).astype(np.uint8)).astype(np.uint8),
        cv2.DIST_L2,
        3,
    )

    # e1/e2 are 0/255; select both positive and >0.
    v1 = e1 > 0
    v2 = e2 > 0
    return float(
        0.5 * (
            float(d1[v2].mean()) if np.any(v2) else 0.0
        )
        + 0.5 * (
            float(d2[v1].mean()) if np.any(v1) else 0.0
        )
    )


def _change_exclusion_mask(
    original_rgb: np.ndarray,
    aligned_rgb: np.ndarray,
    base_mask: np.ndarray,
    config: Config,
) -> np.ndarray:
    """Mask out changed pixels so the second ECC pass uses stable context."""
    original_lab = cv2.cvtColor(
        original_rgb,
        cv2.COLOR_RGB2LAB,
    ).astype(np.float32)
    aligned_lab = cv2.cvtColor(
        aligned_rgb,
        cv2.COLOR_RGB2LAB,
    ).astype(np.float32)
    diff = np.linalg.norm(original_lab - aligned_lab, axis=2)
    changed = (diff > float(config.diff_threshold)).astype(np.uint8)

    dilate = max(3, int(config.alignment_change_exclusion_dilate))
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (_odd_kernel(dilate), _odd_kernel(dilate)),
    )
    changed = cv2.dilate(changed, kernel, iterations=1)
    return (base_mask > 0) & (changed == 0)


def parse_affine_transform(
    warp_matrix: np.ndarray,
    image_shape: Tuple[int, int],
) -> Dict[str, float]:

    height, width = image_shape[:2]

    a = float(warp_matrix[0, 0])
    b = float(warp_matrix[0, 1])
    tx = float(warp_matrix[0, 2])

    c = float(warp_matrix[1, 0])
    d = float(warp_matrix[1, 1])
    ty = float(warp_matrix[1, 2])

    scale_x = float(np.sqrt(a * a + b * b))
    scale_y = float(np.sqrt(c * c + d * d))
    rotation = float(np.degrees(np.arctan2(b, a)))

    return {
        "matrix_00": a,
        "matrix_01": b,
        "matrix_02": tx,
        "matrix_10": c,
        "matrix_11": d,
        "matrix_12": ty,
        "scale_x": scale_x,
        "scale_y": scale_y,
        "rotation_degree": rotation,
        "translation_x_pixels": tx,
        "translation_y_pixels": ty,
        "translation_ratio_x": abs(tx) / max(1.0, width),
        "translation_ratio_y": abs(ty) / max(1.0, height),
    }


def check_affine_transform(
    info: Dict[str, float],
    config: Config,
) -> Tuple[bool, str]:

    translation = max(
        info["translation_ratio_x"],
        info["translation_ratio_y"],
    )
    if translation > config.alignment_max_translation_ratio:
        return False, f"Translation ratio is too large: {translation:.4f}"

    rotation = abs(info["rotation_degree"])
    if rotation > config.alignment_max_rotation_degree:
        return False, f"Rotation angle is too large: {rotation:.4f}°"

    if not (
        config.alignment_min_scale
        <= info["scale_x"]
        <= config.alignment_max_scale
    ):
        return False, f"Invalid horizontal scale: {info['scale_x']:.4f}"

    if not (
        config.alignment_min_scale
        <= info["scale_y"]
        <= config.alignment_max_scale
    ):
        return False, f"Invalid vertical scale: {info['scale_y']:.4f}"

    return True, "Affine transform parameters are valid."


def align_repaired_image(
    original_rgb: np.ndarray,
    repaired_rgb: np.ndarray,
    config: Config,
    roi_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:

    original_rgb = ensure_rgb_uint8(original_rgb)
    repaired_rgb = ensure_rgb_uint8(repaired_rgb)
    height, width = original_rgb.shape[:2]

    mode = str(config.alignment_mode).lower().strip()
    if mode not in ("ecc_affine", "resize_only", "none"):
        raise ValueError(
            "alignment_mode must be ecc_affine, resize_only, or none"
        )

    if mode == "none":
        resized = resize_to_reference(repaired_rgb, original_rgb)
        return resized, {
            "alignment_mode": "none",
            "alignment_success": False,
            "alignment_reliable": False,
            "ecc_correlation": None,
            "message": "No spatial alignment was performed.",
        }

    resized_repaired = resize_to_reference(repaired_rgb, original_rgb)
    if mode == "resize_only":
        return resized_repaired, {
            "alignment_mode": "resize_only",
            "alignment_success": False,
            "alignment_reliable": False,
            "ecc_correlation": None,
            "message": "Only image resizing was performed.",
        }

    base_mask = _build_alignment_mask(roi_mask, (height, width), config)
    use_mask = base_mask if config.alignment_use_roi_mask else np.full(
        (height, width), 255, dtype=np.uint8
    )
    if int((use_mask > 0).sum()) < config.alignment_mask_min_pixels:
        use_mask = np.full((height, width), 255, dtype=np.uint8)

    original_gray_u8 = cv2.cvtColor(original_rgb, cv2.COLOR_RGB2GRAY)
    resized_gray_u8 = cv2.cvtColor(resized_repaired, cv2.COLOR_RGB2GRAY)
    chamfer_before = _edge_chamfer(
        original_gray_u8,
        resized_gray_u8,
        use_mask,
    )

    template_gray = _gray_for_alignment(original_rgb, use_mask, config)
    input_gray = _gray_for_alignment(resized_repaired, use_mask, config)

    warp = np.eye(2, 3, dtype=np.float32)
    phase_response = 0.0
    phase_info: Dict[str, float] = {}
    if config.alignment_phase_init:
        warp, phase_response, phase_info = _phase_correlation_init(
            template_gray,
            input_gray,
            use_mask,
            config,
        )

    scales = (
        tuple(config.alignment_pyramid_scales)
        if config.alignment_use_pyramid
        else (1.0,)
    )
    scales = tuple(sorted({float(s) for s in scales if 0 < float(s) <= 1.0}))
    if not scales:
        scales = (1.0,)

    last_error = ""
    last_corr = 0.0
    for level, scale in enumerate(scales):
        t = _resize_alignment_array(template_gray, scale, cv2.INTER_AREA)
        i = _resize_alignment_array(input_gray, scale, cv2.INTER_AREA)
        m = _resize_alignment_array(use_mask, scale, cv2.INTER_NEAREST)
        warp_scaled = _scale_warp_translation(warp, scale)

        try:
            if level == len(scales) - 1 and len(scales) > 1:
                warp_scaled, _ = _find_ecc(
                    t, i, m, warp_scaled,
                    cv2.MOTION_EUCLIDEAN, config,
                )
            warp_scaled, last_corr = _find_ecc(
                t, i, m, warp_scaled,
                cv2.MOTION_AFFINE, config,
            )
            warp = _unscale_warp_translation(warp_scaled, scale)
        except cv2.error as error:
            last_error = str(error)
            break

    aligned = warp_image_affine(
        resized_repaired,
        warp,
        (width, height),
    )
    chamfer_after = _edge_chamfer(
        original_gray_u8,
        cv2.cvtColor(aligned, cv2.COLOR_RGB2GRAY),
        use_mask,
    )

    # Second pass: exclude clearly changed pixels, keep stable context.
    two_pass_applied = False
    if config.alignment_two_pass:
        stable = _change_exclusion_mask(
            original_rgb,
            aligned,
            use_mask,
            config,
        )
        stable_ratio = float(stable.sum()) / max(1.0, float((use_mask > 0).sum()))
        if stable_ratio >= config.alignment_two_pass_min_mask_ratio:
            try:
                t = _gray_for_alignment(
                    original_rgb,
                    (stable.astype(np.uint8) * 255),
                    config,
                )
                i = _gray_for_alignment(
                    resized_repaired,
                    (stable.astype(np.uint8) * 255),
                    config,
                )
                warp2, corr2 = _find_ecc(
                    t, i, (stable.astype(np.uint8) * 255),
                    warp,
                    cv2.MOTION_AFFINE,
                    config,
                )
                aligned2 = warp_image_affine(
                    resized_repaired,
                    warp2,
                    (width, height),
                )
                chamfer2 = _edge_chamfer(
                    original_gray_u8,
                    cv2.cvtColor(aligned2, cv2.COLOR_RGB2GRAY),
                    use_mask,
                )
                old_score = (
                    -chamfer_after
                    if np.isfinite(chamfer_after)
                    else -1e9
                )
                new_score = (
                    -chamfer2
                    if np.isfinite(chamfer2)
                    else -1e9
                )
                if new_score >= old_score:
                    warp = warp2
                    aligned = aligned2
                    chamfer_after = chamfer2
                    last_corr = corr2
                    two_pass_applied = True
            except cv2.error:
                pass

    transform_info = parse_affine_transform(warp, original_rgb.shape)
    transform_valid, transform_message = check_affine_transform(
        transform_info,
        config,
    )

    # If ECC makes edge alignment worse and the correlation is not high,
    # do not force the warp; fall back to the resized reconstruction.
    used_fallback = False
    ecc_corr_raw = float(last_corr)
    chamfer_limit = (
        config.alignment_max_chamfer_increase_ratio
        if last_corr >= config.alignment_min_correlation_for_chamfer_pass
        else 1.02
    )
    if (
        np.isfinite(chamfer_before)
        and np.isfinite(chamfer_after)
        and chamfer_after > chamfer_before * chamfer_limit
        and last_corr < config.alignment_min_correlation_for_chamfer_pass
    ):
        aligned = resized_repaired
        warp = np.eye(2, 3, dtype=np.float32)
        chamfer_after = chamfer_before
        last_corr = 0.0
        transform_info = parse_affine_transform(warp, original_rgb.shape)
        transform_valid, transform_message = True, "Falling back to resized input"
        used_fallback = True
        print(
            "[Alignment][Warning] ECC increased the edge Chamfer distance; "
            "Falling back to resizing; the worse alignment will not be used for scoring."
        )

    # Recompute the final correlation on the full-resolution, valid mask.
    try:
        final_template = _gray_for_alignment(original_rgb, use_mask, config)
        final_input = _gray_for_alignment(aligned, use_mask, config)
        # Correlation at the current warp is not directly returned by ECC;
        # use the last ECC value if available, else 0.0.
        correlation = float(last_corr)
        if correlation <= 0:
            correlation = float(phase_response)
        a = final_template[use_mask > 0]
        b = final_input[use_mask > 0]
        if correlation <= 0 and a.size > 10 and a.std() > 1e-8 and b.std() > 1e-8:
            correlation = float(np.corrcoef(a, b)[0, 1])
    except Exception:
        correlation = 0.0

    correlation_valid = correlation >= config.alignment_min_correlation
    chamfer_ok = True
    if np.isfinite(chamfer_before) and np.isfinite(chamfer_after):
        chamfer_ok = (
            chamfer_after
            <= chamfer_before * chamfer_limit
            or correlation >= config.alignment_min_correlation_for_chamfer_pass
        )

    alignment_reliable = bool(
        transform_valid and correlation_valid and chamfer_ok
    )

    info: Dict[str, Any] = {
        "alignment_mode": "resize_fallback" if used_fallback else "ecc_affine_pyramid",
        "alignment_success": bool(not used_fallback),
        "alignment_reliable": bool(alignment_reliable and not used_fallback),
        "used_fallback": bool(used_fallback),
        "ecc_correlation": correlation if not used_fallback else 0.0,
        "ecc_correlation_raw": ecc_corr_raw,
        "transform_valid": bool(transform_valid),
        "transform_message": transform_message,
        "correlation_valid": bool(correlation_valid and not used_fallback),
        "chamfer_ok": bool(chamfer_ok),
        "chamfer_before": chamfer_before,
        "chamfer_after": chamfer_after,
        "phase_response": phase_response,
        "phase_shift_x": phase_info.get("phase_shift_x", 0.0),
        "phase_shift_y": phase_info.get("phase_shift_y", 0.0),
        "pyramid_levels": list(scales),
        "two_pass_applied": bool(two_pass_applied),
        "mask_pixels": int((use_mask > 0).sum()),
        "mask_ratio": float((use_mask > 0).mean()),
        "warp_matrix": warp.astype(np.float64).tolist(),
        **transform_info,
    }

    if last_error:
        info["alignment_mode"] = "resize_fallback"
        info["alignment_success"] = False
        info["alignment_reliable"] = False
        info["message"] = f"ECC pyramid alignment failed: {last_error}"
        print(f"[Alignment][Warning] {info['message']}")
        if config.alignment_fail_is_error:
            raise RuntimeError(info["message"])
        return resized_repaired, info

    if used_fallback:
        info["message"] = "ECC did not improve edge alignment; falling back to the resized input."
        return resized_repaired, info

    if not alignment_reliable:
        print(
            "[Alignment][Warning] "
            f"ECC correlation={correlation:.4f}; Chamfer "
            f"{chamfer_before:.3f}->{chamfer_after:.3f}; "
            "The result will still be used and marked alignment_reliable=False."
        )

    return aligned, info


# ============================================================
# Classifier
# ============================================================

def load_checkpoint(path: Path) -> Any:
    try:
        return torch.load(
            str(path),
            map_location="cpu",
            weights_only=False,
        )

    except TypeError:
        return torch.load(
            str(path),
            map_location="cpu",
        )

def extract_state_dict(
    checkpoint: Any,
) -> Dict[str, Any]:

    if not isinstance(checkpoint, dict):
        raise RuntimeError(
            f"Invalid checkpoint format: {type(checkpoint)}"
        )

    for key in (
        "state_dict",
        "model_state_dict",
        "model",
        "net",
        "network",
    ):
        value = checkpoint.get(key)

        if isinstance(value, dict):
            checkpoint = value
            break

    result = {}

    for key, value in checkpoint.items():
        name = str(key)

        for prefix in (
            "module.",
            "model.",
        ):
            if name.startswith(prefix):
                name = name[len(prefix):]

        result[name] = value

    return result

def load_classification_model(
    config: Config,
    device: torch.device,
) -> torch.nn.Module:

    if not config.model_path.exists():
        raise FileNotFoundError(
            f"Classifier weights not found: {config.model_path}"
        )

    model = timm.create_model(
        config.backbone_name,
        pretrained=False,
        num_classes=len(config.class_names),
    )

    state_dict = extract_state_dict(
        load_checkpoint(config.model_path)
    )

    result = model.load_state_dict(
        state_dict,
        strict=False,
    )

    if result.missing_keys or result.unexpected_keys:
        raise RuntimeError(
            "Classifier weights do not match the network architecture.\n"
            f"missing_keys: {result.missing_keys[:10]}\n"
            f"unexpected_keys: {result.unexpected_keys[:10]}"
        )

    model = model.to(device)
    model.eval()

    print("[Model] Classifier loaded successfully")

    return model

def extract_logits(output: Any) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output

    if isinstance(output, (tuple, list)):
        if not output:
            raise RuntimeError("The model output is empty.")

        return extract_logits(output[0])

    if isinstance(output, dict):
        if "logits" in output:
            return extract_logits(output["logits"])

        if not output:
            raise RuntimeError("The model output dictionary is empty.")

        return extract_logits(
            next(iter(output.values()))
        )

    raise RuntimeError(
        f"Unsupported model output type: {type(output)}"
    )

def to_nchw(
    feature: Any,
) -> Optional[torch.Tensor]:

    if not isinstance(feature, torch.Tensor):
        return None

    if feature.ndim != 4:
        return None

    # NCHW
    if (
        feature.shape[1] > feature.shape[2]
        and feature.shape[1] > feature.shape[3]
    ):
        return feature

    # NHWC
    if (
        feature.shape[3] > feature.shape[1]
        and feature.shape[3] > feature.shape[2]
    ):
        return feature.permute(
            0,
            3,
            1,
            2,
        ).contiguous()

    return feature

def extract_spatial_feature(
    output: Any,
) -> Optional[torch.Tensor]:

    if isinstance(output, torch.Tensor):
        return to_nchw(output)

    if isinstance(output, (tuple, list)):
        for item in output:
            result = extract_spatial_feature(item)

            if result is not None:
                return result

    if isinstance(output, dict):
        for item in output.values():
            result = extract_spatial_feature(item)

            if result is not None:
                return result

    return None

def find_target_layer(
    model: torch.nn.Module,
    config: Config,
) -> str:

    modules = dict(
        model.named_modules()
    )

    if config.target_layer_name is not None:
        if config.target_layer_name not in modules:
            raise ValueError(
                f"Target layer not found: "
                f"{config.target_layer_name}"
            )

        return config.target_layer_name

    preferred = (
        "stages.3.blocks.2",
        "stages.3.blocks.1",
        "stages.3.blocks.0",
        "stages.3",
        "stage4.4",
        "norm4",
    )

    for name in preferred:
        if name in modules:
            print(
                f"[Model] Automatically using target layer: {name}"
            )

            return name

    candidates = []
    handles = []

    order = {
        name: index
        for index, name in enumerate(modules)
    }

    def make_hook(name):
        def hook(module, inputs, output):

            feature = extract_spatial_feature(
                output
            )

            if feature is None:
                return

            _, _, height, width = feature.shape

            if height <= 1 or width <= 1:
                return

            score = order[name]

            if "stages.3" in name:
                score += 10000
            elif "stages.2" in name:
                score += 8000
            elif "stages.1" in name:
                score += 6000

            candidates.append(
                (score, name, tuple(feature.shape))
            )

        return hook

    for name, module in modules.items():
        if not name:
            continue

        has_child = any(
            child.startswith(name + ".")
            for child in modules
        )

        if not has_child:
            handles.append(
                module.register_forward_hook(
                    make_hook(name)
                )
            )

    device = next(
        model.parameters()
    ).device

    with torch.no_grad():
        model(
            torch.zeros(
                1,
                3,
                224,
                224,
                device=device,
            )
        )

    for handle in handles:
        handle.remove()

    if not candidates:
        raise RuntimeError(
            "No spatial feature layer was found."
        )

    _, name, shape = max(
        candidates,
        key=lambda item: item[0],
    )

    print(
        f"[Model] Automatically selected target layer: {name}; "
        f"output shape: {shape}"
    )

    return name

# ============================================================
# Grad-CAM
# ============================================================

class GradCAM:

    def __init__(
        self,
        model: torch.nn.Module,
        layer_name: str,
    ):

        self.model = model
        self.activations = None
        self.gradients = None

        modules = dict(
            model.named_modules()
        )

        if layer_name not in modules:
            raise ValueError(
                f"Target layer not found: {layer_name}"
            )

        target_layer = modules[layer_name]

        def forward_hook(module, inputs, output):
            feature = extract_spatial_feature(
                output
            )

            if feature is None:
                raise RuntimeError(
                    "The target layer has no four-dimensional spatial features."
                )

            self.activations = feature

        def backward_hook(
            module,
            grad_input,
            grad_output,
        ):
            if grad_output and grad_output[0] is not None:
                self.gradients = to_nchw(
                    grad_output[0]
                )

        self.forward_handle = (
            target_layer.register_forward_hook(
                forward_hook
            )
        )

        self.backward_handle = (
            target_layer.register_full_backward_hook(
                backward_hook
            )
        )

    def close(self):
        if self.forward_handle is not None:
            self.forward_handle.remove()
            self.forward_handle = None

        if self.backward_handle is not None:
            self.backward_handle.remove()
            self.backward_handle = None

    def generate(
        self,
        input_tensor: torch.Tensor,
        class_index: Optional[int] = None,
    ) -> Tuple[np.ndarray, int, float]:

        self.model.eval()
        self.model.zero_grad(
            set_to_none=True
        )

        self.activations = None
        self.gradients = None

        with torch.enable_grad():
            output = self.model(input_tensor)
            logits = extract_logits(output)
            probabilities = F.softmax(
                logits,
                dim=1,
            )

            if class_index is None:
                class_index = int(
                    torch.argmax(
                        probabilities[0]
                    ).item()
                )

            logits[0, class_index].backward()

        if self.activations is None:
            raise RuntimeError(
                "No Grad-CAM activation was captured."
            )

        if self.gradients is None:
            raise RuntimeError(
                "No Grad-CAM gradient was captured."
            )

        activations = self.activations[0]
        gradients = self.gradients[0]

        weights = gradients.mean(
            dim=(1, 2),
            keepdim=True,
        )

        heatmap = (
            weights * activations
        ).sum(dim=0)

        heatmap = F.relu(
            heatmap
        ).detach().cpu().numpy()

        minimum = float(heatmap.min())
        maximum = float(heatmap.max())

        if maximum - minimum > 1e-8:
            heatmap = (
                heatmap - minimum
            ) / (
                maximum - minimum
            )
        else:
            heatmap.fill(0.0)

        probability = float(
            probabilities[
                0,
                class_index,
            ].detach().cpu().item()
        )

        return (
            heatmap.astype(np.float32),
            int(class_index),
            probability,
        )

# ============================================================
# Building ROI
# ============================================================

class BuildingROIDetector:

    BUILDING_KEYWORDS = (
        "building",
        "edifice",
        "house",
        "tower",
        "temple",
        "church",
        "palace",
        "castle",
        "fort",
        "monument",
        "architecture",
        "wall",
        "skyscraper",
    )

    def __init__(
        self,
        config: Config,
        device: torch.device,
    ):

        self.config = config
        self.device = device

        model_dir = (
            Path(
                config.segmentation_model_path
            )
            .expanduser()
            .resolve()
        )

        self.validate_local_model_dir(
            model_dir
        )

        self.model_info = self.read_model_info(
            model_dir
        )

        self.processor = (
            AutoImageProcessor.from_pretrained(
                str(model_dir),
                local_files_only=True,
            )
        )

        self.model = (
            AutoModelForSemanticSegmentation
            .from_pretrained(
                str(model_dir),
                local_files_only=True,
            )
        )

        self.model = self.model.to(device)
        self.model.eval()

        self.building_class_ids = (
            self.find_building_class_ids()
        )

        if not self.building_class_ids:
            raise RuntimeError(
                "No building-related labels were found in the segmentation model."
                f"id2label={self.model.config.id2label}"
            )

        print(
            "[ROI] Building class labels: ",
            self.building_class_ids,
        )

    @staticmethod
    def validate_local_model_dir(
        model_dir: Path,
    ):

        if not model_dir.exists():
            raise FileNotFoundError(
                f"Segmentation-model directory not found: {model_dir}"
            )

        if not model_dir.is_dir():
            raise NotADirectoryError(
                f"Segmentation-model path is not a directory: {model_dir}"
            )

        if not (model_dir / "config.json").exists():
            raise FileNotFoundError(
                "The segmentation model is missing config.json."
            )

        weight_files = (
            "model.safetensors",
            "pytorch_model.bin",
            "tf_model.h5",
        )

        if not any(
            (model_dir / name).exists()
            for name in weight_files
        ):
            raise FileNotFoundError(
                "No weights were found in the segmentation-model directory."
            )

    @staticmethod
    def read_model_info(
        model_dir: Path,
    ) -> Dict[str, Any]:

        path = model_dir / "config.json"

        try:
            with open(
                path,
                "r",
                encoding="utf-8",
            ) as file:
                config = json.load(file)

        except Exception as error:
            return {
                "error": str(error),
                "_path": str(path),
            }

        return {
            "name_or_path": config.get(
                "_name_or_path",
                config.get(
                    "name_or_path",
                    "unknown",
                ),
            ),
            "architectures": config.get(
                "architectures",
                "unknown",
            ),
            "model_type": config.get(
                "model_type",
                "unknown",
            ),
            "id2label": config.get(
                "id2label",
                {},
            ),
            "_path": str(path),
        }

    def find_building_class_ids(
        self,
    ) -> Dict[int, str]:

        result = {}

        for class_id, label in (
            self.model.config.id2label or {}
        ).items():

            text = str(label).lower().strip()

            if any(
                keyword in text
                for keyword in self.BUILDING_KEYWORDS
            ):
                result[int(class_id)] = str(label)

        return result

    @staticmethod
    def remove_small_components(
        mask: np.ndarray,
        min_area: int,
    ) -> np.ndarray:

        binary = (
            mask > 0.5
        ).astype(np.uint8)

        count, labels, stats, _ = (
            cv2.connectedComponentsWithStats(
                binary,
                connectivity=8,
            )
        )

        output = np.zeros_like(binary)

        for label_id in range(1, count):
            area = int(
                stats[
                    label_id,
                    cv2.CC_STAT_AREA,
                ]
            )

            if area >= min_area:
                output[
                    labels == label_id
                ] = 1

        return output.astype(np.float32)

    @staticmethod
    def keep_largest_components(
        mask: np.ndarray,
        max_components: int,
    ) -> np.ndarray:

        if max_components <= 0:
            return (
                mask > 0.5
            ).astype(np.float32)

        binary = (
            mask > 0.5
        ).astype(np.uint8)

        count, labels, stats, _ = (
            cv2.connectedComponentsWithStats(
                binary,
                connectivity=8,
            )
        )

        if count <= 1:
            return binary.astype(np.float32)

        components = []

        for label_id in range(1, count):
            area = int(
                stats[
                    label_id,
                    cv2.CC_STAT_AREA,
                ]
            )

            components.append(
                (area, label_id)
            )

        components.sort(reverse=True)

        output = np.zeros_like(binary)

        for _, label_id in components[
            :max_components
        ]:
            output[
                labels == label_id
            ] = 1

        return output.astype(np.float32)

    def detect(
        self,
        image_rgb: np.ndarray,
    ) -> Tuple[np.ndarray, float]:

        image_rgb = ensure_rgb_uint8(
            image_rgb
        )

        height, width = image_rgb.shape[:2]

        inputs = self.processor(
            images=Image.fromarray(image_rgb),
            return_tensors="pt",
        )

        inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
            if isinstance(value, torch.Tensor)
        }

        with torch.no_grad():
            outputs = self.model(**inputs)
            if bool(getattr(self.config, "building_seg_tta", True)):
                flip_inputs = {}
                for key, value in inputs.items():
                    if key == "pixel_values":
                        flip_inputs[key] = torch.flip(value, dims=[3])
                    else:
                        flip_inputs[key] = value
                outputs_flip = self.model(**flip_inputs)
                logits = 0.5 * (
                    outputs.logits
                    + torch.flip(outputs_flip.logits, dims=[3])
                )
            else:
                logits = outputs.logits

        logits = F.interpolate(
            logits,
            size=(height, width),
            mode="bilinear",
            align_corners=False,
        )

        probabilities = torch.softmax(
            logits,
            dim=1,
        )

        building_maps = []

        for class_id in self.building_class_ids:
            building_maps.append(
                probabilities[0, class_id]
            )

        building_probability = (
            torch.stack(
                building_maps,
                dim=0,
            )
            .amax(dim=0)
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32)
        )

        threshold = max(
            float(
                self.config
                .building_segmentation_threshold
            ),
            float(
                self.config
                .building_min_probability
            ),
        )

        mask = (
            building_probability >= threshold
        ).astype(np.uint8)

        kernel_size = max(
            3,
            int(
                self.config
                .building_morphology_kernel_size
            ),
        )

        if kernel_size % 2 == 0:
            kernel_size += 1

        kernel = np.ones(
            (kernel_size, kernel_size),
            dtype=np.uint8,
        )

        close_iterations = max(
            0,
            int(
                self.config
                .building_morphology_close_iterations
            ),
        )

        open_iterations = max(
            0,
            int(
                self.config
                .building_morphology_open_iterations
            ),
        )

        if close_iterations > 0:
            mask = cv2.morphologyEx(
                mask,
                cv2.MORPH_CLOSE,
                kernel,
                iterations=close_iterations,
            )

        if open_iterations > 0:
            mask = cv2.morphologyEx(
                mask,
                cv2.MORPH_OPEN,
                kernel,
                iterations=open_iterations,
            )

        bottom = int(
            self.config.bottom_exclusion_ratio
            * height
        )

        if bottom > 0:
            mask[
                max(0, height - bottom):,
                :,
            ] = 0

        min_area = max(
            64,
            int(
                height
                * width
                * float(
                    self.config
                    .building_min_component_ratio
                )
            ),
        )

        mask = self.remove_small_components(
            mask.astype(np.float32),
            min_area,
        )

        mask = self.keep_largest_components(
            mask,
            int(
                self.config
                .max_building_components
            ),
        )

        valid = mask > 0.5

        if np.any(valid):
            confidence = float(
                building_probability[valid].mean()
            )
        else:
            confidence = 0.0

        return (
            mask.astype(np.float32),
            confidence,
        )

def create_manual_building_roi(
    height: int,
    width: int,
    polygon_ratio: Tuple[
        Tuple[float, float],
        ...,
    ],
) -> np.ndarray:

    points = []

    for x_ratio, y_ratio in polygon_ratio:
        x = int(
            round(
                np.clip(
                    x_ratio,
                    0.0,
                    1.0,
                )
                * (width - 1)
            )
        )

        y = int(
            round(
                np.clip(
                    y_ratio,
                    0.0,
                    1.0,
                )
                * (height - 1)
            )
        )

        points.append([x, y])

    mask = np.zeros(
        (height, width),
        dtype=np.uint8,
    )

    cv2.fillPoly(
        mask,
        [
            np.asarray(
                points,
                dtype=np.int32,
            )
        ],
        1,
    )

    return mask.astype(np.float32)

# ============================================================
# Changed regions
# ============================================================

def create_repair_mask(
    original_rgb: np.ndarray,
    repaired_rgb: np.ndarray,
    building_roi: np.ndarray,
    threshold: float,
    kernel_size: int,
    min_change_area: int,
) -> np.ndarray:

    original_lab = cv2.cvtColor(
        original_rgb,
        cv2.COLOR_RGB2LAB,
    ).astype(np.float32)

    repaired_lab = cv2.cvtColor(
        repaired_rgb,
        cv2.COLOR_RGB2LAB,
    ).astype(np.float32)

    delta = np.sqrt(
        (
            original_lab[:, :, 0]
            - repaired_lab[:, :, 0]
        ) ** 2
        + (
            original_lab[:, :, 1]
            - repaired_lab[:, :, 1]
        ) ** 2
        + (
            original_lab[:, :, 2]
            - repaired_lab[:, :, 2]
        ) ** 2
    )

    mask = (
        delta > threshold
    ).astype(np.uint8)

    kernel_size = max(
        1,
        int(kernel_size),
    )

    if kernel_size % 2 == 0:
        kernel_size += 1

    kernel = np.ones(
        (kernel_size, kernel_size),
        dtype=np.uint8,
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        kernel,
        iterations=1,
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=1,
    )

    mask = (
        mask.astype(np.float32)
        * (building_roi > 0.5)
        .astype(np.float32)
    )

    count, labels, stats, _ = (
        cv2.connectedComponentsWithStats(
            (mask > 0.5).astype(np.uint8),
            connectivity=8,
        )
    )

    if min_change_area > 0 and count > 1:
        output = np.zeros_like(
            mask,
            dtype=np.float32,
        )

        for label_id in range(1, count):
            area = int(
                stats[
                    label_id,
                    cv2.CC_STAT_AREA,
                ]
            )

            if area >= min_change_area:
                output[
                    labels == label_id
                ] = 1.0

        mask = output

    return mask.astype(np.float32)

def create_boundary_mask(
    mask: np.ndarray,
    kernel_size: int = 3,
) -> np.ndarray:

    binary = (
        mask > 0.5
    ).astype(np.uint8)

    kernel_size = max(
        1,
        int(kernel_size),
    )

    if kernel_size % 2 == 0:
        kernel_size += 1

    kernel = np.ones(
        (kernel_size, kernel_size),
        dtype=np.uint8,
    )

    boundary = cv2.morphologyEx(
        binary,
        cv2.MORPH_GRADIENT,
        kernel,
    )

    return boundary.astype(np.float32)


def feature_part_worst_score(
    similarity_map: np.ndarray,
    valid_mask: np.ndarray,
    grid: int = 3,
    min_pixels: int = 2,
) -> float:
    """Worst local block inside the changed building area.

    The global mean can hide a wrong door, bracket or eave.  A coarse spatial
    grid is deliberately used here: it needs no semantic segmentation and is
    therefore a conservative, reproducible first step.
    """
    if similarity_map is None or valid_mask is None:
        return float("nan")

    h, w = similarity_map.shape
    valid = valid_mask.astype(bool)
    if int(valid.sum()) < max(1, min_pixels):
        return float("nan")

    values = []
    ys = np.linspace(0, h, grid + 1).astype(int)
    xs = np.linspace(0, w, grid + 1).astype(int)

    for i in range(grid):
        for j in range(grid):
            cell = valid[ys[i]:ys[i + 1], xs[j]:xs[j + 1]]
            if int(cell.sum()) >= min_pixels:
                patch = similarity_map[ys[i]:ys[i + 1], xs[j]:xs[j + 1]][cell]
                if patch.size:
                    values.append(float(patch.mean()))

    if not values:
        return float("nan")

    return float(min(values))


# ============================================================
# Reliability analysis
# ============================================================

class ReliabilityAnalyzer:

    def __init__(
        self,
        model: torch.nn.Module,
        device: torch.device,
        layer_name: str,
        config: Config,
    ):

        self.model = model
        self.device = device
        self.layer_name = layer_name
        self.config = config

        self.grad_cam = GradCAM(
            model,
            layer_name,
        )

        self.roi_detector = None
        self.roi_load_error = None
        self.sam_refiner = None
        self.sam_load_error = None

        mode = (
            config.building_roi_mode
            .lower()
            .strip()
        )

        if mode in (
            "auto",
            "auto_then_manual",
        ):
            try:
                self.roi_detector = (
                    BuildingROIDetector(
                        config,
                        device,
                    )
                )

            except Exception as error:
                print(
                    "[Warning] Failed to load the building-segmentation model: "
                    f"{error}"
                )

        if (
            self.roi_detector is not None
            and str(getattr(config, "roi_backend", "sam")).lower().strip() == "sam"
        ):
            try:
                import sys as _sys
                from pathlib import Path as _Path
                _here = str(_Path(__file__).resolve().parent)
                if _here not in _sys.path:
                    _sys.path.insert(0, _here)
                from sam_roi_refiner import SAMROIRefiner
                self.sam_refiner = SAMROIRefiner(config, device)
                if self.sam_refiner.load_error:
                    self.sam_load_error = self.sam_refiner.load_error
                    print(f"[ROI][Warning] SAM is disabled: {self.sam_load_error}")
                else:
                    print("[ROI] SAM ViT-B loaded for building-ROI refinement.")
            except Exception as error:
                self.sam_load_error = f"{type(error).__name__}: {error}"
                print(f"[ROI][Warning] SAM failed to load: {self.sam_load_error}")

    def close(self):
        self.grad_cam.close()

    def make_input(
        self,
        image_rgb: np.ndarray,
    ) -> torch.Tensor:

        tensor = PREPROCESS(
            Image.fromarray(image_rgb)
        ).unsqueeze(0)

        return tensor.to(self.device)

    def predict_probs(
        self,
        input_tensor: torch.Tensor,
    ) -> np.ndarray:

        self.model.eval()

        with torch.no_grad():
            probabilities = F.softmax(
                extract_logits(self.model(input_tensor)),
                dim=1,
            )
            if bool(getattr(self.config, "classifier_tta", True)):
                flipped = torch.flip(input_tensor, dims=[3])
                probabilities = 0.5 * (
                    probabilities
                    + F.softmax(extract_logits(self.model(flipped)), dim=1)
                )

        return (
            probabilities[0]
            .detach()
            .cpu()
            .numpy()
            .astype(np.float32)
        )

    def get_building_roi(
        self,
        original_rgb: np.ndarray,
        repaired_rgb: np.ndarray,
    ) -> Tuple[np.ndarray, float, str]:

        height, width = original_rgb.shape[:2]

        mode = (
            self.config.building_roi_mode
            .lower()
            .strip()
        )

        if mode == "manual":
            return (
                create_manual_building_roi(
                    height,
                    width,
                    self.config
                    .fallback_building_polygon,
                ),
                1.0,
                "manual",
            )

        if self.roi_detector is None:
            failure = (
                self.roi_load_error
                or "The building-segmentation model is not loaded."
            )

            if mode == "auto_then_manual":
                print(
                    f"[ROI] Falling back to the manual ROI: {failure}"
                )

                return (
                    create_manual_building_roi(
                        height,
                        width,
                        self.config
                        .fallback_building_polygon,
                    ),
                    0.0,
                    "manual_fallback",
                )

            raise RuntimeError(failure)

        try:
            used_o = False
            used_r = False
            roi_original, conf_original = (
                self.roi_detector.detect(
                    original_rgb
                )
            )

            roi_repaired, conf_repaired = (
                self.roi_detector.detect(
                    repaired_rgb
                )
            )

            if self.sam_refiner is not None:
                coarse_conf_o = float(conf_original)
                coarse_conf_r = float(conf_repaired)
                roi_original, sam_score_o, used_o, note_o = (
                    self.sam_refiner.refine(
                        original_rgb,
                        roi_original,
                        conf_original,
                    )
                )
                roi_repaired, sam_score_r, used_r, note_r = (
                    self.sam_refiner.refine(
                        repaired_rgb,
                        roi_repaired,
                        conf_repaired,
                    )
                )
                if used_o:
                    conf_original = 0.5 * (coarse_conf_o + float(sam_score_o))
                if used_r:
                    conf_repaired = 0.5 * (coarse_conf_r + float(sam_score_r))
                if used_o or used_r:
                    print(
                        "[ROI] SAM refined: "
                        f"original={used_o} ({note_o}), "
                        f"repaired={used_r} ({note_r})"
                    )
        except Exception as error:
            if mode == "auto_then_manual":
                print(
                    "[ROI] Automatic segmentation failed; "
                    f"Using the manual ROI: {error}"
                )

                return (
                    create_manual_building_roi(
                        height,
                        width,
                        self.config
                        .fallback_building_polygon,
                    ),
                    0.0,
                    "manual_fallback",
                )

            raise RuntimeError(
                f"Automatic building segmentation failed: {error}"
            ) from error

        # Prefer the source image
        if np.any(roi_original > 0.5):
            roi = (
                roi_original > 0.5
            ).astype(np.float32)

            confidence = float(conf_original)
            source = "auto_original" + ("_sam" if used_o else "")

        elif np.any(roi_repaired > 0.5):
            roi = (
                roi_repaired > 0.5
            ).astype(np.float32)

            confidence = float(conf_repaired)
            source = "auto_repaired_fallback" + ("_sam" if used_r else "")

            print(
                "[ROI][Warning] No building region was detected in the source image; "
                "using the reconstruction segmentation as a fallback ROI."
            )

        else:
            if mode == "auto_then_manual":
                print(
                    "[ROI] No building was detected in either image; "
                    "falling back to the manual ROI."
                )

                return (
                    create_manual_building_roi(
                        height,
                        width,
                        self.config
                        .fallback_building_polygon,
                    ),
                    0.0,
                    "manual_fallback",
                )

            raise RuntimeError(
                "No building candidates were detected in either image."
            )

        area_ratio = float(roi.mean())

        valid_area = (
            self.config.min_building_area_ratio
            <= area_ratio
            <= self.config.max_building_area_ratio
        )

        valid_confidence = confidence >= 0.20

        if not valid_area or not valid_confidence:
            source += "_low_confidence"

            print(
                "[ROI][Warning] The automatic building candidate has low quality: "
                f"area_ratio={area_ratio:.4f}; "
                f"confidence={confidence:.4f}; "
                f"source={source}"
            )
        else:
            print(
                "[ROI] Automatic building segmentation succeeded: "
                f"area_ratio={area_ratio:.4f}; "
                f"confidence={confidence:.4f}; "
                f"source={source}"
            )

        return roi, confidence, source

    def get_feature_map(
        self,
        input_tensor: torch.Tensor,
    ) -> np.ndarray:

        modules = dict(
            self.model.named_modules()
        )

        if self.layer_name not in modules:
            raise RuntimeError(
                f"Feature layer not found: {self.layer_name}"
            )

        holder = {"value": None}

        def hook(module, inputs, output):
            holder["value"] = (
                extract_spatial_feature(output)
            )

        handle = modules[
            self.layer_name
        ].register_forward_hook(hook)

        try:
            with torch.no_grad():
                self.model(input_tensor)

        finally:
            handle.remove()

        feature = holder["value"]

        if feature is None:
            raise RuntimeError(
                "Could not obtain the spatial feature map."
            )

        feature = (
            feature[0]
            .detach()
            .float()
            .cpu()
            .numpy()
        )

        return np.nan_to_num(
            feature,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        ).astype(np.float32)

    @staticmethod
    def cosine_similarity_map(
        feature_a: np.ndarray,
        feature_b: np.ndarray,
    ) -> np.ndarray:

        eps = 1e-8

        numerator = np.sum(
            feature_a * feature_b,
            axis=0,
        ).astype(np.float32)

        norm_a = np.sqrt(
            np.sum(
                feature_a * feature_a,
                axis=0,
            )
        ).astype(np.float32)

        norm_b = np.sqrt(
            np.sum(
                feature_b * feature_b,
                axis=0,
            )
        ).astype(np.float32)

        valid = (
            (norm_a > eps)
            & (norm_b > eps)
        )

        cosine = np.zeros_like(
            numerator,
            dtype=np.float32,
        )

        np.divide(
            numerator,
            norm_a * norm_b + eps,
            out=cosine,
            where=valid,
        )

        cosine = np.clip(
            cosine,
            -1.0,
            1.0,
        )

        result = (
            cosine + 1.0
        ) / 2.0

        result[~valid] = 0.0

        return np.clip(
            result,
            0.0,
            1.0,
        ).astype(np.float32)

    @staticmethod
    def neighborhood_continuity_map(
        original_feature: np.ndarray,
        repaired_feature: np.ndarray,
        changed_feature_mask: np.ndarray,
        building_feature_mask: np.ndarray,
        boundary_feature_mask: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:

        _, height, width = repaired_feature.shape

        result = np.zeros(
            (height, width),
            dtype=np.float32,
        )

        valid = np.zeros(
            (height, width),
            dtype=np.float32,
        )

        changed = (
            changed_feature_mask > 0.5
        )

        building = (
            building_feature_mask > 0.5
        )

        boundary = (
            boundary_feature_mask > 0.5
        )

        for y in range(height):
            for x in range(width):

                if not changed[y, x]:
                    continue

                if not boundary[y, x]:
                    continue

                current = repaired_feature[:, y, x]
                current_norm = np.linalg.norm(
                    current
                )

                if current_norm <= 1e-8:
                    continue

                similarities = []

                for dy, dx in (
                    (-1, 0),
                    (1, 0),
                    (0, -1),
                    (0, 1),
                ):
                    ny = y + dy
                    nx = x + dx

                    if not (
                        0 <= ny < height
                        and 0 <= nx < width
                    ):
                        continue

                    if changed[ny, nx]:
                        continue

                    if not building[ny, nx]:
                        continue

                    neighbor = (
                        original_feature[:, ny, nx]
                    )

                    neighbor_norm = np.linalg.norm(
                        neighbor
                    )

                    if neighbor_norm <= 1e-8:
                        continue

                    cosine = np.dot(
                        current,
                        neighbor,
                    ) / (
                        current_norm
                        * neighbor_norm
                    )

                    similarities.append(
                        float(
                            (
                                np.clip(
                                    cosine,
                                    -1.0,
                                    1.0,
                                )
                                + 1.0
                            )
                            / 2.0
                        )
                    )

                if similarities:
                    result[y, x] = float(
                        np.mean(similarities)
                    )

                    valid[y, x] = 1.0

        return result, valid

    @staticmethod
    def normalize_for_display(
        value_map: np.ndarray,
        mask: np.ndarray,
    ) -> np.ndarray:

        result = np.zeros_like(
            value_map,
            dtype=np.float32,
        )

        valid = mask > 0.5

        if not np.any(valid):
            return result

        values = value_map[valid]
        low = float(values.min())
        high = float(values.max())

        if high - low > 1e-8:
            result[valid] = (
                values - low
            ) / (
                high - low
            )

        else:
            result[valid] = np.clip(
                values,
                0.0,
                1.0,
            )

        return np.clip(
            result,
            0.0,
            1.0,
        ).astype(np.float32)

    @staticmethod
    def get_weights(
        config: Config,
    ) -> Tuple[float, float, float]:

        values = np.maximum(
            np.asarray(
                [
                    config.class_preservation_weight,
                    config.feature_preservation_weight,
                    config.neighbor_continuity_weight,
                ],
                dtype=np.float32,
            ),
            0.0,
        )

        total = float(values.sum())

        if total <= 1e-8:
            raise ValueError(
                "The weights of all three metrics cannot be zero."
            )

        values = values / total

        return (
            float(values[0]),
            float(values[1]),
            float(values[2]),
        )

    @staticmethod
    def get_class_preservation_weights(
        config: Config,
    ) -> Tuple[float, float]:

        values = np.maximum(
            np.asarray(
                [
                    config.class_cam_weight,
                    config.class_probability_weight,
                ],
                dtype=np.float32,
            ),
            0.0,
        )

        total = float(values.sum())

        if total <= 1e-8:
            raise ValueError(
                "CAM and class-probability weights cannot both be zero."
            )

        values = values / total

        return (
            float(values[0]),
            float(values[1]),
        )

    def generate(
        self,
        original_rgb: np.ndarray,
        repaired_rgb: np.ndarray,
    ) -> Dict[str, Any]:

        original_rgb = ensure_rgb_uint8(
            original_rgb
        )

        repaired_rgb = ensure_rgb_uint8(
            repaired_rgb
        )

        repaired_raw_rgb = repaired_rgb.copy()

        # Compute the original-image ROI before alignment so the ECC mask
        # can exclude sky/vegetation/people and focus on the building context.
        building_roi, roi_confidence, roi_source = (
            self.get_building_roi(
                original_rgb,
                repaired_rgb,
            )
        )

        repaired_rgb, alignment_info = (
            align_repaired_image(
                original_rgb,
                repaired_rgb,
                self.config,
                roi_mask=building_roi,
            )
        )

        height, width = original_rgb.shape[:2]

        building_mask = building_roi > 0.5

        if not np.any(building_mask):
            raise RuntimeError(
                "The main-building ROI is empty."
            )

        repair_mask = create_repair_mask(
            original_rgb,
            repaired_rgb,
            building_roi,
            self.config.diff_threshold,
            self.config.morphology_kernel_size,
            self.config.min_change_area_pixels,
        )

        original_tensor = self.make_input(
            original_rgb
        )

        repaired_tensor = self.make_input(
            repaired_rgb
        )

        original_probs = self.predict_probs(
            original_tensor
        )

        # ----------------------------------------------------
        # Determine the target building class
        # ----------------------------------------------------

        if self.config.original_class_name is not None:
            target_class_index = find_class_index(
                self.config.class_names,
                self.config.original_class_name,
            )

            reference_source = "human_label"

        else:
            target_class_index = int(
                np.argmax(original_probs)
            )

            reference_source = "original_top1"

            print(
                "[Warning] No manually verified class was specified; "
                "using the source image's top-1 class."
            )

        original_target_probability = float(
            original_probs[target_class_index]
        )

        # ----------------------------------------------------
        # Compute class probabilities for the reconstruction first.
        #
        # This must happen before category-preservation fusion
        # because category preservation uses these probabilities.
        # ----------------------------------------------------

        repaired_probs = self.predict_probs(
            repaired_tensor
        )

        repaired_target_probability = float(
            repaired_probs[target_class_index]
        )

        repaired_top1 = int(
            np.argmax(repaired_probs)
        )

        # ----------------------------------------------------
        # Grad-CAM
        # ----------------------------------------------------

        cam_small, _, _ = self.grad_cam.generate(
            repaired_tensor,
            target_class_index,
        )

        cam = cv2.resize(
            cam_small,
            (width, height),
            interpolation=cv2.INTER_LINEAR,
        )

        cam = np.clip(
            cam,
            0.0,
            1.0,
        ).astype(np.float32)

        # ----------------------------------------------------
        # Metric 1: building-category preservation
        #
        # S_CAM =
        #     Mean Grad-CAM response inside the building ROI
        #
        # P_theta(x_hat, c_0) =
        #     Probability that the reconstruction belongs to the source class
        #
        # S_class =
        #     0.3 * S_CAM
        #     + 0.7 * P_theta(x_hat, c_0)
        # ----------------------------------------------------

        cam_building_response_score = float(
            cam[building_mask].mean()
        )

        target_class_probability_score = float(
            repaired_target_probability
        )

        (
            class_cam_weight,
            class_probability_weight,
        ) = self.get_class_preservation_weights(
            self.config
        )

        building_category_preservation_score = (
            class_cam_weight
            * cam_building_response_score
            + class_probability_weight
            * target_class_probability_score
        )

        building_category_preservation_score = float(
            building_category_preservation_score
        )

        # ----------------------------------------------------
        # Feature maps
        # ----------------------------------------------------

        original_feature = self.get_feature_map(
            original_tensor
        )

        repaired_feature = self.get_feature_map(
            repaired_tensor
        )

        if original_feature.shape != repaired_feature.shape:
            raise RuntimeError(
                "Feature-map shapes differ between the source and reconstruction: "
                f"{original_feature.shape} vs "
                f"{repaired_feature.shape}"
            )

        _, feature_h, feature_w = (
            repaired_feature.shape
        )

        changed_feature_mask = (
            cv2.resize(
                repair_mask,
                (feature_w, feature_h),
                interpolation=cv2.INTER_AREA,
            )
            > 0.10
        )

        building_feature_mask = (
            cv2.resize(
                building_roi,
                (feature_w, feature_h),
                interpolation=cv2.INTER_AREA,
            )
            > 0.50
        )

        boundary_mask = create_boundary_mask(
            repair_mask,
            kernel_size=3,
        )

        boundary_feature_mask = (
            cv2.resize(
                boundary_mask,
                (feature_w, feature_h),
                interpolation=cv2.INTER_AREA,
            )
            > 0.10
        )

        # ----------------------------------------------------
        # Metric 2: deep-feature retention
        # ----------------------------------------------------

        preservation_map_small = (
            self.cosine_similarity_map(
                original_feature,
                repaired_feature,
            )
        )

        valid_preservation = (
            changed_feature_mask
            & building_feature_mask
        )

        if np.any(valid_preservation):
            deep_feature_preservation_global = float(
                preservation_map_small[
                    valid_preservation
                ].mean()
            )

        else:
            deep_feature_preservation_global = float(
                "nan"
            )

        feature_part_worst = feature_part_worst_score(
            preservation_map_small,
            valid_preservation,
            grid=3,
            min_pixels=2,
        )

        if np.isfinite(deep_feature_preservation_global):
            # Default: keep the original global score.  The local-worst term
            # is retained as a diagnostic field but did not improve the
            # 360-image validation, so it is not used in the composite by default.
            deep_feature_preservation_score = deep_feature_preservation_global
        else:
            deep_feature_preservation_score = float("nan")


        preservation_map = cv2.resize(
            preservation_map_small,
            (width, height),
            interpolation=cv2.INTER_LINEAR,
        )

        preservation_map = np.clip(
            preservation_map,
            0.0,
            1.0,
        ).astype(np.float32)

        # ----------------------------------------------------
        # Metric 3: neighborhood continuity
        # ----------------------------------------------------

        (
            neighborhood_map_small,
            neighborhood_valid_small,
        ) = self.neighborhood_continuity_map(
            original_feature,
            repaired_feature,
            changed_feature_mask.astype(
                np.float32
            ),
            building_feature_mask.astype(
                np.float32
            ),
            boundary_feature_mask.astype(
                np.float32
            ),
        )

        valid_neighbor = (
            neighborhood_valid_small > 0.5
        )

        if np.any(valid_neighbor):
            neighborhood_boundary_score = float(
                neighborhood_map_small[
                    valid_neighbor
                ].mean()
            )

        else:
            neighborhood_boundary_score = float(
                "nan"
            )

        # Environment ring: a fallback for images where the repair mask has no
        # valid boundary pair (common for C-group environment errors).
        building_u8 = building_feature_mask.astype(np.uint8)
        ring_kernel = np.ones((3, 3), dtype=np.uint8)
        ring = (
            cv2.dilate(building_u8, ring_kernel, iterations=1)
            - building_u8
        ).astype(bool)
        if np.any(ring):
            neighborhood_environment_score = float(
                preservation_map_small[ring].mean()
            )
        else:
            neighborhood_environment_score = float("nan")

        if np.isfinite(neighborhood_boundary_score):
            # Default: original boundary continuity.  The environment-ring
            # score is retained as a diagnostic fallback/field, but it did not
            # improve the 360-image validation, so it is not blended by default.
            neighborhood_continuity_score = neighborhood_boundary_score
        elif np.isfinite(neighborhood_environment_score):
            neighborhood_continuity_score = neighborhood_environment_score
        else:
            neighborhood_continuity_score = float("nan")


        neighborhood_map = cv2.resize(
            neighborhood_map_small,
            (width, height),
            interpolation=cv2.INTER_LINEAR,
        )

        neighborhood_map = np.clip(
            neighborhood_map,
            0.0,
            1.0,
        ).astype(np.float32)

        neighborhood_valid_map = (
            cv2.resize(
                neighborhood_valid_small.astype(
                    np.float32
                ),
                (width, height),
                interpolation=cv2.INTER_NEAREST,
            )
            > 0.5
        )

        # ----------------------------------------------------
        # Composite score from the three metrics
        # ----------------------------------------------------

        (
            class_weight,
            feature_weight,
            neighbor_weight,
        ) = self.get_weights(self.config)

        values = [
            building_category_preservation_score,
        ]

        weights = [
            class_weight,
        ]

        if np.isfinite(
            deep_feature_preservation_score
        ):
            values.append(
                deep_feature_preservation_score
            )

            weights.append(
                feature_weight
            )

        if np.isfinite(
            neighborhood_continuity_score
        ):
            values.append(
                neighborhood_continuity_score
            )

            weights.append(
                neighbor_weight
            )

        values = np.asarray(
            values,
            dtype=np.float32,
        )

        weights = np.asarray(
            weights,
            dtype=np.float32,
        )

        reliability_score = float(
            np.sum(values * weights)
            / max(
                float(weights.sum()),
                1e-8,
            )
        )

        # ----------------------------------------------------
        # Reliability heatmap
        # ----------------------------------------------------

        building_display_mask = (
            building_roi > 0.5
        ).astype(np.float32)

        changed_display_mask = (
            repair_mask > 0.5
        ).astype(np.float32)

        visualization_mask = (
            building_display_mask
            * changed_display_mask
        ).astype(np.float32)

        continuity_display_map = np.zeros(
            (height, width),
            dtype=np.float32,
        )

        continuity_display_map[
            neighborhood_valid_map
        ] = neighborhood_map[
            neighborhood_valid_map
        ]

        raw_map = (
            class_weight * cam
            + feature_weight * preservation_map
            + neighbor_weight
            * continuity_display_map
        )

        raw_map *= visualization_mask

        reliability_map = self.normalize_for_display(
            raw_map,
            visualization_mask,
        )

        image_value = np.clip(
            reliability_map,
            0.0,
            1.0,
        )

        heatmap = np.zeros(
            (height, width, 3),
            dtype=np.uint8,
        )

        # RGB: 
        # Red: relatively low reliability
        # Blue: relatively high reliability
        heatmap[:, :, 0] = (
            (1.0 - image_value)
            * 255
        ).astype(np.uint8)

        heatmap[:, :, 1] = (
            (
                1.0
                - np.abs(image_value - 0.5)
                * 2.0
            )
            * 255
        ).clip(
            0,
            255,
        ).astype(np.uint8)

        heatmap[:, :, 2] = (
            image_value * 255
        ).astype(np.uint8)

        alpha = (
            visualization_mask[:, :, None]
            * self.config.heatmap_weight
        )

        overlay = (
            repaired_rgb.astype(np.float32)
            * (1.0 - alpha)
            + heatmap.astype(np.float32)
            * alpha
        ).clip(
            0,
            255,
        ).astype(np.uint8)

        outside_eval = (
            visualization_mask < 0.5
        )

        overlay[outside_eval] = (
            repaired_rgb[outside_eval]
        )

        heatmap[outside_eval] = 0
        reliability_map[outside_eval] = 0

        changed_area_ratio = float(
            repair_mask.sum()
            / max(
                1.0,
                building_roi.sum(),
            )
        )

        return {
            "original_rgb": original_rgb,
            "repaired_raw_rgb": repaired_raw_rgb,
            "repaired_rgb": repaired_rgb,
            "repaired_aligned_rgb": repaired_rgb,

            "alignment_info": alignment_info,

            "overlay": overlay,
            "heatmap": heatmap,
            "building_roi": building_roi,
            "repair_mask": repair_mask,
            "boundary_mask": boundary_mask,
            "reliability_map": reliability_map,
            "cam": cam,
            "preservation_map": preservation_map,
            "neighborhood_map": neighborhood_map,
            "neighborhood_valid_map": (
                neighborhood_valid_map.astype(
                    np.float32
                )
            ),

            "reference_source": reference_source,
            "reference_class_index": (
                target_class_index
            ),
            "reference_class_name": (
                self.config.class_names[
                    target_class_index
                ].lower()
            ),

            "original_target_probability": (
                original_target_probability
            ),

            "repaired_target_probability": (
                repaired_target_probability
            ),

            "repaired_top1_class_index": (
                repaired_top1
            ),

            "repaired_top1_class_name": (
                self.config.class_names[
                    repaired_top1
                ].lower()
            ),

            # Updated building-category preservation
            "building_category_preservation_score": (
                building_category_preservation_score
            ),

            # Two components of building-category preservation
            "cam_building_response_score": (
                cam_building_response_score
            ),

            "target_class_probability_score": (
                target_class_probability_score
            ),

            "class_preservation_internal_weights": {
                "cam_building_response": (
                    class_cam_weight
                ),
                "target_class_probability": (
                    class_probability_weight
                ),
            },

            "deep_feature_preservation_score": (
                deep_feature_preservation_score
            ),

            "deep_feature_preservation_global": (
                deep_feature_preservation_global
            ),

            "deep_feature_part_worst": (
                feature_part_worst
            ),

            "neighborhood_continuity_score": (
                neighborhood_continuity_score
            ),

            "neighborhood_boundary_score": (
                neighborhood_boundary_score
            ),

            "neighborhood_environment_score": (
                neighborhood_environment_score
            ),

            "neighborhood_valid_ratio": (
                float(valid_neighbor.mean())
                if valid_neighbor.size else float("nan")
            ),

            "reliability_score": reliability_score,

            "fusion_weights": {
                "building_category_preservation": (
                    class_weight
                ),
                "deep_feature_preservation": (
                    feature_weight
                ),
                "neighborhood_continuity": (
                    neighbor_weight
                ),
            },

            "roi_confidence": roi_confidence,
            "roi_source": roi_source,

            "building_area_ratio": float(
                building_roi.mean()
            ),

            "changed_area_ratio_in_building": (
                changed_area_ratio
            ),

            "target_layer": self.layer_name,
            "feature_h": int(feature_h),
            "feature_w": int(feature_w),

            "segmentation_model_path": str(
                self.config
                .segmentation_model_path
            ),

            "segmentation_model_info": (
                self.roi_detector.model_info
                if self.roi_detector is not None
                else {}
            ),
        }

# ============================================================
# Save results
# ============================================================

def save_result(
    result: Dict[str, Any],
    config: Config,
):

    output_dir = Path(
        config.output_dir
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    save_rgb_image(
        output_dir / "original.png",
        result["original_rgb"],
    )

    save_rgb_image(
        output_dir / "repaired.png",
        result["repaired_raw_rgb"],
    )

    save_rgb_image(
        output_dir / "repaired_aligned.png",
        result["repaired_aligned_rgb"],
    )

    save_rgb_image(
        output_dir / "reliability_overlay.png",
        result["overlay"],
    )

    save_rgb_image(
        output_dir / "reliability_heatmap.png",
        result["heatmap"],
    )

    save_gray_image(
        output_dir / "building_roi.png",
        result["building_roi"] * 255.0,
    )

    save_gray_image(
        output_dir / "repair_mask.png",
        result["repair_mask"] * 255.0,
    )

    save_gray_image(
        output_dir / "boundary_mask.png",
        result["boundary_mask"] * 255.0,
    )

    save_gray_image(
        output_dir / "reliability_map.png",
        result["reliability_map"] * 255.0,
    )

    save_gray_image(
        output_dir / "neighborhood_valid_map.png",
        result["neighborhood_valid_map"] * 255.0,
    )

    metrics = {
        "reference_source": result[
            "reference_source"
        ],

        "reference_class_index": int(
            result["reference_class_index"]
        ),

        "reference_class_name": result[
            "reference_class_name"
        ],

        "original_target_probability": safe_float(
            result[
                "original_target_probability"
            ]
        ),

        "repaired_target_probability": safe_float(
            result[
                "repaired_target_probability"
            ]
        ),

        "repaired_top1_class_index": int(
            result[
                "repaired_top1_class_index"
            ]
        ),

        "repaired_top1_class_name": result[
            "repaired_top1_class_name"
        ],

        # Updated category-preservation score
        "building_category_preservation_score": (
            safe_float(
                result[
                    "building_category_preservation_score"
                ]
            )
        ),

        # Two components of category preservation
        "cam_building_response_score": safe_float(
            result[
                "cam_building_response_score"
            ]
        ),

        "target_class_probability_score": safe_float(
            result[
                "target_class_probability_score"
            ]
        ),

        "class_preservation_internal_weights": (
            result[
                "class_preservation_internal_weights"
            ]
        ),

        "deep_feature_preservation_score": (
            safe_float(
                result[
                    "deep_feature_preservation_score"
                ]
            )
        ),

        "neighborhood_continuity_score": (
            safe_float(
                result[
                    "neighborhood_continuity_score"
                ]
            )
        ),

        "reliability_score": safe_float(
            result[
                "reliability_score"
            ]
        ),

        # Weights of the three metrics in the composite score
        "fusion_weights": result[
            "fusion_weights"
        ],

        # See the English documentation and configuration for details.
        "roi_source": result[
            "roi_source"
        ],

        "roi_confidence": safe_float(
            result[
                "roi_confidence"
            ]
        ),

        "building_area_ratio": safe_float(
            result[
                "building_area_ratio"
            ]
        ),

        "changed_area_ratio_in_building": (
            safe_float(
                result[
                    "changed_area_ratio_in_building"
                ]
            )
        ),

        "target_layer": result[
            "target_layer"
        ],

        "feature_size": [
            result["feature_h"],
            result["feature_w"],
        ],

        "alignment": result[
            "alignment_info"
        ],

        "segmentation_model_path": str(
            config.segmentation_model_path
        ),

        "preprocess": "Resize((224,224))",

        # See the English documentation and configuration for details.
        "diff_threshold": float(
            config.diff_threshold
        ),

        "morphology_kernel_size": int(
            config.morphology_kernel_size
        ),

        "building_segmentation_threshold": (
            float(
                config
                .building_segmentation_threshold
            )
        ),

        "building_min_probability": float(
            config.building_min_probability
        ),

        "building_morphology_kernel_size": (
            int(
                config
                .building_morphology_kernel_size
            )
        ),

        "building_morphology_close_iterations": (
            int(
                config
                .building_morphology_close_iterations
            )
        ),

        "building_morphology_open_iterations": (
            int(
                config
                .building_morphology_open_iterations
            )
        ),

        "building_min_component_ratio": (
            float(
                config
                .building_min_component_ratio
            )
        ),

        "max_building_components": int(
            config.max_building_components
        ),

        "building_roi_mode": str(
            config.building_roi_mode
        ),

        "alignment_mode": str(
            config.alignment_mode
        ),

        "alignment_fail_is_error": bool(
            config.alignment_fail_is_error
        ),

        "alignment_min_correlation": float(
            config.alignment_min_correlation
        ),

        "class_cam_weight": float(
            config.class_cam_weight
        ),

        "class_probability_weight": float(
            config.class_probability_weight
        ),

        "class_preservation_weight": float(
            config.class_preservation_weight
        ),

        "feature_preservation_weight": float(
            config.feature_preservation_weight
        ),

        "neighbor_continuity_weight": float(
            config.neighbor_continuity_weight
        ),
    }

    metrics_path = output_dir / "metrics.json"

    with open(
        metrics_path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            metrics,
            file,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )

    print(
        f"[Report] Metrics saved to: {metrics_path}"
    )

# ============================================================
# Main entry point
# ============================================================

def main():

    config = CONFIG

    device = choose_device(
        config.device_mode
    )

    print(f"[Main] Current device: {device}")
    print(
        "[Main] Transformers offline mode is enabled."
    )

    original_rgb = read_rgb_image(
        config.original_image_path
    )

    repaired_rgb = read_rgb_image(
        config.repaired_image_path
    )

    model = load_classification_model(
        config,
        device,
    )

    layer_name = find_target_layer(
        model,
        config,
    )

    analyzer = ReliabilityAnalyzer(
        model,
        device,
        layer_name,
        config,
    )

    result = None

    try:
        result = analyzer.generate(
            original_rgb,
            repaired_rgb,
        )

        save_result(
            result,
            config,
        )

    finally:
        analyzer.close()

    print()
    print("=" * 72)
    print(
        "Heritage-image reconstruction reliability evaluation completed."
    )
    print("=" * 72)

    print(
        f"Reference class source: "
        f"{result['reference_source']}"
    )

    print(
        f"Target class: "
        f"{result['reference_class_name']}"
    )

    print(
        "Source probability for the target class: "
        f"{result['original_target_probability']:.4f}"
    )

    print(
        "Reconstruction probability for the target class: "
        f"{result['repaired_target_probability']:.4f}"
    )

    print(
        "Reconstruction top-1 class: "
        f"{result['repaired_top1_class_name']}"
    )

    print()
    print("Three metrics:")

    print(
        "1. Building-category preservation: "
        f"{result['building_category_preservation_score']:.4f}"
    )

    print(
        "   CAM response in the building region: "
        f"{result['cam_building_response_score']:.4f}"
    )

    print(
        "   Reconstruction probability for the target class: "
        f"{result['target_class_probability_score']:.4f}"
    )

    internal_weights = result[
        "class_preservation_internal_weights"
    ]

    print(
        "   Category-preservation weights: "
        f"CAM={internal_weights['cam_building_response']:.2f}; "
        f"class probability="
        f"{internal_weights['target_class_probability']:.2f}"
    )

    feature_score = result[
        "deep_feature_preservation_score"
    ]

    if np.isfinite(feature_score):
        print(
            "2. Deep-feature retention: "
            f"{feature_score:.4f}"
        )
    else:
        print(
            "2. Deep-feature retention: no valid region"
        )

    neighbor_score = result[
        "neighborhood_continuity_score"
    ]

    if np.isfinite(neighbor_score):
        print(
            "3. Neighborhood continuity: "
            f"{neighbor_score:.4f}"
        )
    else:
        print(
            "3. Neighborhood continuity: no valid boundary region"
        )

    print(
        "Composite reliability score: "
        f"{result['reliability_score']:.4f}"
    )

    alignment_info = result[
        "alignment_info"
    ]

    print()
    print("Image-alignment information:")

    print(
        "Alignment method: "
        f"{alignment_info.get('alignment_mode')}"
    )

    print(
        "Alignment successful: "
        f"{alignment_info.get('alignment_success')}"
    )

    print(
        "Alignment reliable: "
        f"{alignment_info.get('alignment_reliable')}"
    )

    if alignment_info.get(
        "ecc_correlation"
    ) is not None:
        print(
            "ECC correlation: "
            f"{float(alignment_info['ecc_correlation']):.6f}"
        )

    if "translation_x_pixels" in alignment_info:
        print(
            "Translation: "
            f"({alignment_info['translation_x_pixels']:.2f}, "
            f"{alignment_info['translation_y_pixels']:.2f}) px"
        )

        print(
            "Rotation: "
            f"{alignment_info['rotation_degree']:.3f}°"
        )

        print(
            "Horizontal scale: "
            f"{alignment_info['scale_x']:.4f}"
        )

        print(
            "Vertical scale: "
            f"{alignment_info['scale_y']:.4f}"
        )

    print()
    print(
        "Building-region fraction: "
        f"{result['building_area_ratio']:.4f}"
    )

    print(
        "Changed-area fraction within the building: "
        f"{result['changed_area_ratio_in_building']:.4f}"
    )

    print(
        f"Building ROI source: "
        f"{result['roi_source']}"
    )

    print(
        f"Feature layer: "
        f"{result['target_layer']}"
    )

    print(
        f"Output directory: "
        f"{config.output_dir}"
    )

    print("=" * 72)

    if result["reference_source"] == "original_top1":
        print(
            "[Warning] The reference class is currently taken from the source image's top-1 prediction."
            "For formal paper experiments, set the manually verified class in Config."
        )

    if result["roi_source"] != "auto_original":
        print(
            "[Warning] The current building ROI is not a high-confidence "
            "automatic segmentation of the source image."
        )

    if not alignment_info.get(
        "alignment_reliable",
        False,
    ):
        print(
            "[Warning] ECC alignment quality is low, "
            "but the three metrics were still computed."
        )

    if result[
        "changed_area_ratio_in_building"
    ] > 0.50:
        print(            "[Warning] More than 50% of the building region changed; "
            "this sample is closer to a major reconstruction."
        )

if __name__ == "__main__":
    main()
