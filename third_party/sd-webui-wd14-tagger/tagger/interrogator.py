# -*- coding: utf-8 -*-

import os
from pathlib import Path
from typing import Tuple, List, Dict

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms

from modules import shared
from modules.deepbooru import re_special as tag_escape_pattern

# ============================================================
# Core configuration
# ============================================================

use_cpu = (
    ("all" in shared.cmd_opts.use_cpu)
    or ("interrogate" in shared.cmd_opts.use_cpu)
)

# ============================================================
# User customization
# ============================================================

# Do not add fixed positive terms to every image.
CUSTOM_WHITELIST = {}

# ============================================================
# Global negative prompt
# Negative terms discourage invented structure and unnatural results;
# they are not used to filter WD14 tags.
# ============================================================

CUSTOM_NEGATIVE_PROMPT = [
    "architectural redesign",
    "different building identity",
    "changed roof silhouette",
    "changed facade layout",
    "changed proportions",
    "extra or missing floors",
    "extra or missing doors and windows",
    "extra or missing columns and piers",
    "invented architectural elements",
    "historically inaccurate reconstruction",
    "incompatible architectural style",
    "modern glass curtain wall",
    "steel-frame redesign",
    "plastic-looking materials",
    "uniform new surfaces",
    "warped perspective",
    "bent columns",
    "duplicated structural elements",
    "fantasy architecture",
    "CGI",
    "illustration",
    "oversaturated colors",
    "harsh HDR",
    "excessive smoothing",
    "excessive sharpening",
    "blurry",
    "low resolution",
]

# WD14 tag blocklist.
# This filters interrogated tags and does not become a negative prompt.
CUSTOM_BLACKLIST = {
    "1girl", "1 girl", "1boy", "1 boy",
    "2girls", "2 girls", "2boys", "2 boys",
    "3girls", "3 girls", "3boys", "3 boys",
    "multiple_girls", "multiple girls",
    "multiple_boys", "multiple boys",

    "person", "people", "human", "humans",
    "portrait", "face", "eyes", "hair", "skin",
    "clothes", "clothing", "shirt", "dress", "skirt",
    "jacket", "uniform", "hat", "holding",
    "sitting", "standing", "walking", "running",
    "looking_at_viewer", "looking at viewer",

    "animal", "animals", "cat", "dog", "bird", "birds",
    "horse", "cow", "sheep", "goat", "chicken", "fish",
    "insect", "butterfly",

    "car", "cars", "vehicle", "vehicles", "bus", "truck",
    "van", "bicycle", "motorcycle", "motorbike",
    "train", "airplane", "aircraft", "boat", "ship",

    "billboard",
    "power_lines", "power lines", "powerline",
    "utility_pole", "utility pole",
    "electric_pole", "electric pole",
    "telephone_pole", "telephone pole",

    "air_conditioner", "air conditioner", "air conditioning",
    "outdoor_unit", "outdoor unit",

    "street_light", "street light",
    "streetlamp", "street lamp",

    "traffic_light", "traffic light",
    "traffic_lights", "traffic lights",

    "traffic_sign", "traffic sign",
    "road_sign", "road sign",

    "parking_lot", "parking lot",
    "road", "highway", "sidewalk",

    "modern_building", "modern building",
    "skyscraper",
    "office_building", "office building",

    "trash", "garbage", "litter", "dumpster",
    "recycling_bin", "recycling bin",

    "plastic_bag", "plastic bag",
    "shopping_bag", "shopping bag",
    "shopping_cart", "shopping cart",

    "bench", "table", "chair",

    "anime", "manga", "cartoon", "comic", "chibi",
    "character",
    "fictional_character", "fictional character",
    "mascot", "doll", "figurine", "toy",

    "low_quality", "low quality",
    "worst_quality", "worst quality",

    "blurry", "blur",
    "out_of_focus", "out of focus",

    "noisy", "noise",
    "grainy", "grain",

    "jpeg_artifacts", "jpeg artifacts",
    "compression_artifacts", "compression artifacts",

    "low_resolution", "low resolution", "lowres",
    "pixelated",
    "pixelated_image", "pixelated image",

    "ugly", "deformed", "distorted",
    "bad_anatomy", "bad anatomy",

    "out_of_frame", "out of frame",
    "cropped",
    "cut_off", "cut off",

    "watermark", "signature", "logo",
    "brand_logo", "brand logo",

    "username",
    "user_name",
    "user name",

    "text",
    "english_text", "english text",
    "japanese_text", "japanese text",
    "chinese_text", "chinese text",

    "speech_bubble", "speech bubble",
    "dialogue",
    "subtitle", "subtitles",

    "collage", "screenshot",
    "interface", "ui",
    "frame", "border",

    "night",
    "night_scene", "night scene",
    "sunset", "sunrise",
    "fireworks", "smoke", "explosion",
}

# ============================================================
# Architecture classes and class-specific positive and negative prompts
# ============================================================

# Skip class-specific terms when the CNN top-class probability is below this threshold.
STYLE_MIN_CONFIDENCE = 0.60

# Skip class-specific terms when the top-two probability margin is below this threshold.
STYLE_MIN_MARGIN = 0.15

# Whether to emit CNN class probabilities as ordinary tags.
OUTPUT_CNN_STYLE_PROBABILITIES = False

# Whether to print all CNN class probabilities to the console.
DEBUG_CNN_STYLE = True

# Shared preservation-oriented positive prompt terms.
# Add these only when classifier confidence and the class margin meet their thresholds.
COMMON_STYLE_POSITIVE = [
    "faithful photographic restoration of the original image",
    "preserve the original building identity and regional character",
    "preserve the visible structure, silhouette, roofline and proportions",
    "preserve the existing facade layout and camera viewpoint",
    "preserve visible doors, windows, columns, arches and ornaments",
    "preserve existing carvings and inscriptions",
    "conservative repair of visible damage only",
    "match repaired areas to the original surrounding materials",
    "retain natural age, patina, weathering and material variation",
    "realistic documentary architectural photography",
    "natural daylight, balanced exposure, restrained natural colors",
]

# Class-specific architecture prompts.
# Class names must exactly match class_names in utils.py.
STYLE_PROMPTS = {
    "Ancestral_Hall": {
        "positive": [
            "traditional Chinese ancestral hall",
            "Chinese clan temple and lineage hall architecture",
            "traditional tiled roof and timber or masonry details as visible in the source",
            "authentic ancestral hall facade and regional craftsmanship",
        ],
        "negative": [
            "pagoda tower",
            "freestanding pavilion",
            "western church facade",
            "modern commercial storefront",
        ],
    },

    "Arch_Bridge": {
        "positive": [
            "traditional Chinese arch bridge",
            "preserve the original number and shape of bridge arches",
            "authentic stone or brick bridge masonry as visible in the source",
            "traditional bridge piers, parapets and deck details as visible",
        ],
        "negative": [
            "suspension bridge",
            "steel truss bridge",
            "modern highway overpass",
            "extra bridge arches",
        ],
    },

    "Beijing_Courtyard_House": {
        "positive": [
            "traditional Beijing siheyuan courtyard house",
            "enclosed courtyard residential architecture",
            "traditional gray brick walls and tiled roof as visible in the source",
            "authentic courtyard gate, rooms and timber details",
        ],
        "negative": [
            "pagoda tower",
            "Fujian tulou",
            "stilt house",
            "high-rise apartment building",
        ],
    },

    "Chinese_Pagoda": {
        "positive": [
            "traditional Chinese pagoda",
            "preserve the original tower silhouette and visible number of tiers",
            "traditional stacked eaves and roof details as visible in the source",
            "authentic pagoda masonry or timber details",
        ],
        "negative": [
            "ancestral hall facade",
            "courtyard house",
            "memorial archway",
            "western church steeple",
        ],
    },

    "Chinese_Palace": {
        "positive": [
            "traditional Chinese palace architecture",
            "traditional Chinese palace hall and timber-frame construction",
            "traditional roof and bracket details where visible in the source",
            "authentic palace facade proportions and craftsmanship",
        ],
        "negative": [
            "pagoda tower",
            "freestanding pavilion",
            "ordinary modern residence",
            "western palace architecture",
        ],
    },

    "Chinese_Pavilion": {
        "positive": [
            "traditional Chinese pavilion",
            "open-sided pavilion with traditional columns",
            "traditional tiled pavilion roof as visible in the source",
            "authentic pavilion proportions and timber details",
        ],
        "negative": [
            "pagoda tower",
            "enclosed courtyard house",
            "monumental palace hall",
            "modern gazebo",
        ],
    },

    "Fujian_Hakka_Tulou": {
        "positive": [
            "traditional Fujian Hakka tulou",
            "communal Hakka earthen dwelling",
            "preserve the original circular or square plan visible in the source",
            "authentic rammed earth, brick or masonry walls as visible",
        ],
        "negative": [
            "pagoda tower",
            "stilt house",
            "palace hall",
            "high-rise apartment building",
        ],
    },

    "Guangxi_Ganlan_Style_Stilt_Houses": {
        "positive": [
            "traditional Guangxi Ganlan-style stilt house",
            "traditional elevated timber dwelling",
            "preserve the visible stilts, raised floor and timber structure",
            "authentic regional stilt-house details",
        ],
        "negative": [
            "ground-level masonry courtyard house",
            "stone arch bridge",
            "palace hall",
            "modern apartment building",
        ],
    },

    "Memorial_Archway": {
        "positive": [
            "traditional Chinese memorial archway",
            "Chinese paifang ceremonial gateway",
            "preserve the original number and arrangement of openings",
            "authentic stone, brick or timber archway details as visible",
        ],
        "negative": [
            "pagoda tower",
            "ordinary house facade",
            "bridge",
            "modern billboard structure",
        ],
    },

    "Shanxi_Cave_Dwellings": {
        "positive": [
            "traditional Shanxi yaodong cave dwelling",
            "earth-sheltered vernacular architecture",
            "preserve the visible arched cave openings",
            "authentic local earth, brick and stone surfaces as visible",
        ],
        "negative": [
            "multi-story tower",
            "palace hall",
            "stilt house",
            "freestanding pavilion",
        ],
    },

    "Traditional_Opera_Stage": {
        "positive": [
            "traditional Chinese opera stage",
            "raised performance platform and traditional stage pavilion",
            "preserve the visible open stage front and roof details",
            "authentic traditional theater architecture",
        ],
        "negative": [
            "pagoda tower",
            "memorial archway",
            "modern theater stage",
            "western proscenium theater",
        ],
    },

    "Yunnan_one_seal_Courtyard_Houses": {
        "positive": [
            "traditional Yunnan Yikeyin one-seal courtyard house",
            "compact traditional courtyard residence",
            "preserve the original courtyard and surrounding room arrangement",
            "authentic regional timber, brick and earth details as visible",
        ],
        "negative": [
            "Beijing siheyuan",
            "Fujian tulou",
            "pagoda tower",
            "stilt house",
        ],
    },
}

# Global quality terms are disabled to isolate the effect of architecture-class prompts.
GLOBAL_QUALITY_PREFIX = []

# ============================================================
# Base interrogator class
# ============================================================

class Interrogator:

    @staticmethod
    def postprocess_tags(
            tags: Dict[str, float],
            threshold=0.35,
            additional_tags: List[str] = None,
            exclude_tags: List[str] = None,
            sort_by_alphabetical_order=False,
            add_confident_as_weight=False,
            replace_underscore=False,
            replace_underscore_excludes: List[str] = None,
            escape_tag=False
    ) -> Dict[str, float]:

        if additional_tags is None:
            additional_tags = []

        if exclude_tags is None:
            exclude_tags = []

        if replace_underscore_excludes is None:
            replace_underscore_excludes = []

        # Additional user-provided positive tags.
        for tag in additional_tags:
            tags[tag] = 1.0

        tags = {
            tag: confidence
            for tag, confidence in sorted(
                tags.items(),
                key=lambda item: item[
                    0 if sort_by_alphabetical_order else 1
                ],
                reverse=not sort_by_alphabetical_order
            )
            if confidence >= threshold
            and tag not in exclude_tags
        }

        new_tags = []

        for tag in list(tags.keys()):
            new_tag = tag

            if (
                    replace_underscore
                    and tag not in replace_underscore_excludes
            ):
                new_tag = new_tag.replace("_", " ")

            if escape_tag:
                new_tag = tag_escape_pattern.sub(
                    r"\\\1",
                    new_tag
                )

            if add_confident_as_weight:
                new_tag = f"({new_tag}:{tags[tag]:.4f})"

            new_tags.append((new_tag, tags[tag]))

        return dict(new_tags)

    @staticmethod
    def format_prompt_sections(
            positive_tags,
            negative_tags=None,
            threshold=0.35
    ) -> str:
        """
        Format positive tags and negative prompts as separate text blocks.

        positive_tags may be a dictionary, list, or comma-separated string.
        negative_tags may be a list or comma-separated string.
        """

        if negative_tags is None:
            negative_tags = []

        positive_terms = []

        if isinstance(positive_tags, dict):
            ranked_tags = []

            for tag, score in positive_tags.items():
                try:
                    score = float(score)
                except (TypeError, ValueError):
                    continue

                if score < threshold:
                    continue

                term = " ".join(
                    str(tag).replace("_", " ").strip().split()
                )

                if term:
                    ranked_tags.append((score, term))

            ranked_tags.sort(
                key=lambda item: item[0],
                reverse=True
            )

            positive_terms = [
                term
                for _, term in ranked_tags
            ]

        elif isinstance(positive_tags, str):
            positive_terms = [
                term.strip()
                for term in positive_tags.split(",")
                if term.strip()
            ]

        elif positive_tags is not None:
            try:
                positive_terms = [
                    str(term).strip()
                    for term in positive_tags
                    if str(term).strip()
                ]
            except TypeError:
                positive_terms = []

        if isinstance(negative_tags, str):
            negative_terms = [
                term.strip()
                for term in negative_tags.split(",")
                if term.strip()
            ]
        elif negative_tags is None:
            negative_terms = []
        else:
            try:
                negative_terms = [
                    str(term).strip()
                    for term in negative_tags
                    if str(term).strip()
                ]
            except TypeError:
                negative_terms = []

        def normalize(term):
            return " ".join(
                str(term).replace("_", " ").strip().split()
            ).casefold()

        unique_positive = []
        seen_positive = set()

        for term in positive_terms:
            normalized = normalize(term)

            if not normalized or normalized in seen_positive:
                continue

            seen_positive.add(normalized)
            unique_positive.append(term)

        unique_negative = []
        seen_negative = set()

        for term in negative_terms:
            term = " ".join(str(term).strip().split())
            normalized = normalize(term)

            if not normalized or normalized in seen_negative:
                continue

            seen_negative.add(normalized)
            unique_negative.append(term)

        positive_text = ", ".join(unique_positive) or "(empty)"
        negative_text = ", ".join(unique_negative) or "(none)"

        return (
            f"positive: {positive_text}\n"
            f"negative: {negative_text}"
        )

    def __init__(self, name: str) -> None:
        self.name = name
        self.last_prompt_text = ""

    def load(self):
        raise NotImplementedError()

    def unload(self) -> bool:
        unloaded = False

        if hasattr(self, "model") and self.model is not None:
            del self.model
            self.model = None
            unloaded = True

            print(f"Unloaded {self.name}")

        if hasattr(self, "tags"):
            del self.tags

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        return unloaded

    def interrogate(
            self,
            image: Image.Image
    ) -> Tuple[Dict[str, float], Dict[str, float]]:
        raise NotImplementedError()

# ============================================================
# WD14 ONNX model
# ============================================================

class WaifuDiffusionInterrogator(Interrogator):

    def __init__(
            self,
            name: str,
            model_path="model.onnx",
            tags_path="selected_tags.csv",
            **kwargs
    ) -> None:

        super().__init__(name)

        self.model_path = model_path
        self.tags_path = tags_path
        self.kwargs = kwargs

        self.model = None
        self.tags = None

    def download(self) -> Tuple[os.PathLike, os.PathLike]:
        local_dir = Path(__file__).resolve().parents[3] / "models" / "wd14_tagger"

        model_path = local_dir / self.model_path
        tags_path = local_dir / self.tags_path

        if not model_path.exists():
            raise FileNotFoundError(
                f"WD14 model file not found: {model_path}"
            )

        if not tags_path.exists():
            raise FileNotFoundError(
                f"WD14 tag file not found: {tags_path}"
            )

        print(f"[WD14] Using local ONNX model: {model_path}")
        print(f"[WD14] Using local tag CSV: {tags_path}")

        return model_path, tags_path

    def load(self) -> None:
        model_path, tags_path = self.download()

        from launch import is_installed, run_pip

        if not is_installed("onnxruntime"):
            package = os.environ.get(
                "ONNXRUNTIME_PACKAGE",
                "onnxruntime-gpu"
            )

            run_pip(
                f"install {package}",
                "onnxruntime"
            )

        import onnxruntime
        from onnxruntime import InferenceSession

        available_providers = (
            onnxruntime.get_available_providers()
        )

        if use_cpu:
            providers = ["CPUExecutionProvider"]
        elif "CUDAExecutionProvider" in available_providers:
            providers = [
                "CUDAExecutionProvider",
                "CPUExecutionProvider",
            ]
        else:
            providers = ["CPUExecutionProvider"]

        print(f"[WD14] ONNX providers: {providers}")

        self.model = InferenceSession(
            str(model_path),
            providers=providers
        )

        self.tags = pd.read_csv(tags_path)

        print(f"[WD14] Loaded model successfully: {model_path}")

    def interrogate(
            self,
            image: Image.Image
    ) -> Tuple[Dict[str, float], Dict[str, float]]:

        if self.model is None:
            self.load()

        input_info = self.model.get_inputs()[0]
        input_shape = input_info.shape
        height = input_shape[1]

        if not isinstance(height, int):
            height = 448

        image = image.convert("RGBA")

        white_image = Image.new(
            "RGBA",
            image.size,
            "WHITE"
        )

        white_image.paste(
            image,
            mask=image
        )

        image = white_image.convert("RGB")
        image = np.asarray(image)
        image = image[:, :, ::-1]

        from . import dbimutils

        image = dbimutils.make_square(
            image,
            height
        )

        image = dbimutils.smart_resize(
            image,
            height
        )

        image = image.astype(np.float32)
        image = np.expand_dims(image, 0)

        input_name = self.model.get_inputs()[0].name
        output_name = self.model.get_outputs()[0].name

        confidences = self.model.run(
            [output_name],
            {input_name: image}
        )[0]

        tags = self.tags[["name"]].copy()
        tags["confidence"] = confidences[0]

        ratings = dict(tags[:4].values)
        normal_tags = dict(tags[4:].values)

        return ratings, normal_tags

# ============================================================
# ConvNeXtV2 architectural-style classifier
# ============================================================

class ArchStyleCNNInterrogator(Interrogator):

    def __init__(
            self,
            model_path,
            class_names,
            backbone="convnextv2_tiny",
            name=None
    ):

        if name is None:
            name = f"ArchStyle_CNN_{len(class_names)}classes"

        super().__init__(name)

        self.model_path = Path(model_path)
        self.class_names = list(class_names)
        self.backbone = backbone

        self.model = None
        self.actual_backbone = None

        self.device = torch.device(
            "cuda"
            if torch.cuda.is_available() and not use_cpu
            else "cpu"
        )

    @staticmethod
    def _invoke_raw_loader(loader, path_str: str):
        """
        Call a PyTorch loader that is not wrapped by WebUI safe.load.
        """

        try:
            return loader(
                path_str,
                map_location="cpu",
                weights_only=False,
            )
        except TypeError as error:
            error_text = str(error)

            if (
                    "weights_only" not in error_text
                    and "unexpected keyword" not in error_text
            ):
                raise

            return loader(
                path_str,
                map_location="cpu",
            )

    def _get_raw_torch_loaders(self):
        """
        Find a loader that does not call modules.safe.load or load_with_extra.
        """

        from modules import safe

        safe_wrappers = set()

        for function_name in (
            "load",
            "load_with_extra",
        ):
            function = getattr(
                safe,
                function_name,
                None
            )

            if callable(function):
                safe_wrappers.add(id(function))

        candidates = [
            (
                "torch.serialization.load",
                getattr(
                    getattr(torch, "serialization", None),
                    "load",
                    None
                ),
            ),
            (
                "modules.safe.unsafe_torch_load",
                getattr(
                    safe,
                    "unsafe_torch_load",
                    None
                ),
            ),
            (
                "modules.safe.load_without_extra",
                getattr(
                    safe,
                    "load_without_extra",
                    None
                ),
            ),
        ]

        loaders = []
        seen_ids = set()

        for label, loader in candidates:
            if not callable(loader):
                continue

            loader_id = id(loader)

            if loader_id in safe_wrappers:
                continue

            if loader_id in seen_ids:
                continue

            seen_ids.add(loader_id)
            loaders.append((label, loader))

        return loaders

    def _load_checkpoint(self):
        path_str = str(self.model_path)

        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"CNN model file not found: {path_str}"
            )

        loaders = self._get_raw_torch_loaders()

        if not loaders:
            raise RuntimeError(
                "No PyTorch loader outside modules.safe was found."
            )

        errors = []

        for loader_name, loader in loaders:
            print()
            print(
                f"[CNN] Trying raw PyTorch loader: {loader_name}"
            )
            print(f"[CNN] Loading checkpoint: {path_str}")

            try:
                checkpoint = self._invoke_raw_loader(
                    loader,
                    path_str
                )

                if checkpoint is None:
                    errors.append(f"{loader_name} returned None")
                    continue

                print(f"[CNN] checkpoint type: {type(checkpoint)}")

                if isinstance(checkpoint, dict):
                    print(
                        "[CNN] checkpoint keys: "
                        f"{list(checkpoint.keys())[:20]}"
                    )

                return checkpoint

            except Exception as error:
                errors.append(
                    f"{loader_name} failed: {error}"
                )

                print(
                    f"[CNN] {loader_name} failed to load: {error}"
                )

        error_details = "\n".join(
            f"  - {item}"
            for item in errors
        )

        raise RuntimeError(
            "All unwrapped PyTorch loaders failed to read the checkpoint:\n"
            f"{error_details}"
        )

    def _extract_state_dict(self, checkpoint):
        if checkpoint is None:
            raise RuntimeError(
                f"Checkpoint is None; cannot extract weights: {self.model_path}"
            )

        if not isinstance(checkpoint, dict):
            if hasattr(checkpoint, "state_dict"):
                print(
                    "[CNN] Full model object detected; calling state_dict()."
                )
                state_dict = checkpoint.state_dict()
            else:
                raise RuntimeError(
                    f"Unsupported model format: {type(checkpoint)}"
                )
        else:
            state_dict = None

            for key in (
                "model",
                "model_state_dict",
                "state_dict",
                "weights",
            ):
                candidate = checkpoint.get(key)

                if isinstance(candidate, dict):
                    state_dict = candidate
                    print(
                        f"[CNN] Extracted weights from checkpoint field '{key}' field."
                    )
                    break

                if hasattr(candidate, "state_dict"):
                    state_dict = candidate.state_dict()
                    print(
                        f"[CNN] Extracted weights from checkpoint field '{key}' model object."
                    )
                    break

            if state_dict is None:
                state_dict = checkpoint
                print(
                    "[CNN] Treating the checkpoint itself as the state_dict."
                )

        if not isinstance(state_dict, dict):
            raise RuntimeError(
                "Could not extract a dictionary state_dict."
            )

        if not state_dict:
            raise RuntimeError(
                "The extracted state_dict is empty."
            )

        clean_state_dict = {}

        for key, value in state_dict.items():
            key = str(key)

            while key.startswith("module."):
                key = key[7:]

            clean_state_dict[key] = value

        if not clean_state_dict:
            raise RuntimeError(
                "The cleaned state_dict is empty."
            )

        print(
            f"[CNN] Loaded checkpoint keys: "
            f"{len(clean_state_dict)}"
        )

        return clean_state_dict

    def load(self):
        if self.model is not None:
            return self

        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"Model file not found: {self.model_path}"
            )

        print()
        print(f"Loading {self.name} (CNN) from:")
        print(self.model_path)
        print(
            f"[CNN] File size: "
            f"{self.model_path.stat().st_size} bytes"
        )

        try:
            checkpoint = self._load_checkpoint()
            state_dict = self._extract_state_dict(checkpoint)
        except Exception as error:
            raise RuntimeError(
                f"Failed to read or parse PyTorch model: {error}"
            ) from error

        try:
            import timm
        except ImportError as error:
            raise RuntimeError(
                "The current WebUI Python environment does not have timm installed."
            ) from error

        print(
            f"[CNN] timm version: "
            f"{getattr(timm, '__version__', 'unknown')}"
        )

        model = timm.create_model(
            self.backbone,
            pretrained=False,
            num_classes=len(self.class_names),
        )

        incompatible = model.load_state_dict(
            state_dict,
            strict=False
        )

        if incompatible.missing_keys:
            print(
                f"[CNN] Number of missing keys: "
                f"{len(incompatible.missing_keys)}"
            )
            print(
                f"[CNN] Example missing keys: "
                f"{incompatible.missing_keys[:10]}"
            )

        if incompatible.unexpected_keys:
            print(
                f"[CNN] Number of unexpected keys: "
                f"{len(incompatible.unexpected_keys)}"
            )
            print(
                f"[CNN] Example unexpected keys: "
                f"{incompatible.unexpected_keys[:10]}"
            )

        model = model.to(self.device)
        model.eval()

        self.model = model
        self.actual_backbone = self.backbone

        print()
        print(f"Loaded {self.name} successfully")
        print(f"Backbone: {self.actual_backbone}")
        print(f"Device: {self.device}")
        print(f"[CNN] Class count: {len(self.class_names)}")

        return self

    def unload(self):
        if self.model is not None:
            del self.model
            self.model = None

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            print(f"Unloaded {self.name}")

    def interrogate(
            self,
            image: Image.Image
    ) -> Tuple[Dict[str, float], Dict[str, float]]:

        if self.model is None:
            try:
                self.load()
            except Exception as error:
                print(f"[CNN] Model load failed: {error}")
                return {}, {}

        # This order must match the training configuration.
        preprocess = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

        if image.mode != "RGB":
            image = image.convert("RGB")

        image_tensor = preprocess(image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.model(image_tensor)

            if isinstance(logits, tuple):
                logits = logits[0]

            if isinstance(logits, dict):
                if "logits" in logits:
                    logits = logits["logits"]
                else:
                    logits = list(logits.values())[0]

            if not torch.is_tensor(logits):
                raise RuntimeError(
                    f"CNN output is not a Tensor: {type(logits)}"
                )

            if logits.ndim == 1:
                logits = logits.unsqueeze(0)

            probabilities = torch.nn.functional.softmax(
                logits[0],
                dim=0
            )

        tags = {}

        for index, class_name in enumerate(self.class_names):
            if index < len(probabilities):
                tags[class_name] = float(
                    probabilities[index].item()
                )

        if tags:
            best_name = max(tags, key=tags.get)
            print(
                f"[CNN] Class predictions: "
                f"{best_name} ({tags[best_name]:.6f})"
            )
        else:
            print("[CNN] No class probabilities were produced.")

        return {}, tags

# ============================================================
# Combined WD14 and architectural CNN model
# ============================================================

class CombinedWD14ArchInterrogator(Interrogator):

    def __init__(
            self,
            name,
            primary_name,
            style_name
    ):
        super().__init__(name)

        self.primary_name = primary_name
        self.style_name = style_name

        self.primary_model = None
        self.style_model = None

        self.whitelist_words = dict(CUSTOM_WHITELIST)
        self.remove_words = set(CUSTOM_BLACKLIST)
        self.style_prompts = dict(STYLE_PROMPTS)
        self.quality_prefix = list(GLOBAL_QUALITY_PREFIX)

        # Per-image prompt state.
        self.last_prompt_positive = ""
        self.last_prompt_negative = list(CUSTOM_NEGATIVE_PROMPT)
        self.last_prompt_negative_text = ""
        self.last_prompt_text = ""

    def _ensure_models(self):
        from tagger.utils import interrogators

        if self.primary_model is None:
            self.primary_model = interrogators.get(
                self.primary_name
            )

            if self.primary_model is None:
                raise RuntimeError(
                    f"WD14 interrogator not found: {self.primary_name}"
                )

        if self.style_model is None:
            self.style_model = interrogators.get(
                self.style_name
            )

            if self.style_model is None:
                raise RuntimeError(
                    f"Architectural-style model not found: {self.style_name}"
                )

    def _apply_blacklist(
            self,
            tags: Dict[str, float]
    ) -> Dict[str, float]:
        for word in self.remove_words:
            tags.pop(word, None)

        return tags

    def _format_last_prompts(
            self,
            positive_tags: Dict[str, float]
    ) -> None:
        sections = self.format_prompt_sections(
            positive_tags,
            negative_tags=self.last_prompt_negative
        )

        self.last_prompt_text = sections

        positive_line, _, negative_line = sections.partition("\n")
        self.last_prompt_positive = positive_line.partition(": ")[2]
        self.last_prompt_negative_text = negative_line.partition(": ")[2]

    def interrogate(
            self,
            image: Image.Image
    ) -> Tuple[Dict[str, float], Dict[str, float]]:

        # Reset state for each image to avoid leaking class-specific terms across a batch.
        self.last_prompt_positive = ""
        self.last_prompt_negative = list(CUSTOM_NEGATIVE_PROMPT)
        self.last_prompt_negative_text = ""
        self.last_prompt_text = ""

        ratings = {}
        primary_tags = {}
        style_tags = {}

        try:
            self._ensure_models()
        except Exception as error:
            print(f"[Combined] Failed to initialize model: {error}")

            # Fall back to WD14 if the CNN is unavailable; keep shared negative terms.
            try:
                from tagger.utils import interrogators

                wd_model = interrogators.get(self.primary_name)

                if wd_model is not None:
                    print("[Combined] Falling back to WD14 only.")
                    ratings, primary_tags = wd_model.interrogate(image)

                    if not isinstance(primary_tags, dict):
                        primary_tags = {}

                    primary_tags = self._apply_blacklist(
                        dict(primary_tags)
                    )
                    primary_tags.update(self.whitelist_words)
                    self._format_last_prompts(primary_tags)

                    return ratings, primary_tags

            except Exception as fallback_error:
                print(
                    f"[Combined] WD14 fallback inference failed: "
                    f"{fallback_error}"
                )

            self._format_last_prompts({})
            return {}, {}

        # General WD14 visual tags.
        try:
            ratings, primary_tags = self.primary_model.interrogate(image)

            if not isinstance(primary_tags, dict):
                print("[Combined] WD14 returned a value that is not a tag dictionary.")
                primary_tags = {}

        except Exception as error:
            print(f"[Combined] WD14 inference failed: {error}")
            primary_tags = {}

        # Class probabilities from the architectural classifier.
        try:
            _, returned_style_tags = self.style_model.interrogate(image)

            if isinstance(returned_style_tags, dict):
                style_tags = returned_style_tags
            else:
                print("[Combined] CNN returned a value that is not a class-probability dictionary.")

        except Exception as error:
            print(f"[CNN] Inference failed: {error}")
            style_tags = {}

        # Start with WD14 tags; the classifier only supplies architectural priors.
        merged_tags = dict(primary_tags)

        valid_style_tags = {}

        for key, value in style_tags.items():
            try:
                score = float(value)

                if np.isfinite(score):
                    valid_style_tags[str(key)] = score
            except (TypeError, ValueError):
                continue

        if valid_style_tags:
            ranked_style_tags = sorted(
                valid_style_tags.items(),
                key=lambda item: item[1],
                reverse=True
            )

            if DEBUG_CNN_STYLE:
                print("[CNN] Architectural class probabilities: ")
                for key, value in ranked_style_tags:
                    print(f"  - {key}: {value:.6f}")

            best_style_name, best_score = ranked_style_tags[0]
            second_score = (
                ranked_style_tags[1][1]
                if len(ranked_style_tags) > 1
                else 0.0
            )
            confidence_margin = best_score - second_score

            confident_enough = (
                best_score >= STYLE_MIN_CONFIDENCE
                and confidence_margin >= STYLE_MIN_MARGIN
            )

            print(
                f"[CNN] Predicted class: {best_style_name} "
                f"({best_score:.4f}), "
                f"margin={confidence_margin:.4f}"
            )

            if confident_enough:
                style_prompt = self.style_prompts.get(best_style_name)

                if style_prompt:
                    positive_words = (
                        COMMON_STYLE_POSITIVE
                        + style_prompt.get("positive", [])
                    )
                    negative_words = style_prompt.get("negative", [])

                    # Add classifier results to the positive prompt only at high confidence.
                    for word in positive_words:
                        merged_tags[word] = best_score

                    # Keep class-specific and global negative terms separate.
                    self.last_prompt_negative.extend(negative_words)

                    print(
                        f"[CNN] Applied {best_style_name} class-specific prompts: "
                        f"+{len(positive_words)} positive terms, "
                        f"+{len(negative_words)} class-specific negative terms."
                    )
                else:
                    print(
                        f"[CNN] Class {best_style_name} has no prompt configuration."
                    )
            else:
                print(
                    "[CNN] Classifier confidence or top-class margin is too low; "
                    "class-specific prompt terms were not added."
                )

            if OUTPUT_CNN_STYLE_PROBABILITIES:
                for key, value in valid_style_tags.items():
                    if value >= 0.10:
                        merged_tags[key] = value
        else:
            print("[CNN] No valid architectural classification was returned.")

        # The blocklist filters positive WD14 tags only.
        merged_tags = self._apply_blacklist(merged_tags)

        # Optional global allowlist and quality terms.
        merged_tags.update(self.whitelist_words)

        for quality_word in self.quality_prefix:
            merged_tags[quality_word] = 1.0

        self._format_last_prompts(merged_tags)

        print("[Combined] Positive and negative prompts were generated.")

        return ratings, merged_tags

    def unload(self):
        if self.primary_model is not None:
            self.primary_model.unload()
            self.primary_model = None

        if self.style_model is not None:
            self.style_model.unload()
            self.style_model = None

        if torch.cuda.is_available():
            torch.cuda.empty_cache()