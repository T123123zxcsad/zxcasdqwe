import argparse
import csv
import os
import json
import random
import time
import warnings

from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch.optim import AdamW
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    LinearLR,
    SequentialLR,
)
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm


ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("HF_HUB_CACHE", str(ROOT / "models/hf_hub_cache"))
import timm

warnings.filterwarnings("ignore")


# ============================================================
# 配置
# ============================================================

@dataclass
class ExperimentConfig:
    # 数据目录结构：
    #
    # data_root/
    # ├── train/
    # │   ├── Ancestral_Hall/
    # │   ├── Arch_Bridge/
    # │   └── ...
    # └── test/
    #     ├── Ancestral_Hall/
    #     ├── Arch_Bridge/
    #     └── ...

    data_root: str = str(ROOT / "data/classifier_dataset")
    output_root: str = str(ROOT / "reproduced/classifier")

    # 可选模式：
    # single       单独训练一个模型
    # baselines    运行基础模型对比实验
    # ablations    运行 ConvNeXt V2-Tiny 训练策略消融实验
    # all          运行基础模型和 ConvNeXt V2-Tiny 消融实验
    # report_only  读取已有结果并重新生成报告和损失曲线
    run_mode: str = "all"

    single_model: str = "convnextv2_tiny"

    input_size: int = 224
    num_classes: Optional[int] = 12

    num_epochs: int = 50
    batch_size: int = 32

    learning_rate_head: float = 1e-3
    learning_rate_backbone: float = 3e-5
    weight_decay: float = 0.05

    warmup_epochs: int = 5
    warmup_start_factor: float = 0.1

    num_workers: int = 0
    prefetch_factor: int = 2
    persistent_workers: bool = False
    pin_memory: bool = True

    use_amp: bool = True

    ema_decay: float = 0.999
    label_smoothing: float = 0.05

    use_random_resized_crop: bool = True
    use_horizontal_flip: bool = True
    use_color_jitter: bool = True
    use_random_erasing: bool = True
    random_erasing_probability: float = 0.20

    use_tta: bool = False

    save_confusion_matrix_figure: bool = True
    save_full_checkpoint: bool = True

    # 损失曲线设置
    save_loss_curve_figure: bool = True
    save_combined_loss_curve: bool = True
    loss_curve_moving_average_window: int = 5

    seed: int = 42


CONFIG = ExperimentConfig()


# ============================================================
# 类别名称
# ============================================================

EXPECTED_CLASS_NAMES = [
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


# ============================================================
# 模型和实验设置
# ============================================================

BASELINE_MODELS: Dict[str, str] = {
    "resnet50": "resnet50",
    "efficientnet_b0": "efficientnet_b0",
    "vit_base": "vit_base_patch16_224",
    "swin_tiny": "swin_tiny_patch4_window7_224",
    "convnextv2_tiny": "convnextv2_tiny",
}


# 消融实验固定使用 ConvNeXt V2-Tiny，
# 仅改变数据增强、标签平滑和 EMA 策略。
ABLATION_EXPERIMENTS: Dict[str, Dict[str, Any]] = {
    "convnextv2_tiny_full": {
        "model_name": "convnextv2_tiny",
        "pretrained": True,
        "use_augmentation": True,
        "use_label_smoothing": True,
        "use_ema": True,
    },
    "convnextv2_tiny_no_augmentation": {
        "model_name": "convnextv2_tiny",
        "pretrained": True,
        "use_augmentation": False,
        "use_label_smoothing": True,
        "use_ema": True,
    },
    "convnextv2_tiny_no_label_smoothing": {
        "model_name": "convnextv2_tiny",
        "pretrained": True,
        "use_augmentation": True,
        "use_label_smoothing": False,
        "use_ema": True,
    },
    "convnextv2_tiny_no_ema": {
        "model_name": "convnextv2_tiny",
        "pretrained": True,
        "use_augmentation": True,
        "use_label_smoothing": True,
        "use_ema": False,
    },
    "convnextv2_tiny_plain": {
        "model_name": "convnextv2_tiny",
        "pretrained": True,
        "use_augmentation": False,
        "use_label_smoothing": False,
        "use_ema": False,
    },
    "swin_tiny_full": {
        "model_name": "swin_tiny",
        "pretrained": True,
        "use_augmentation": True,
        "use_label_smoothing": True,
        "use_ema": True,
    },
    "swin_tiny_no_augmentation": {
        "model_name": "swin_tiny",
        "pretrained": True,
        "use_augmentation": False,
        "use_label_smoothing": True,
        "use_ema": True,
    },
    "swin_tiny_no_label_smoothing": {
        "model_name": "swin_tiny",
        "pretrained": True,
        "use_augmentation": True,
        "use_label_smoothing": False,
        "use_ema": True,
    },
    "swin_tiny_no_ema": {
        "model_name": "swin_tiny",
        "pretrained": True,
        "use_augmentation": True,
        "use_label_smoothing": True,
        "use_ema": False,
    },
    "swin_tiny_plain": {
        "model_name": "swin_tiny",
        "pretrained": True,
        "use_augmentation": False,
        "use_label_smoothing": False,
        "use_ema": False,
    },
}


# ============================================================
# 基础工具
# ============================================================

def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def choose_device() -> torch.device:
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"[Device] {device}")

    if device.type == "cuda":
        print(
            "[Device] GPU: "
            f"{torch.cuda.get_device_name(0)}"
        )

    return device


def ensure_directory(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def save_json(
    data: Dict[str, Any],
    path: Path,
) -> None:
    ensure_directory(path.parent)

    with open(path, "w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            ensure_ascii=False,
            indent=2,
        )


def load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def save_rows_csv(
    rows: List[Dict[str, Any]],
    path: Path,
) -> None:
    if not rows:
        return

    ensure_directory(path.parent)

    with open(
        path,
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(rows[0].keys()),
        )
        writer.writeheader()
        writer.writerows(rows)


def create_grad_scaler(enabled: bool):
    try:
        return torch.amp.GradScaler(
            "cuda",
            enabled=enabled,
        )
    except Exception:
        from torch.cuda.amp import GradScaler

        return GradScaler(enabled=enabled)


def autocast_context(
    device: torch.device,
    enabled: bool,
):
    if device.type == "cuda":
        return torch.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=enabled,
        )

    from contextlib import nullcontext

    return nullcontext()


# ============================================================
# 数据集和数据变换
# ============================================================

def build_transforms(
    config: ExperimentConfig,
    use_augmentation: bool,
):
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    if use_augmentation:
        train_ops = []

        if config.use_random_resized_crop:
            train_ops.append(
                transforms.RandomResizedCrop(
                    config.input_size,
                    scale=(0.75, 1.0),
                    ratio=(0.85, 1.15),
                )
            )
        else:
            train_ops.append(
                transforms.Resize(
                    (
                        config.input_size,
                        config.input_size,
                    )
                )
            )

        if config.use_horizontal_flip:
            train_ops.append(
                transforms.RandomHorizontalFlip(p=0.5)
            )

        if config.use_color_jitter:
            train_ops.append(
                transforms.ColorJitter(
                    brightness=0.20,
                    contrast=0.20,
                    saturation=0.15,
                    hue=0.03,
                )
            )

        train_ops.extend([
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])

        if config.use_random_erasing:
            train_ops.append(
                transforms.RandomErasing(
                    p=config.random_erasing_probability,
                    scale=(0.02, 0.20),
                    ratio=(0.3, 3.3),
                    value="random",
                )
            )

        train_transform = transforms.Compose(train_ops)

    else:
        train_transform = transforms.Compose([
            transforms.Resize(
                (
                    config.input_size,
                    config.input_size,
                )
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ])

    test_transform = transforms.Compose([
        transforms.Resize(
            (
                config.input_size,
                config.input_size,
            )
        ),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
    ])

    return train_transform, test_transform


def validate_class_names(class_names: List[str]) -> None:
    if class_names == EXPECTED_CLASS_NAMES:
        print("[Data] 12 类别名称和排序校验通过。")
        return

    message = [
        "数据集的类别名称或排序与预设 12 类不一致。",
        "",
        "ImageFolder 会按文件夹名称的字母顺序建立标签索引。",
        "",
        "当前读取到的类别：",
    ]

    for index, name in enumerate(class_names):
        message.append(f"  {index}: {name}")

    message.append("")
    message.append("预期类别：")

    for index, name in enumerate(EXPECTED_CLASS_NAMES):
        message.append(f"  {index}: {name}")

    raise RuntimeError("\n".join(message))


def create_datasets(
    config: ExperimentConfig,
    use_augmentation: bool,
):
    data_root = Path(config.data_root)
    train_dir = data_root / "train"
    test_dir = data_root / "test"

    if not train_dir.exists():
        raise FileNotFoundError(
            f"训练集目录不存在：{train_dir}"
        )

    if not test_dir.exists():
        raise FileNotFoundError(
            f"测试集目录不存在：{test_dir}"
        )

    train_transform, test_transform = build_transforms(
        config,
        use_augmentation,
    )

    train_dataset = datasets.ImageFolder(
        str(train_dir),
        transform=train_transform,
    )

    test_dataset = datasets.ImageFolder(
        str(test_dir),
        transform=test_transform,
    )

    if train_dataset.class_to_idx != test_dataset.class_to_idx:
        raise RuntimeError(
            "train 和 test 的类别映射不一致：\n"
            f"train: {train_dataset.class_to_idx}\n"
            f"test: {test_dataset.class_to_idx}"
        )

    validate_class_names(train_dataset.classes)

    print(f"[Data] train: {len(train_dataset)}")
    print(f"[Data] test: {len(test_dataset)}")
    print("[Data] classes:")

    for index, class_name in enumerate(train_dataset.classes):
        print(f"  {index:02d}: {class_name}")

    return train_dataset, test_dataset


def get_class_counts(
    dataset,
    num_classes: int,
) -> List[int]:
    counts = np.bincount(
        np.asarray(dataset.targets, dtype=np.int64),
        minlength=num_classes,
    )

    return counts.astype(int).tolist()


def create_dataloaders(
    config: ExperimentConfig,
    train_dataset,
    test_dataset,
    device: torch.device,
):
    loader_kwargs = {
        "batch_size": config.batch_size,
        "num_workers": config.num_workers,
        "pin_memory": (
            config.pin_memory
            and device.type == "cuda"
        ),
    }

    if config.num_workers > 0:
        loader_kwargs["persistent_workers"] = (
            config.persistent_workers
        )
        loader_kwargs["prefetch_factor"] = (
            config.prefetch_factor
        )

    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        drop_last=False,
        **loader_kwargs,
    )

    test_loader = DataLoader(
        test_dataset,
        shuffle=False,
        drop_last=False,
        **loader_kwargs,
    )

    return train_loader, test_loader


# ============================================================
# 模型、优化器和学习率调度
# ============================================================

def build_model(
    model_name: str,
    num_classes: int,
    pretrained: bool,
):
    # timm's registered name is the full descriptor, not the short "swin_tiny".
    if model_name == "swin_tiny":
        model_name = "swin_tiny_patch4_window7_224"

    print(
        f"[Model] {model_name}, "
        f"pretrained={pretrained}"
    )

    try:
        return timm.create_model(
            model_name,
            pretrained=pretrained,
            num_classes=num_classes,
        )
    except Exception as error:
        raise RuntimeError(
            f"模型创建失败：{model_name}\n"
            "请检查 timm 模型名称和本地预训练权重缓存。\n"
            f"原始错误：{error}"
        ) from error


def get_classifier_module(model: nn.Module):
    try:
        classifier = model.get_classifier()

        if isinstance(classifier, nn.Module):
            return classifier
    except Exception:
        pass

    for name in (
        "head",
        "fc",
        "classifier",
        "last_linear",
    ):
        module = getattr(model, name, None)

        if isinstance(module, nn.Module):
            return module

    return None


def get_parameter_groups(model: nn.Module):
    classifier = get_classifier_module(model)

    if classifier is None:
        raise RuntimeError("无法识别模型分类头。")

    classifier_ids = {
        id(parameter)
        for parameter in classifier.parameters()
    }

    backbone_parameters = []
    head_parameters = []

    for parameter in model.parameters():
        if id(parameter) in classifier_ids:
            head_parameters.append(parameter)
        else:
            backbone_parameters.append(parameter)

    if not head_parameters:
        raise RuntimeError("分类头参数为空。")

    return backbone_parameters, head_parameters


def create_optimizer(
    model: nn.Module,
    config: ExperimentConfig,
):
    backbone_parameters, head_parameters = (
        get_parameter_groups(model)
    )

    return AdamW(
        [
            {
                "params": backbone_parameters,
                "lr": config.learning_rate_backbone,
            },
            {
                "params": head_parameters,
                "lr": config.learning_rate_head,
            },
        ],
        weight_decay=config.weight_decay,
    )


def create_scheduler(
    optimizer,
    config: ExperimentConfig,
):
    warmup_epochs = min(
        config.warmup_epochs,
        max(0, config.num_epochs - 1),
    )

    if warmup_epochs > 0:
        warmup_scheduler = LinearLR(
            optimizer,
            start_factor=config.warmup_start_factor,
            end_factor=1.0,
            total_iters=warmup_epochs,
        )

        cosine_scheduler = CosineAnnealingLR(
            optimizer,
            T_max=max(
                1,
                config.num_epochs - warmup_epochs,
            ),
            eta_min=1e-6,
        )

        return SequentialLR(
            optimizer,
            schedulers=[
                warmup_scheduler,
                cosine_scheduler,
            ],
            milestones=[warmup_epochs],
        )

    return CosineAnnealingLR(
        optimizer,
        T_max=max(1, config.num_epochs),
        eta_min=1e-6,
    )


# ============================================================
# EMA
# ============================================================

class ModelEMA:
    def __init__(
        self,
        model: nn.Module,
        decay: float,
    ):
        self.decay = decay
        self.shadow = {}
        self.backup = {}

        for name, parameter in model.named_parameters():
            self.shadow[name] = parameter.detach().clone()

    @torch.no_grad()
    def update(self, model: nn.Module):
        for name, parameter in model.named_parameters():
            if name not in self.shadow:
                self.shadow[name] = parameter.detach().clone()
                continue

            self.shadow[name].mul_(self.decay)
            self.shadow[name].add_(
                parameter.detach(),
                alpha=1.0 - self.decay,
            )

    @torch.no_grad()
    def apply_shadow(self, model: nn.Module):
        self.backup = {}

        for name, parameter in model.named_parameters():
            if name not in self.shadow:
                continue

            self.backup[name] = parameter.detach().clone()
            parameter.data.copy_(self.shadow[name].data)

    @torch.no_grad()
    def restore(self, model: nn.Module):
        for name, parameter in model.named_parameters():
            if name in self.backup:
                parameter.data.copy_(self.backup[name].data)

        self.backup = {}

    def state_dict(self):
        return {
            name: value.detach().cpu().clone()
            for name, value in self.shadow.items()
        }


# ============================================================
# 训练和测试
# ============================================================

def create_criterion(
    config: ExperimentConfig,
    use_label_smoothing: bool,
):
    smoothing = (
        config.label_smoothing
        if use_label_smoothing
        else 0.0
    )

    return nn.CrossEntropyLoss(
        label_smoothing=smoothing
    )


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer,
    criterion,
    scaler,
    ema: Optional[ModelEMA],
    device: torch.device,
    config: ExperimentConfig,
    epoch: int,
):
    model.train()

    total_loss = 0.0
    total_samples = 0
    correct = 0

    progress = tqdm(
        loader,
        desc=f"Train {epoch}/{config.num_epochs}",
        leave=False,
        ncols=110,
    )

    for images, labels in progress:
        images = images.to(
            device,
            non_blocking=True,
        )
        labels = labels.to(
            device,
            non_blocking=True,
        )

        optimizer.zero_grad(set_to_none=True)

        with autocast_context(
            device,
            config.use_amp and device.type == "cuda",
        ):
            outputs = model(images)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        if ema is not None:
            ema.update(model)

        predictions = outputs.argmax(dim=1)
        batch_size = labels.size(0)

        correct += int(
            (predictions == labels).sum().item()
        )
        total_samples += batch_size
        total_loss += float(loss.item()) * batch_size

        progress.set_postfix({
            "loss": f"{loss.item():.4f}",
            "acc": (
                f"{correct / max(1, total_samples):.4f}"
            ),
        })

    return {
        "loss": total_loss / max(1, total_samples),
        "accuracy": correct / max(1, total_samples),
    }


@torch.no_grad()
def predict(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_tta: bool,
):
    model.eval()

    all_labels = []
    all_predictions = []
    all_probabilities = []

    for images, labels in tqdm(
        loader,
        desc="Test",
        leave=False,
        ncols=110,
    ):
        images = images.to(
            device,
            non_blocking=True,
        )
        labels = labels.to(
            device,
            non_blocking=True,
        )

        outputs = model(images)

        if use_tta:
            flipped_images = torch.flip(
                images,
                dims=[3],
            )
            flipped_outputs = model(flipped_images)
            outputs = (outputs + flipped_outputs) / 2.0

        probabilities = torch.softmax(outputs, dim=1)
        predictions = probabilities.argmax(dim=1)

        all_labels.extend(
            labels.cpu().numpy().tolist()
        )
        all_predictions.extend(
            predictions.cpu().numpy().tolist()
        )
        all_probabilities.append(
            probabilities.cpu().numpy()
        )

    if not all_probabilities:
        raise RuntimeError("测试集为空，无法生成预测结果。")

    return (
        np.asarray(all_labels, dtype=np.int64),
        np.asarray(all_predictions, dtype=np.int64),
        np.concatenate(
            all_probabilities,
            axis=0,
        ).astype(np.float32),
    )


@torch.no_grad()
def calculate_loss(
    model: nn.Module,
    loader: DataLoader,
    criterion,
    device: torch.device,
):
    model.eval()

    total_loss = 0.0
    total_samples = 0

    for images, labels in loader:
        images = images.to(
            device,
            non_blocking=True,
        )
        labels = labels.to(
            device,
            non_blocking=True,
        )

        with autocast_context(
            device,
            device.type == "cuda",
        ):
            outputs = model(images)
            loss = criterion(outputs, labels)

        total_loss += float(loss.item()) * labels.size(0)
        total_samples += labels.size(0)

    return total_loss / max(1, total_samples)


# ============================================================
# 分类指标
# ============================================================

def calculate_metrics(
    labels: np.ndarray,
    predictions: np.ndarray,
    class_names: List[str],
):
    label_indices = list(range(len(class_names)))

    accuracy = accuracy_score(labels, predictions)

    precision, recall, f1, support = (
        precision_recall_fscore_support(
            labels,
            predictions,
            labels=label_indices,
            average=None,
            zero_division=0,
        )
    )

    (
        weighted_precision,
        weighted_recall,
        weighted_f1,
        _,
    ) = precision_recall_fscore_support(
        labels,
        predictions,
        labels=label_indices,
        average="weighted",
        zero_division=0,
    )

    per_class = []

    for index, class_name in enumerate(class_names):
        per_class.append({
            "class_index": int(index),
            "class_name": class_name,
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "accuracy": float(recall[index]),
            "support": int(support[index]),
        })

    return {
        "accuracy": float(accuracy),
        "macro_precision": float(np.mean(precision)),
        "macro_recall": float(np.mean(recall)),
        "macro_f1": float(np.mean(f1)),
        "weighted_precision": float(weighted_precision),
        "weighted_recall": float(weighted_recall),
        "weighted_f1": float(weighted_f1),
        "per_class": per_class,
    }


def print_per_class_metrics(
    experiment_name: str,
    metrics: Dict[str, Any],
) -> None:
    print()
    print("=" * 118)
    print(f"{experiment_name}：每类测试集分类指标")
    print("=" * 118)

    print(
        f"{'Index':<7}"
        f"{'Class':<43}"
        f"{'Precision':>12}"
        f"{'Recall':>12}"
        f"{'F1-score':>12}"
        f"{'Support':>10}"
    )

    for row in metrics["per_class"]:
        print(
            f"{row['class_index']:<7}"
            f"{row['class_name']:<43}"
            f"{row['precision']:>12.4f}"
            f"{row['recall']:>12.4f}"
            f"{row['f1']:>12.4f}"
            f"{row['support']:>10}"
        )

    print("-" * 118)

    print(
        f"{'Macro average':<50}"
        f"{metrics['macro_precision']:>12.4f}"
        f"{metrics['macro_recall']:>12.4f}"
        f"{metrics['macro_f1']:>12.4f}"
    )

    print(
        f"{'Weighted average':<50}"
        f"{metrics['weighted_precision']:>12.4f}"
        f"{metrics['weighted_recall']:>12.4f}"
        f"{metrics['weighted_f1']:>12.4f}"
    )

    print(
        f"{'Overall accuracy':<50}"
        f"{metrics['accuracy']:>12.4f}"
    )

    print("=" * 118)


# ============================================================
# 混淆矩阵
# ============================================================

def plot_confusion_matrix(
    matrix: np.ndarray,
    class_names: List[str],
    path: Path,
    normalized: bool,
):
    figure_size = max(
        8,
        min(24, len(class_names) * 0.85),
    )

    figure, axis = plt.subplots(
        figsize=(figure_size, figure_size),
        dpi=220,
    )

    image = axis.imshow(
        matrix,
        interpolation="nearest",
        cmap=plt.cm.Blues,
    )

    figure.colorbar(image, ax=axis)

    axis.set_title(
        "Normalized Confusion Matrix"
        if normalized
        else "Confusion Matrix"
    )

    indices = np.arange(len(class_names))

    axis.set_xticks(indices)
    axis.set_xticklabels(
        class_names,
        rotation=75,
        ha="right",
        fontsize=7,
    )

    axis.set_yticks(indices)
    axis.set_yticklabels(class_names, fontsize=7)

    threshold = (
        matrix.max() / 2.0
        if matrix.size
        else 0.0
    )

    for row_index in range(matrix.shape[0]):
        for column_index in range(matrix.shape[1]):
            value = matrix[row_index, column_index]

            text = (
                f"{value:.2f}"
                if normalized
                else str(int(value))
            )

            axis.text(
                column_index,
                row_index,
                text,
                ha="center",
                va="center",
                fontsize=6,
                color=(
                    "white"
                    if value > threshold
                    else "black"
                ),
            )

    axis.set_ylabel("True label")
    axis.set_xlabel("Predicted label")
    figure.tight_layout()

    ensure_directory(path.parent)
    figure.savefig(path, bbox_inches="tight")
    plt.close(figure)


def save_confusion_matrix(
    labels: np.ndarray,
    predictions: np.ndarray,
    class_names: List[str],
    output_dir: Path,
    save_figure: bool,
):
    ensure_directory(output_dir)

    num_classes = len(class_names)

    matrix = confusion_matrix(
        labels,
        predictions,
        labels=list(range(num_classes)),
    )

    np.save(
        output_dir / "confusion_matrix.npy",
        matrix,
    )

    with open(
        output_dir / "confusion_matrix.csv",
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        writer = csv.writer(file)
        writer.writerow(["true_predicted"] + class_names)

        for class_name, row in zip(class_names, matrix):
            writer.writerow([class_name] + row.tolist())

    row_sums = matrix.sum(axis=1, keepdims=True)

    normalized_matrix = np.divide(
        matrix.astype(np.float64),
        row_sums,
        out=np.zeros_like(matrix, dtype=np.float64),
        where=row_sums != 0,
    )

    np.save(
        output_dir / "confusion_matrix_normalized.npy",
        normalized_matrix,
    )

    with open(
        output_dir / "confusion_matrix_normalized.csv",
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        writer = csv.writer(file)
        writer.writerow(["true_predicted"] + class_names)

        for class_name, row in zip(
            class_names,
            normalized_matrix,
        ):
            writer.writerow(
                [class_name]
                + [f"{value:.6f}" for value in row]
            )

    if save_figure:
        plot_confusion_matrix(
            matrix,
            class_names,
            output_dir / "confusion_matrix.png",
            normalized=False,
        )

        plot_confusion_matrix(
            normalized_matrix,
            class_names,
            output_dir / "confusion_matrix_normalized.png",
            normalized=True,
        )


# ============================================================
# 结果保存和损失曲线
# ============================================================

def save_per_class_metrics(
    metrics: Dict[str, Any],
    path: Path,
) -> None:
    fields = [
        "class_index",
        "class_name",
        "precision",
        "recall",
        "f1",
        "accuracy",
        "support",
    ]

    ensure_directory(path.parent)

    with open(
        path,
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fields,
        )
        writer.writeheader()
        writer.writerows(metrics["per_class"])


def save_test_outputs(
    metrics: Dict[str, Any],
    labels: np.ndarray,
    predictions: np.ndarray,
    probabilities: np.ndarray,
    class_names: List[str],
    output_dir: Path,
    config: ExperimentConfig,
):
    save_json(
        metrics,
        output_dir / "test_metrics.json",
    )

    save_per_class_metrics(
        metrics,
        output_dir / "test_per_class_metrics.csv",
    )

    save_confusion_matrix(
        labels,
        predictions,
        class_names,
        output_dir / "test_confusion_matrix",
        config.save_confusion_matrix_figure,
    )

    np.save(
        output_dir / "test_labels.npy",
        labels,
    )

    np.save(
        output_dir / "test_predictions.npy",
        predictions,
    )

    np.save(
        output_dir / "test_probabilities.npy",
        probabilities,
    )


def save_training_history(
    history: List[Dict[str, Any]],
    output_dir: Path,
):
    save_json(
        {"history": history},
        output_dir / "training_history.json",
    )

    save_rows_csv(
        history,
        output_dir / "training_history.csv",
    )


def plot_training_loss(
    history: List[Dict[str, Any]],
    output_path: Path,
    experiment_name: str,
    moving_average_window: int = 5,
):
    """绘制单个实验的训练损失曲线。"""
    if not history:
        return

    epochs = np.asarray(
        [row["epoch"] for row in history],
        dtype=np.int64,
    )

    train_losses = np.asarray(
        [row["train_loss"] for row in history],
        dtype=np.float64,
    )

    figure, axis = plt.subplots(
        figsize=(9, 6),
        dpi=220,
    )

    axis.plot(
        epochs,
        train_losses,
        color="#168AAD",
        linewidth=1.8,
        marker="o",
        markersize=3,
        label="Training Loss",
    )

    window = max(1, int(moving_average_window))

    if len(train_losses) >= window and window > 1:
        moving_average = np.convolve(
            train_losses,
            np.ones(window) / window,
            mode="valid",
        )

        moving_epochs = epochs[window - 1:]

        axis.plot(
            moving_epochs,
            moving_average,
            color="#E76F51",
            linewidth=2.2,
            label=f"Moving Average ({window})",
        )

    axis.set_title(
        f"Training Loss Curve - {experiment_name}"
    )
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Loss")
    axis.grid(
        True,
        linestyle="--",
        alpha=0.35,
    )
    axis.legend()

    if len(epochs) > 0:
        axis.set_xlim(
            left=max(1, int(epochs.min())),
            right=max(1, int(epochs.max())),
        )

    figure.tight_layout()
    ensure_directory(output_path.parent)
    figure.savefig(output_path, bbox_inches="tight")
    plt.close(figure)


def plot_combined_training_loss(
    summaries: List[Dict[str, Any]],
    output_path: Path,
    output_root: Path,
):
    """将多个实验的训练损失曲线绘制到一张图中。"""
    if not summaries:
        return

    figure, axis = plt.subplots(
        figsize=(12, 8),
        dpi=220,
    )

    number_of_colors = max(1, len(summaries))
    color_map = plt.cm.tab20(
        np.linspace(0.0, 1.0, number_of_colors)
    )

    plotted = False

    for color, summary in zip(color_map, summaries):
        experiment_name = summary.get("experiment_name")

        if not experiment_name:
            continue

        history_path = (
            output_root
            / experiment_name
            / "training_history.json"
        )

        if not history_path.exists():
            continue

        try:
            history_data = load_json(history_path)
            history = history_data.get("history", [])
        except Exception as error:
            print(
                f"[Warning] 无法读取训练历史：{history_path}\n"
                f"[Warning] 错误信息：{error}"
            )
            continue

        if not history:
            continue

        epochs = [
            row["epoch"]
            for row in history
        ]

        train_losses = [
            row["train_loss"]
            for row in history
        ]

        axis.plot(
            epochs,
            train_losses,
            linewidth=1.8,
            color=color,
            label=experiment_name,
        )

        plotted = True

    if not plotted:
        plt.close(figure)
        print("[Warning] 没有找到可用于绘制汇总损失曲线的训练记录。")
        return

    axis.set_title(
        "Training Loss Curves of All Experiments"
    )
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Training Loss")
    axis.grid(
        True,
        linestyle="--",
        alpha=0.35,
    )
    axis.legend(
        loc="best",
        fontsize=8,
    )

    figure.tight_layout()
    ensure_directory(output_path.parent)
    figure.savefig(output_path, bbox_inches="tight")
    plt.close(figure)


def save_checkpoint(
    model: nn.Module,
    ema: Optional[ModelEMA],
    optimizer,
    scheduler,
    scaler,
    epoch: int,
    experiment_info: Dict[str, Any],
    class_names: List[str],
    path: Path,
):
    checkpoint = {
        "model_state_dict": {
            name: value.detach().cpu()
            for name, value in model.state_dict().items()
        },
        "ema_state_dict": (
            ema.state_dict()
            if ema is not None
            else None
        ),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "epoch": epoch,
        "experiment_info": experiment_info,
        "class_names": class_names,
    }

    ensure_directory(path.parent)
    torch.save(checkpoint, path)


# ============================================================
# 单次训练实验
# ============================================================

def run_single_experiment(
    experiment_name: str,
    experiment_settings: Dict[str, Any],
    base_config: ExperimentConfig,
    device: torch.device,
):
    start_time = time.time()
    config = deepcopy(base_config)

    model_name = experiment_settings["model_name"]
    pretrained = experiment_settings.get("pretrained", True)
    use_augmentation = experiment_settings.get(
        "use_augmentation",
        False,
    )
    use_label_smoothing = experiment_settings.get(
        "use_label_smoothing",
        False,
    )
    use_ema = experiment_settings.get("use_ema", False)

    output_dir = Path(config.output_root) / experiment_name
    ensure_directory(output_dir)

    experiment_info = {
        "experiment_name": experiment_name,
        "model_name": model_name,
        "pretrained": pretrained,
        "use_augmentation": use_augmentation,
        "use_label_smoothing": use_label_smoothing,
        "use_ema": use_ema,
        "evaluation_protocol": (
            "The model is trained for a fixed number "
            "of epochs. The test set is evaluated once "
            "after training and is not used for model "
            "selection."
        ),
        "config": asdict(config),
        "experiment_settings": experiment_settings,
    }

    save_json(
        experiment_info,
        output_dir / "experiment_config.json",
    )

    print()
    print("=" * 90)
    print(f"[Experiment] {experiment_name}")
    print(f"[Experiment] model={model_name}")
    print(f"[Experiment] pretrained={pretrained}")
    print(f"[Experiment] augmentation={use_augmentation}")
    print(
        "[Experiment] label_smoothing="
        f"{use_label_smoothing}"
    )
    print(f"[Experiment] EMA={use_ema}")
    print("=" * 90)

    train_dataset, test_dataset = create_datasets(
        config,
        use_augmentation,
    )

    class_names = list(train_dataset.classes)
    num_classes = len(class_names)

    if (
        config.num_classes is not None
        and config.num_classes != num_classes
    ):
        raise ValueError(
            f"num_classes={config.num_classes}, "
            f"实际类别数={num_classes}"
        )

    save_json(
        {
            "class_names": class_names,
            "train_count": len(train_dataset),
            "test_count": len(test_dataset),
            "train_class_counts": get_class_counts(
                train_dataset,
                num_classes,
            ),
            "test_class_counts": get_class_counts(
                test_dataset,
                num_classes,
            ),
        },
        output_dir / "dataset_statistics.json",
    )

    train_loader, test_loader = create_dataloaders(
        config,
        train_dataset,
        test_dataset,
        device,
    )

    model = build_model(
        model_name,
        num_classes,
        pretrained,
    ).to(device)

    optimizer = create_optimizer(model, config)
    scheduler = create_scheduler(optimizer, config)

    criterion = create_criterion(
        config,
        use_label_smoothing,
    ).to(device)

    scaler = create_grad_scaler(
        config.use_amp and device.type == "cuda"
    )

    ema = (
        ModelEMA(model, config.ema_decay)
        if use_ema
        else None
    )

    history = []

    for epoch in range(1, config.num_epochs + 1):
        train_result = train_one_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            scaler,
            ema,
            device,
            config,
            epoch,
        )

        scheduler.step()

        current_lrs = [
            float(group["lr"])
            for group in optimizer.param_groups
        ]

        row = {
            "epoch": epoch,
            "train_loss": float(train_result["loss"]),
            "train_accuracy": float(
                train_result["accuracy"]
            ),
            "backbone_lr": current_lrs[0],
            "head_lr": current_lrs[1],
        }

        history.append(row)

        print(
            f"[{experiment_name}] "
            f"Epoch {epoch:03d}/{config.num_epochs} | "
            f"loss={row['train_loss']:.4f} | "
            f"acc={row['train_accuracy']:.4f}"
        )

    save_training_history(history, output_dir)

    # 每个实验单独保存一张训练损失曲线
    if config.save_loss_curve_figure:
        plot_training_loss(
            history=history,
            output_path=(
                output_dir / "training_loss_curve.png"
            ),
            experiment_name=experiment_name,
            moving_average_window=(
                config.loss_curve_moving_average_window
            ),
        )

    if ema is not None:
        ema.apply_shadow(model)

    test_loss = calculate_loss(
        model,
        test_loader,
        criterion,
        device,
    )

    labels, predictions, probabilities = predict(
        model,
        test_loader,
        device,
        config.use_tta,
    )

    metrics = calculate_metrics(
        labels,
        predictions,
        class_names,
    )

    metrics["loss"] = float(test_loss)

    save_test_outputs(
        metrics,
        labels,
        predictions,
        probabilities,
        class_names,
        output_dir,
        config,
    )

    print_per_class_metrics(
        experiment_name,
        metrics,
    )

    if config.save_full_checkpoint:
        save_checkpoint(
            model,
            ema,
            optimizer,
            scheduler,
            scaler,
            config.num_epochs,
            experiment_info,
            class_names,
            output_dir / "final_checkpoint.pth",
        )

        # 保存最终 state_dict，并立即验证保存结果
        final_state_dict_path = (
            output_dir / "final_model_state_dict.pth"
        )

        final_state_dict = {
            name: value.detach().cpu()
            for name, value in model.state_dict().items()
        }

        if not final_state_dict:
            raise RuntimeError(
                "模型 state_dict 为空，停止保存。"
            )

        torch.save(
            final_state_dict,
            final_state_dict_path,
        )

        print()
        print("[Save] final_model_state_dict.pth 已保存")
        print(f"[Save] 路径: {final_state_dict_path}")
        print(
            f"[Save] 参数数量: "
            f"{len(final_state_dict)}"
        )
        print(
            f"[Save] 文件大小: "
            f"{final_state_dict_path.stat().st_size} bytes"
        )

        # 用同一个 Python 环境立即重新读取验证
        verify_state_dict = torch.load(
            str(final_state_dict_path),
            map_location="cpu",
            weights_only=False,
        )

        if verify_state_dict is None:
            raise RuntimeError(
                "保存后的 final_model_state_dict.pth "
                "读取结果为 None。"
            )

        if not isinstance(verify_state_dict, dict):
            raise RuntimeError(
                "保存后的模型不是字典，实际类型："
                f"{type(verify_state_dict)}"
            )

        if not verify_state_dict:
            raise RuntimeError(
                "保存后的 state_dict 是空字典。"
            )

        print(
            "[Save] 验证成功："
            f"{type(verify_state_dict).__name__}, "
            f"{len(verify_state_dict)} 个参数"
        )

    if ema is not None:
        ema.restore(model)

    elapsed_minutes = (
        time.time() - start_time
    ) / 60.0

    summary = {
        "experiment_name": experiment_name,
        "model_name": model_name,
        "pretrained": pretrained,
        "num_epochs": config.num_epochs,
        "train_count": len(train_dataset),
        "test_count": len(test_dataset),
        "test_metrics": metrics,
        "experiment_info": experiment_info,
        "elapsed_minutes": elapsed_minutes,
    }

    save_json(
        summary,
        output_dir / "experiment_summary.json",
    )

    print(
        f"[Done] {experiment_name} | "
        f"Accuracy={metrics['accuracy']:.4f} | "
        f"Macro-F1={metrics['macro_f1']:.4f}"
    )

    return summary


# ============================================================
# 实验计划
# ============================================================

def build_run_plan(
    config: ExperimentConfig,
):
    mode = config.run_mode.lower().strip()

    if mode == "single":
        return [
            (
                "single_experiment",
                {
                    "model_name": config.single_model,
                    "pretrained": True,
                    "use_augmentation": False,
                    "use_label_smoothing": False,
                    "use_ema": False,
                },
            )
        ]

    if mode == "baselines":
        return [
            (
                f"baseline_{experiment_name}",
                {
                    "model_name": model_name,
                    "pretrained": True,
                    "use_augmentation": False,
                    "use_label_smoothing": False,
                    "use_ema": False,
                },
            )
            for experiment_name, model_name
            in BASELINE_MODELS.items()
        ]

    if mode == "ablations":
        return list(ABLATION_EXPERIMENTS.items())

    if mode == "all":
        plan = []

        for experiment_name, model_name in BASELINE_MODELS.items():
            plan.append((
                f"baseline_{experiment_name}",
                {
                    "model_name": model_name,
                    "pretrained": True,
                    "use_augmentation": False,
                    "use_label_smoothing": False,
                    "use_ema": False,
                },
            ))

        plan.extend(list(ABLATION_EXPERIMENTS.items()))
        return plan

    raise ValueError(
        "run_mode 必须为 single、baselines、"
        "ablations、all 或 report_only。"
    )


# ============================================================
# 报告和结果汇总
# ============================================================

def load_existing_summaries(
    output_root: Path,
) -> List[Dict[str, Any]]:
    summaries = []

    summary_paths = sorted(
        output_root.glob("*/experiment_summary.json")
    )

    for summary_path in summary_paths:
        experiment_dir_name = summary_path.parent.name

        # NEW6 改为 ConvNeXt V2-Tiny 消融实验。
        # 跳过旧版本遗留的 Swin-Tiny 消融结果；
        # baseline_swin_tiny 不受影响，因为它以 baseline_ 开头。
        if experiment_dir_name.startswith("swin_tiny_"):
            print(
                "[Report] 跳过旧版 Swin-Tiny 消融结果："
                f"{experiment_dir_name}"
            )
            continue

        try:
            summary = load_json(summary_path)
        except Exception as error:
            print(
                f"[Warning] 无法读取：{summary_path}\n"
                f"[Warning] 错误信息：{error}"
            )
            continue

        if "experiment_name" not in summary:
            summary["experiment_name"] = experiment_dir_name

        metrics = summary.get("test_metrics", {})
        per_class = metrics.get("per_class", [])

        if not per_class:
            print(
                "[Warning] 缺少逐类指标，已跳过："
                f"{experiment_dir_name}"
            )
            continue

        required_fields = {
            "class_index",
            "class_name",
            "precision",
            "recall",
            "f1",
            "support",
        }

        if any(
            not required_fields.issubset(row.keys())
            for row in per_class
        ):
            print(
                "[Warning] 逐类指标字段不完整，已跳过："
                f"{experiment_dir_name}"
            )
            continue

        metrics["per_class"] = sorted(
            per_class,
            key=lambda item: int(item["class_index"]),
        )

        summaries.append(summary)

    return summaries


def flatten_summary(
    summary: Dict[str, Any],
):
    metrics = summary.get("test_metrics", {})
    info = summary.get("experiment_info", {})

    return {
        "experiment": summary.get("experiment_name", ""),
        "model": summary.get("model_name", ""),
        "pretrained": summary.get("pretrained", ""),
        "num_epochs": summary.get("num_epochs", ""),
        "accuracy": metrics.get("accuracy"),
        "macro_precision": metrics.get("macro_precision"),
        "macro_recall": metrics.get("macro_recall"),
        "macro_f1": metrics.get("macro_f1"),
        "weighted_precision": metrics.get("weighted_precision"),
        "weighted_recall": metrics.get("weighted_recall"),
        "weighted_f1": metrics.get("weighted_f1"),
        "test_loss": metrics.get("loss"),
        "use_augmentation": info.get("use_augmentation"),
        "use_label_smoothing": info.get("use_label_smoothing"),
        "use_ema": info.get("use_ema"),
    }


def get_report_class_names(
    summaries: List[Dict[str, Any]],
) -> List[str]:
    if not summaries:
        return []

    first_rows = sorted(
        summaries[0]["test_metrics"]["per_class"],
        key=lambda item: int(item["class_index"]),
    )

    return [
        row["class_name"]
        for row in first_rows
    ]


def build_per_class_long_rows(
    summaries: List[Dict[str, Any]],
):
    rows = []

    for summary in summaries:
        for row in summary["test_metrics"]["per_class"]:
            rows.append({
                "experiment": summary["experiment_name"],
                "model": summary.get("model_name", ""),
                "class_index": row["class_index"],
                "class_name": row["class_name"],
                "precision": row["precision"],
                "recall": row["recall"],
                "f1": row["f1"],
                "support": row["support"],
            })

    rows.sort(
        key=lambda row: (
            row["experiment"],
            row["class_index"],
        )
    )

    return rows


def build_per_class_wide_rows(
    summaries: List[Dict[str, Any]],
):
    if not summaries:
        return []

    class_names = get_report_class_names(summaries)
    rows = []

    sorted_summaries = sorted(
        summaries,
        key=lambda item: item["experiment_name"],
    )

    for class_index, class_name in enumerate(class_names):
        row = {
            "class_index": class_index,
            "class_name": class_name,
        }

        for summary in sorted_summaries:
            experiment_name = summary["experiment_name"]

            matching_row = next(
                (
                    item
                    for item in summary["test_metrics"]["per_class"]
                    if int(item["class_index"]) == class_index
                ),
                None,
            )

            for metric_name in (
                "precision",
                "recall",
                "f1",
                "support",
            ):
                key = f"{experiment_name}_{metric_name}"

                row[key] = (
                    matching_row.get(metric_name)
                    if matching_row is not None
                    else None
                )

        rows.append(row)

    return rows


def save_per_class_markdown_report(
    baseline_summaries: List[Dict[str, Any]],
    ablation_summaries: List[Dict[str, Any]],
    path: Path,
):
    all_summaries = baseline_summaries + ablation_summaries
    class_names = get_report_class_names(all_summaries)

    lines = [
        "# Per-Class Classification Metrics",
        "",
        "每个单元格依次表示 Precision / Recall / F1-score。",
        "",
        "## Baseline Models",
        "",
    ]

    def append_group(
        group_summaries: List[Dict[str, Any]],
        group_class_names: List[str],
    ):
        if not group_summaries:
            lines.append("没有可用实验结果。")
            lines.append("")
            return

        sorted_group = sorted(
            group_summaries,
            key=lambda item: item["experiment_name"],
        )

        headers = ["Class"] + [
            summary["experiment_name"]
            for summary in sorted_group
        ]

        lines.append("| " + " | ".join(headers) + " |")
        lines.append(
            "|" + "|".join(["---"] * len(headers)) + "|"
        )

        for class_index, class_name in enumerate(group_class_names):
            values = [class_name]

            for summary in sorted_group:
                metric = next(
                    (
                        item
                        for item in summary["test_metrics"]["per_class"]
                        if int(item["class_index"]) == class_index
                    ),
                    None,
                )

                if metric is None:
                    values.append("N/A")
                else:
                    values.append(
                        f"{metric['precision']:.4f} / "
                        f"{metric['recall']:.4f} / "
                        f"{metric['f1']:.4f}"
                    )

            lines.append("| " + " | ".join(values) + " |")

        lines.append("")

    append_group(
        baseline_summaries,
        class_names,
    )

    lines.extend([
        "## ConvNeXt V2-Tiny Ablation Experiments",
        "",
        "所有消融实验均使用 ConvNeXt V2-Tiny；"
        "每个单元格依次表示 Precision / Recall / F1-score。",
        "",
    ])

    append_group(
        ablation_summaries,
        class_names,
    )

    ensure_directory(path.parent)

    with open(path, "w", encoding="utf-8") as file:
        file.write("\n".join(lines))


def print_experiment_summary(
    summaries: List[Dict[str, Any]],
):
    rows = [
        flatten_summary(summary)
        for summary in summaries
    ]

    rows.sort(
        key=lambda row: (
            row.get("macro_f1") or 0,
            row.get("accuracy") or 0,
        ),
        reverse=True,
    )

    print()
    print("=" * 120)
    print("全部实验结果")
    print("=" * 120)

    print(
        f"{'Experiment':<40}"
        f"{'Accuracy':>12}"
        f"{'Macro-F1':>12}"
        f"{'Weighted-F1':>14}"
    )

    for row in rows:
        accuracy = row.get("accuracy")
        macro_f1 = row.get("macro_f1")
        weighted_f1 = row.get("weighted_f1")

        print(
            f"{row['experiment']:<40}"
            f"{accuracy if accuracy is not None else 0:>12.4f}"
            f"{macro_f1 if macro_f1 is not None else 0:>12.4f}"
            f"{weighted_f1 if weighted_f1 is not None else 0:>14.4f}"
        )


def save_comparison_tables(
    summaries: List[Dict[str, Any]],
    output_root: Path,
    config: ExperimentConfig,
):
    rows = [
        flatten_summary(summary)
        for summary in summaries
    ]

    rows.sort(
        key=lambda row: (
            row.get("macro_f1") or 0,
            row.get("accuracy") or 0,
        ),
        reverse=True,
    )

    save_json(
        {"experiments": rows},
        output_root / "all_experiments_comparison.json",
    )

    save_rows_csv(
        rows,
        output_root / "all_experiments_comparison.csv",
    )

    baseline_summaries = [
        summary
        for summary in summaries
        if summary["experiment_name"].startswith("baseline_")
    ]

    # 只将 ConvNeXt V2-Tiny 消融实验纳入消融组。
    # baseline_convnextv2_tiny 不会匹配此命名规则。
    ablation_summaries = [
        summary
        for summary in summaries
        if summary["experiment_name"].startswith(
            "convnextv2_tiny_"
        )
    ]

    # --------------------------------------------------------
    # 基线模型比较
    # --------------------------------------------------------

    baseline_rows = [
        flatten_summary(summary)
        for summary in baseline_summaries
    ]

    convnext_baseline_row = next(
        (
            row
            for row in baseline_rows
            if row["model"] == "convnextv2_tiny"
        ),
        None,
    )

    if convnext_baseline_row is not None:
        for row in baseline_rows:
            row["delta_accuracy_vs_convnextv2"] = (
                row["accuracy"]
                - convnext_baseline_row["accuracy"]
            )

            row["delta_macro_f1_vs_convnextv2"] = (
                row["macro_f1"]
                - convnext_baseline_row["macro_f1"]
            )

    save_rows_csv(
        baseline_rows,
        output_root / "baseline_comparison.csv",
    )

    save_json(
        {
            "baseline_models": baseline_rows,
            "reference_model": "convnextv2_tiny",
            "note": (
                "All baseline models use ImageNet pretrained weights. "
                "Data augmentation, label smoothing and EMA are disabled "
                "for the backbone comparison."
            ),
        },
        output_root / "baseline_comparison.json",
    )

    # --------------------------------------------------------
    # ConvNeXt V2-Tiny 消融实验比较
    # --------------------------------------------------------

    ablation_rows = [
        flatten_summary(summary)
        for summary in ablation_summaries
    ]

    full_row = next(
        (
            row
            for row in ablation_rows
            if row["experiment"] == "convnextv2_tiny_full"
        ),
        None,
    )

    if full_row is not None:
        for row in ablation_rows:
            row["delta_accuracy_vs_full"] = (
                row["accuracy"] - full_row["accuracy"]
            )

            row["delta_macro_f1_vs_full"] = (
                row["macro_f1"] - full_row["macro_f1"]
            )

    save_rows_csv(
        ablation_rows,
        output_root / "ablation_comparison.csv",
    )

    save_json(
        {
            "ablations": ablation_rows,
            "reference_experiment": "convnextv2_tiny_full",
            "note": (
                "All ablation experiments use ConvNeXt V2-Tiny "
                "as the fixed classification backbone. Only data "
                "augmentation, label smoothing and EMA settings change."
            ),
        },
        output_root / "ablation_comparison.json",
    )

    # --------------------------------------------------------
    # 逐类指标表格
    # --------------------------------------------------------

    per_class_long_rows = build_per_class_long_rows(summaries)

    save_rows_csv(
        per_class_long_rows,
        output_root / "all_experiments_per_class_metrics_long.csv",
    )

    save_rows_csv(
        build_per_class_wide_rows(baseline_summaries),
        output_root / "baseline_per_class_metrics_wide.csv",
    )

    save_rows_csv(
        build_per_class_wide_rows(ablation_summaries),
        output_root / "ablation_per_class_metrics_wide.csv",
    )

    save_per_class_markdown_report(
        baseline_summaries,
        ablation_summaries,
        output_root / "per_class_metrics_report.md",
    )

    # 所有实验的损失曲线对比图输出到 output_root 根目录。
    if config.save_combined_loss_curve:
        plot_combined_training_loss(
            summaries=summaries,
            output_path=(
                output_root
                / "all_experiments_training_loss.png"
            ),
            output_root=output_root,
        )

    print_experiment_summary(summaries)

    print()
    print("[Report] 已生成逐类指标文件：")
    print(
        "[Report] "
        "all_experiments_per_class_metrics_long.csv"
    )
    print("[Report] baseline_per_class_metrics_wide.csv")
    print("[Report] ablation_per_class_metrics_wide.csv")
    print("[Report] per_class_metrics_report.md")

    if config.save_combined_loss_curve:
        print(
            "[Report] "
            "all_experiments_training_loss.png"
        )


# ============================================================
# 只生成报告
# ============================================================

def run_report_only(config: ExperimentConfig) -> None:
    output_root = Path(config.output_root)

    if not output_root.exists():
        raise FileNotFoundError(
            f"输出目录不存在：{output_root}"
        )

    summaries = load_existing_summaries(output_root)

    if not summaries:
        raise RuntimeError(
            "没有找到有效实验结果。"
            "请确认实验目录下存在有效的 "
            "experiment_summary.json。"
        )

    # 利用已保存的训练历史重新绘制单实验损失曲线。
    if config.save_loss_curve_figure:
        for summary in summaries:
            experiment_name = summary["experiment_name"]
            experiment_dir = output_root / experiment_name
            history_path = experiment_dir / "training_history.json"

            if not history_path.exists():
                print(
                    f"[Warning] 缺少训练历史：{history_path}"
                )
                continue

            try:
                history_data = load_json(history_path)
                history = history_data.get("history", [])
            except Exception as error:
                print(
                    f"[Warning] 无法读取训练历史：{history_path}\n"
                    f"[Warning] 错误信息：{error}"
                )
                continue

            if history:
                plot_training_loss(
                    history=history,
                    output_path=(
                        experiment_dir / "training_loss_curve.png"
                    ),
                    experiment_name=experiment_name,
                    moving_average_window=(
                        config.loss_curve_moving_average_window
                    ),
                )

    save_comparison_tables(
        summaries,
        output_root,
        config,
    )

    print(
        "[Report] 已生成损失曲线和逐类指标报告，"
        "未重新训练模型。"
    )


# ============================================================
# 主函数
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="Run the paper's classifier experiments.")
    parser.add_argument("--mode", choices=["single", "baselines", "ablations", "all", "report_only"],
                        default=CONFIG.run_mode)
    parser.add_argument("--data-root", type=Path, default=Path(CONFIG.data_root))
    parser.add_argument("--out", type=Path, default=Path(CONFIG.output_root))
    args = parser.parse_args()
    CONFIG.run_mode = args.mode
    CONFIG.data_root = str(args.data_root.resolve())
    CONFIG.output_root = str(args.out.resolve())

    mode = CONFIG.run_mode.lower().strip()

    if mode == "report_only":
        run_report_only(CONFIG)
        return

    seed_everything(CONFIG.seed)
    device = choose_device()

    output_root = Path(CONFIG.output_root)
    ensure_directory(output_root)

    run_plan = build_run_plan(CONFIG)

    print()
    print(f"[Main] run_mode={CONFIG.run_mode}")
    print(f"[Main] planned experiments={len(run_plan)}")

    for index, (
        experiment_name,
        settings,
    ) in enumerate(run_plan, start=1):
        print(
            f"{index:02d}. "
            f"{experiment_name} | "
            f"model={settings['model_name']} | "
            f"pretrained={settings.get('pretrained')} | "
            f"augmentation="
            f"{settings.get('use_augmentation')} | "
            f"label_smoothing="
            f"{settings.get('use_label_smoothing')} | "
            f"EMA={settings.get('use_ema')}"
        )

    current_summaries = []
    completed_names = set()

    for experiment_name, settings in run_plan:
        try:
            summary = run_single_experiment(
                experiment_name,
                settings,
                CONFIG,
                device,
            )

            current_summaries.append(summary)
            completed_names.add(experiment_name)

        except Exception as error:
            error_path = (
                output_root
                / f"{experiment_name}_error.txt"
            )

            with open(
                error_path,
                "w",
                encoding="utf-8",
            ) as file:
                file.write(repr(error))

            print()
            print(f"[Error] 实验失败：{experiment_name}")
            print(f"[Error] 错误信息：{error}")
            print(
                "[Error] 详细错误已保存至："
                f"{error_path}"
            )

    # 重新读取输出目录中的有效实验结果，
    # 让报告也能包含之前已经完成的基线实验。
    all_summaries = load_existing_summaries(output_root)

    if all_summaries:
        save_comparison_tables(
            all_summaries,
            output_root,
            CONFIG,
        )

        failed_names = [
            experiment_name
            for experiment_name, _ in run_plan
            if experiment_name not in completed_names
        ]

        save_json(
            {
                "num_planned": len(run_plan),
                "num_completed": len(current_summaries),
                "completed_experiments": [
                    summary["experiment_name"]
                    for summary in current_summaries
                ],
                "failed_experiments": failed_names,
                "all_available_experiments": [
                    summary["experiment_name"]
                    for summary in all_summaries
                ],
            },
            output_root / "run_summary.json",
        )

    else:
        print("[Main] 没有实验成功完成。")

    print()
    print("=" * 90)
    print("[Main] 当前运行执行完毕")
    print(
        f"[Main] 当前运行成功实验数："
        f"{len(current_summaries)}/{len(run_plan)}"
    )
    print(f"[Main] 输出目录：{output_root}")
    print("=" * 90)


if __name__ == "__main__":
    main()
