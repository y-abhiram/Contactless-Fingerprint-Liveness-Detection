import json
import random
import shutil
import time
from pathlib import Path

import torch
from PIL import Image, ImageOps
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
LIVE_CLASS = "live"
SPOOF_CLASS = "spoof"
CLASS_TO_IDX = {LIVE_CLASS: 0, SPOOF_CLASS: 1}
IDX_TO_CLASS = {0: LIVE_CLASS, 1: SPOOF_CLASS}
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def list_images(folder):
    folder = Path(folder)
    return sorted([p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS])


def prepare_split(raw_data_dir="data", output_dir="processed_data", seed=42):
    raw_data_dir = Path(raw_data_dir)
    output_dir = Path(output_dir)
    source_dirs = {
        LIVE_CLASS: raw_data_dir / "finger",
        SPOOF_CLASS: raw_data_dir / "finger spoof",
    }

    for class_name, source in source_dirs.items():
        if not source.exists():
            raise FileNotFoundError(f"Missing source folder: {source}")
        images = list_images(source)
        if len(images) < 30:
            raise ValueError(f"{source} has {len(images)} images. Assignment requires at least 30.")

    if output_dir.exists():
        shutil.rmtree(output_dir)

    split_counts = {}
    rng = random.Random(seed)
    for class_name, source in source_dirs.items():
        images = list_images(source)
        rng.shuffle(images)
        n_total = len(images)
        n_train = int(round(n_total * 0.70))
        n_val = int(round(n_total * 0.15))
        split_map = {
            "train": images[:n_train],
            "val": images[n_train:n_train + n_val],
            "test": images[n_train + n_val:],
        }
        split_counts[class_name] = {split: len(paths) for split, paths in split_map.items()}
        for split, paths in split_map.items():
            target_dir = output_dir / split / class_name
            target_dir.mkdir(parents=True, exist_ok=True)
            for path in paths:
                shutil.copy2(path, target_dir / path.name)

    return split_counts


def get_transforms(train=False):
    if train:
        return transforms.Compose([
            transforms.Lambda(lambda img: ImageOps.exif_transpose(img).convert("RGB")),
            transforms.RandomResizedCrop(224, scale=(0.72, 1.0), ratio=(0.85, 1.25)),
            transforms.RandomRotation(12),
            transforms.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.12, hue=0.02),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    return transforms.Compose([
        transforms.Lambda(lambda img: ImageOps.exif_transpose(img).convert("RGB")),
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def build_loaders(processed_data_dir="processed_data", batch_size=8, num_workers=2):
    processed_data_dir = Path(processed_data_dir)
    train_ds = datasets.ImageFolder(processed_data_dir / "train", transform=get_transforms(train=True))
    val_ds = datasets.ImageFolder(processed_data_dir / "val", transform=get_transforms(train=False))
    test_ds = datasets.ImageFolder(processed_data_dir / "test", transform=get_transforms(train=False))

    for dataset in (train_ds, val_ds, test_ds):
        if dataset.class_to_idx != CLASS_TO_IDX:
            raise ValueError(f"Unexpected class mapping {dataset.class_to_idx}; expected {CLASS_TO_IDX}")

    loaders = {
        "train": DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers),
        "val": DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers),
        "test": DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers),
    }
    return loaders, {"train": train_ds, "val": val_ds, "test": test_ds}


def build_model(pretrained=True):
    weights = None
    if pretrained:
        try:
            weights = models.MobileNet_V3_Small_Weights.DEFAULT
        except Exception:
            weights = None
    model = models.mobilenet_v3_small(weights=weights)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, 2)
    return model


def load_checkpoint(model_path, map_location="cpu"):
    checkpoint = torch.load(model_path, map_location=map_location)
    model = build_model(pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


@torch.no_grad()
def collect_live_scores(model, loader, device):
    model.eval()
    scores = []
    labels = []
    paths = []
    for images, targets in loader:
        images = images.to(device)
        logits = model(images)
        probabilities = torch.softmax(logits, dim=1)
        live_scores = probabilities[:, CLASS_TO_IDX[LIVE_CLASS]].detach().cpu().tolist()
        scores.extend(live_scores)
        labels.extend(targets.tolist())
    if hasattr(loader.dataset, "samples"):
        paths = [sample[0] for sample in loader.dataset.samples]
    return scores, labels, paths


def compute_rates(scores, labels, threshold):
    live_total = sum(1 for label in labels if label == CLASS_TO_IDX[LIVE_CLASS])
    spoof_total = sum(1 for label in labels if label == CLASS_TO_IDX[SPOOF_CLASS])
    live_rejected = sum(
        1 for score, label in zip(scores, labels)
        if label == CLASS_TO_IDX[LIVE_CLASS] and score < threshold
    )
    spoof_accepted = sum(
        1 for score, label in zip(scores, labels)
        if label == CLASS_TO_IDX[SPOOF_CLASS] and score >= threshold
    )
    bpcer = live_rejected / live_total if live_total else 0.0
    apcer = spoof_accepted / spoof_total if spoof_total else 0.0
    return apcer, bpcer


def calibrate_threshold(scores, labels, target_bpcer=0.03):
    rows = []
    for i in range(101):
        threshold = i / 100
        apcer, bpcer = compute_rates(scores, labels, threshold)
        rows.append({
            "threshold": threshold,
            "apcer": apcer,
            "bpcer": bpcer,
            "distance_to_target_bpcer": abs(bpcer - target_bpcer),
            "distance_to_eer": abs(apcer - bpcer),
        })

    threshold_row = min(
        rows,
        key=lambda row: (row["distance_to_target_bpcer"], row["apcer"], -row["threshold"]),
    )
    eer_row = min(rows, key=lambda row: (row["distance_to_eer"], abs(row["threshold"] - 0.5)))
    return threshold_row, eer_row, rows


def measure_inference_time_ms(model, dataset, device, runs=30):
    if len(dataset) == 0:
        return 0.0
    model.eval()
    image, _ = dataset[0]
    image = image.unsqueeze(0).to(device)
    warmups = min(5, runs)
    with torch.no_grad():
        for _ in range(warmups):
            _ = model(image)
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(runs):
            _ = model(image)
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
    return (elapsed / runs) * 1000


def save_json(path, payload):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
