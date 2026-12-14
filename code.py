

import os
import re
import json
import random
import warnings
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import datasets, transforms
from torchvision.datasets.folder import IMG_EXTENSIONS, has_file_allowed_extension

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, matthews_corrcoef,
    balanced_accuracy_score
)

import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=UserWarning)

# ================================================================
# 1. CONFIGURATION
# ================================================================

DATASET_DIR = r"D:\Work\dataset"
OUTPUT_DIR = r"D:\Work\MLPF_SDRGNN_results"

CLASS_NAMES = [
    "Healthy",
    "Northern Leaf Blight",
    "Gray Leaf Spot",
    "Common Rust"
]

IMAGE_SIZE = 224
BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
EARLY_STOPPING_PATIENCE = 7
NUM_WORKERS = 0
RANDOM_SEED = 42

# MLPF settings
MLPF_PARTICLES = 8
MLPF_SEARCH_RADIUS = 2
MLPF_COLOR_SIGMA = 0.12

# SDRGNN settings
SPECTRAL_LOSS_WEIGHT = 0.10
GRAPH_NEIGHBORS = 7
DROPOUT = 0.35

# HEOA settings
HEOA_POPULATION = 20
HEOA_ITERATIONS = 30
HEOA_MUTATION_RATE = 0.20

# Explainability settings
SHAP_BACKGROUND_SIZE = 8
SHAP_NSAMPLES = 50

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
os.makedirs(OUTPUT_DIR, exist_ok=True)


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed(RANDOM_SEED)


# ================================================================
# 2. DATASET CLASS-NAME NORMALIZATION
# ================================================================

def normalize_folder_name(name):
    return re.sub(r"[^a-z]", "", name.lower())


CLASS_ALIASES = {
    "Healthy": {
        "healthy", "healthyleaf", "cornhealthy", "maizehealthy"
    },
    "Northern Leaf Blight": {
        "northernleafblight", "northerncornleafblight",
        "cornleafblight", "maizeleafblight", "blight", "northernblight"
    },
    "Gray Leaf Spot": {
        "grayleafspot", "grey leaf spot", "grayspot",
        "greyspot", "corngrayleafspot", "maizegrayleafspot"
    },
    "Common Rust": {
        "commonrust", "corncommonrust", "maizecommonrust",
        "rust", "cornrust"
    }
}

ALIAS_TO_CANONICAL = {}
for canonical, aliases in CLASS_ALIASES.items():
    ALIAS_TO_CANONICAL[normalize_folder_name(canonical)] = canonical
    for alias in aliases:
        ALIAS_TO_CANONICAL[normalize_folder_name(alias)] = canonical


class CanonicalImageFolder(datasets.ImageFolder):
    """ImageFolder with fixed class order independent of folder sorting."""

    def find_classes(self, directory):
        folder_names = [
            entry.name for entry in os.scandir(directory)
            if entry.is_dir()
        ]

        found = {}
        for folder in folder_names:
            key = normalize_folder_name(folder)
            if key in ALIAS_TO_CANONICAL:
                found[folder] = ALIAS_TO_CANONICAL[key]

        missing = [name for name in CLASS_NAMES if name not in found.values()]
        if missing:
            raise RuntimeError(
                f"Missing class folders in {directory}: {missing}. "
                f"Found folders: {folder_names}. "
                "Rename folders or update CLASS_ALIASES."
            )

        return CLASS_NAMES, {name: i for i, name in enumerate(CLASS_NAMES)}

    def make_dataset(self, directory, class_to_idx, extensions=None, is_valid_file=None, allow_empty=False):
        samples = []
        directory = os.path.expanduser(directory)
        if is_valid_file is None:
            valid_extensions = extensions if extensions is not None else IMG_EXTENSIONS
            is_valid_file = lambda path: has_file_allowed_extension(path, valid_extensions)

        folder_to_canonical = {}
        for folder in os.listdir(directory):
            full = os.path.join(directory, folder)
            if os.path.isdir(full):
                key = normalize_folder_name(folder)
                if key in ALIAS_TO_CANONICAL:
                    folder_to_canonical[folder] = ALIAS_TO_CANONICAL[key]

        for folder, canonical in folder_to_canonical.items():
            target = class_to_idx[canonical]
            folder_path = os.path.join(directory, folder)
            for root, _, filenames in os.walk(folder_path):
                for filename in sorted(filenames):
                    path = os.path.join(root, filename)
                    if is_valid_file(path):
                        samples.append((path, target))

        if not samples:
            raise RuntimeError(f"No valid images found in {directory}")
        return samples


# ================================================================
# 3. MULTIPLE LOCAL PARTICLE FILTER (MLPF)
# ================================================================

def mlpf_filter(rgb_image):
    """
    Local particle filtering:
    1. Edge-preserving bilateral prefilter.
    2. Sample local candidate pixels around each location.
    3. Weight candidate particles using color likelihood and spatial prior.
    4. Estimate each output pixel from the weighted particle population.
    """
    image = np.asarray(rgb_image.convert("RGB"), dtype=np.float32) / 255.0

    # Edge-preserving initial state estimate
    base = cv2.bilateralFilter(
        image,
        d=5,
        sigmaColor=0.08,
        sigmaSpace=3
    ).astype(np.float32)

    radius = MLPF_SEARCH_RADIUS
    padded = np.pad(base, ((radius, radius), (radius, radius), (0, 0)), mode="reflect")
    h, w, _ = base.shape

    weighted_sum = np.zeros_like(base, dtype=np.float32)
    weight_sum = np.zeros((h, w, 1), dtype=np.float32)

    offsets = [
        (-2, -2), (-2, 0), (-2, 2),
        (0, -2), (0, 2),
        (2, -2), (2, 0), (2, 2)
    ][:MLPF_PARTICLES]

    for dy, dx in offsets:
        y0 = radius + dy
        x0 = radius + dx
        candidate = padded[y0:y0 + h, x0:x0 + w, :]

        color_distance = np.mean((candidate - base) ** 2, axis=2, keepdims=True)
        spatial_distance = float(dx * dx + dy * dy)

        likelihood = np.exp(
            -color_distance / (2.0 * MLPF_COLOR_SIGMA ** 2 + 1e-8)
        )
        spatial_prior = np.exp(-spatial_distance / (2.0 * radius ** 2 + 1e-8))
        weight = likelihood * spatial_prior

        weighted_sum += candidate * weight
        weight_sum += weight

    filtered = weighted_sum / np.maximum(weight_sum, 1e-8)
    filtered = np.clip(filtered, 0.0, 1.0)
    return Image.fromarray((filtered * 255).astype(np.uint8))


class MLPFTransform:
    def __call__(self, image):
        return mlpf_filter(image)


# ================================================================
# 4. IMAGE TRANSFORMS AND DATA SPLITS
# ================================================================

train_transform = transforms.Compose([
    MLPFTransform(),
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(degrees=12),
    transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.10),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

evaluation_transform = transforms.Compose([
    MLPFTransform(),
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


def make_loaders():
    root = Path(DATASET_DIR)
    if not root.exists():
        raise FileNotFoundError(
            f"Dataset folder not found: {DATASET_DIR}\n"
            "Set DATASET_DIR to the folder containing the class folders or train/val/test folders."
        )

    train_dir = next(
        (root / name for name in ["train", "training"] if (root / name).is_dir()),
        None
    )
    val_dir = next(
        (root / name for name in ["val", "valid", "validation"] if (root / name).is_dir()),
        None
    )
    test_dir = next(
        (root / name for name in ["test", "testing"] if (root / name).is_dir()),
        None
    )

    if train_dir is not None:
        train_full = CanonicalImageFolder(str(train_dir), transform=train_transform)
        train_eval = CanonicalImageFolder(str(train_dir), transform=evaluation_transform)

        y = np.array(train_full.targets)
        all_idx = np.arange(len(y))

        if val_dir is not None:
            val_data = CanonicalImageFolder(str(val_dir), transform=evaluation_transform)
            train_idx = all_idx
            train_set = Subset(train_full, train_idx)
            val_set = val_data
        else:
            train_idx, val_idx = train_test_split(
                all_idx, test_size=0.15, random_state=RANDOM_SEED, stratify=y
            )
            train_set = Subset(train_full, train_idx)
            val_set = Subset(train_eval, val_idx)

        if test_dir is not None:
            test_set = CanonicalImageFolder(str(test_dir), transform=evaluation_transform)
        else:
            if val_dir is not None:
                y_train = y
                train_idx, test_idx = train_test_split(
                    all_idx, test_size=0.15, random_state=RANDOM_SEED + 1,
                    stratify=y_train
                )
                train_set = Subset(train_full, train_idx)
                test_set = Subset(train_eval, test_idx)
            else:
                # Reserve a separate test partition from the original training directory.
                remaining_idx = np.array(train_set.indices)
                remaining_y = y[remaining_idx]
                keep_idx, test_idx = train_test_split(
                    remaining_idx, test_size=0.1765, random_state=RANDOM_SEED + 2,
                    stratify=remaining_y
                )
                train_set = Subset(train_full, keep_idx)
                val_set = Subset(train_eval, val_idx)
                test_set = Subset(train_eval, test_idx)

    else:
        # Dataset root directly contains the four class folders.
        full_train = CanonicalImageFolder(str(root), transform=train_transform)
        full_eval = CanonicalImageFolder(str(root), transform=evaluation_transform)

        targets = np.array(full_train.targets)
        indices = np.arange(len(targets))

        train_idx, temp_idx = train_test_split(
            indices, test_size=0.30, random_state=RANDOM_SEED, stratify=targets
        )
        val_idx, test_idx = train_test_split(
            temp_idx, test_size=0.50, random_state=RANDOM_SEED + 1,
            stratify=targets[temp_idx]
        )

        train_set = Subset(full_train, train_idx)
        val_set = Subset(full_eval, val_idx)
        test_set = Subset(full_eval, test_idx)

    train_loader = DataLoader(
        train_set, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=NUM_WORKERS, pin_memory=(DEVICE.type == "cuda")
    )
    val_loader = DataLoader(
        val_set, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=(DEVICE.type == "cuda")
    )
    test_loader = DataLoader(
        test_set, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=(DEVICE.type == "cuda")
    )

    print("\nDATASET SUMMARY")
    print("Class order:", CLASS_NAMES)
    print("Training images:", len(train_set))
    print("Validation images:", len(val_set))
    print("Testing images:", len(test_set))
    print("Device:", DEVICE)

    return train_loader, val_loader, test_loader, train_set, val_set, test_set


# ================================================================
# 5. SPECTRAL DOMAIN RECONSTRUCTION GRAPH NEURAL NETWORK (SDRGNN)
# ================================================================

class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )
        self.skip = nn.Identity()
        if stride != 1 or in_channels != out_channels:
            self.skip = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        return self.block(x) + self.skip(x)


class GraphConvolution(nn.Module):
    def __init__(self, in_features, out_features, dropout=0.2):
        super().__init__()
        self.linear = nn.Linear(in_features, out_features)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(out_features)

    def forward(self, x, adjacency):
        x = torch.bmm(adjacency, x)
        x = self.linear(x)
        x = F.relu(x)
        x = self.norm(x)
        return self.dropout(x)


class SDRGNN(nn.Module):
    def __init__(self, num_classes=4):
        super().__init__()

        self.backbone = nn.Sequential(
            ConvBlock(3, 32, stride=2),
            ConvBlock(32, 64, stride=2),
            ConvBlock(64, 128, stride=2)
        )

        self.spectral_encoder = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        )

        self.spectral_reconstruction = nn.Sequential(
            nn.Conv2d(128, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 1, 1)
        )

        self.graph1 = GraphConvolution(128, 128, dropout=0.15)
        self.graph2 = GraphConvolution(128, 128, dropout=0.15)

        self.classifier = nn.Sequential(
            nn.Linear(128, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(DROPOUT),
            nn.Linear(128, num_classes)
        )

    def build_graph(self, nodes):
        normalized = F.normalize(nodes, p=2, dim=-1)
        similarity = torch.bmm(normalized, normalized.transpose(1, 2))

        k = min(GRAPH_NEIGHBORS, nodes.shape[1])
        _, indices = torch.topk(similarity, k=k, dim=-1)

        adjacency = torch.zeros_like(similarity)
        adjacency.scatter_(2, indices, 1.0)
        adjacency = torch.maximum(adjacency, adjacency.transpose(1, 2))

        identity = torch.eye(
            adjacency.shape[-1], device=adjacency.device, dtype=adjacency.dtype
        ).unsqueeze(0)
        adjacency = adjacency + identity

        degree = adjacency.sum(dim=-1).clamp(min=1.0)
        adjacency = adjacency / degree.unsqueeze(-1)
        return adjacency

    def forward(self, x, return_aux=False):
        spatial_features = self.backbone(x)

        # Log-magnitude Fourier spectrum
        spectrum = torch.fft.fft2(x.float(), norm="ortho")
        spectrum = torch.log1p(torch.abs(spectrum)).mean(dim=1, keepdim=True)

        spectrum_target = F.interpolate(
            spectrum,
            size=spatial_features.shape[-2:],
            mode="bilinear",
            align_corners=False
        )

        # Per-image spectral normalization
        min_v = spectrum_target.amin(dim=(2, 3), keepdim=True)
        max_v = spectrum_target.amax(dim=(2, 3), keepdim=True)
        spectrum_target = (spectrum_target - min_v) / (max_v - min_v + 1e-6)

        spectral_features = self.spectral_encoder(spectrum_target)
        fused = spatial_features + spectral_features

        reconstructed_spectrum = self.spectral_reconstruction(fused)

        nodes = F.adaptive_avg_pool2d(fused, (7, 7))
        nodes = nodes.flatten(2).transpose(1, 2)

        adjacency = self.build_graph(nodes)
        nodes = self.graph1(nodes, adjacency)
        nodes = self.graph2(nodes, adjacency)

        graph_embedding = nodes.mean(dim=1)
        logits = self.classifier(graph_embedding)

        if return_aux:
            return logits, reconstructed_spectrum, spectrum_target
        return logits


# ================================================================
# 6. TRAINING AND VALIDATION
# ================================================================

def get_class_weights(dataset):
    if isinstance(dataset, Subset):
        targets = np.array(dataset.dataset.targets)[np.array(dataset.indices)]
    else:
        targets = np.array(dataset.targets)

    counts = np.bincount(targets, minlength=len(CLASS_NAMES)).astype(np.float32)
    weights = counts.sum() / (len(CLASS_NAMES) * np.maximum(counts, 1))
    return torch.tensor(weights, dtype=torch.float32, device=DEVICE)


def run_epoch(model, loader, optimizer=None, class_weights=None):
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    all_true, all_pred = [], []

    for images, labels in loader:
        images = images.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, non_blocking=True)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            logits, reconstructed, target_spectrum = model(images, return_aux=True)
            classification_loss = F.cross_entropy(
                logits, labels, weight=class_weights
            )
            reconstruction_loss = F.l1_loss(reconstructed, target_spectrum)
            loss = classification_loss + SPECTRAL_LOSS_WEIGHT * reconstruction_loss

            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()

        total_loss += loss.item() * images.size(0)
        predictions = logits.argmax(dim=1)
        all_true.extend(labels.detach().cpu().numpy())
        all_pred.extend(predictions.detach().cpu().numpy())

    average_loss = total_loss / max(len(loader.dataset), 1)
    accuracy = accuracy_score(all_true, all_pred)
    macro_f1 = f1_score(all_true, all_pred, average="macro", zero_division=0)
    return average_loss, accuracy, macro_f1


def train_model(model, train_loader, val_loader, train_set):
    class_weights = get_class_weights(train_set)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3
    )

    history = {
        "train_loss": [], "val_loss": [],
        "train_accuracy": [], "val_accuracy": [],
        "train_macro_f1": [], "val_macro_f1": []
    }

    best_f1 = -1.0
    patience_counter = 0
    best_path = os.path.join(OUTPUT_DIR, "best_sdrgnn_model.pth")

    for epoch in range(1, EPOCHS + 1):
        train_loss, train_acc, train_f1 = run_epoch(
            model, train_loader, optimizer, class_weights
        )
        val_loss, val_acc, val_f1 = run_epoch(
            model, val_loader, None, class_weights
        )

        scheduler.step(val_f1)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_accuracy"].append(train_acc)
        history["val_accuracy"].append(val_acc)
        history["train_macro_f1"].append(train_f1)
        history["val_macro_f1"].append(val_f1)

        print(
            f"Epoch [{epoch:02d}/{EPOCHS}] "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | "
            f"Val Macro-F1: {val_f1:.4f}"
        )

        if val_f1 > best_f1:
            best_f1 = val_f1
            patience_counter = 0
            torch.save(model.state_dict(), best_path)
        else:
            patience_counter += 1

        if patience_counter >= EARLY_STOPPING_PATIENCE:
            print("Early stopping activated.")
            break

    model.load_state_dict(torch.load(best_path, map_location=DEVICE))
    pd.DataFrame(history).to_csv(
        os.path.join(OUTPUT_DIR, "training_history.csv"), index=False
    )
    plot_training_history(history)
    return model


def plot_training_history(history):
    epochs = range(1, len(history["train_loss"]) + 1)

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["train_accuracy"], label="Training Accuracy")
    plt.plot(epochs, history["val_accuracy"], label="Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("SDRGNN Training and Validation Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "accuracy_curve.png"), dpi=300)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["train_loss"], label="Training Loss")
    plt.plot(epochs, history["val_loss"], label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("SDRGNN Training and Validation Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "loss_curve.png"), dpi=300)
    plt.close()


# ================================================================
# 7. HUMAN EVOLUTIONARY OPTIMIZATION ALGORITHM (HEOA)
# ================================================================

def macro_f1_from_thresholds(probabilities, labels, thresholds):
    calibrated_scores = probabilities / np.maximum(thresholds[None, :], 1e-4)
    predictions = calibrated_scores.argmax(axis=1)
    return f1_score(labels, predictions, average="macro", zero_division=0)


def heoa_optimize_thresholds(probabilities, labels):
    """
    HEOA-style population search for four class-decision thresholds.
    Fitness is validation macro-F1. The population uses elite retention,
    human-guided initialization, crossover, mutation and bounded selection.
    """
    rng = np.random.default_rng(RANDOM_SEED)

    population = np.ones((HEOA_POPULATION, len(CLASS_NAMES)), dtype=np.float32)
    population[1:] = np.clip(
        1.0 + rng.normal(0.0, 0.18, size=(HEOA_POPULATION - 1, len(CLASS_NAMES))),
        0.55, 1.55
    )

    best_vector = population[0].copy()
    best_fitness = -1.0

    for iteration in range(HEOA_ITERATIONS):
        fitness = np.array([
            macro_f1_from_thresholds(probabilities, labels, candidate)
            for candidate in population
        ])

        order = np.argsort(fitness)[::-1]
        population = population[order]
        fitness = fitness[order]

        if fitness[0] > best_fitness:
            best_fitness = float(fitness[0])
            best_vector = population[0].copy()

        elite_count = max(2, HEOA_POPULATION // 4)
        elites = population[:elite_count]
        new_population = [best_vector.copy()]

        while len(new_population) < HEOA_POPULATION:
            parent_a = elites[rng.integers(0, elite_count)]
            parent_b = elites[rng.integers(0, elite_count)]

            # Human-guided crossover around the elite decision profile
            mask = rng.random(len(CLASS_NAMES)) < 0.5
            child = np.where(mask, parent_a, parent_b)

            # Adaptive evolutionary mutation
            mutation_scale = 0.12 * (1.0 - iteration / HEOA_ITERATIONS) + 0.02
            mutation_mask = rng.random(len(CLASS_NAMES)) < HEOA_MUTATION_RATE
            child = child + mutation_mask * rng.normal(
                0.0, mutation_scale, size=len(CLASS_NAMES)
            )
            child = np.clip(child, 0.55, 1.55)
            new_population.append(child.astype(np.float32))

        population = np.asarray(new_population, dtype=np.float32)

        print(
            f"HEOA Iteration [{iteration + 1:02d}/{HEOA_ITERATIONS}] "
            f"Best Validation Macro-F1: {best_fitness:.4f}"
        )

    return best_vector, best_fitness


# ================================================================
# 8. TEST EVALUATION
# ================================================================

@torch.no_grad()
def collect_probabilities(model, loader):
    model.eval()
    probabilities, labels_all = [], []

    for images, labels in loader:
        images = images.to(DEVICE)
        logits = model(images)
        probabilities.append(torch.softmax(logits, dim=1).cpu().numpy())
        labels_all.extend(labels.numpy())

    return np.concatenate(probabilities), np.asarray(labels_all)


def evaluate_test_set(model, test_loader, thresholds):
    probabilities, y_true = collect_probabilities(model, test_loader)
    calibrated = probabilities / np.maximum(thresholds[None, :], 1e-4)
    y_pred = calibrated.argmax(axis=1)

    results = {
        "Accuracy": accuracy_score(y_true, y_pred),
        "Macro Precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "Macro Recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "Macro F1-score": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "Weighted Precision": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "Weighted Recall": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "Weighted F1-score": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "Balanced Accuracy": balanced_accuracy_score(y_true, y_pred),
        "MCC": matthews_corrcoef(y_true, y_pred)
    }

    print("\nHELD-OUT TEST RESULTS")
    for name, value in results.items():
        print(f"{name:22s}: {value:.4f}")

    report = classification_report(
        y_true, y_pred, target_names=CLASS_NAMES, digits=4, zero_division=0
    )
    print("\nCLASSIFICATION REPORT\n", report)

    pd.DataFrame([results]).to_csv(
        os.path.join(OUTPUT_DIR, "test_metrics.csv"), index=False
    )
    with open(os.path.join(OUTPUT_DIR, "classification_report.txt"), "w") as f:
        f.write(report)

    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 7))
    plt.imshow(cm, interpolation="nearest")
    plt.title("SDRGNN Confusion Matrix")
    plt.colorbar()
    positions = np.arange(len(CLASS_NAMES))
    plt.xticks(positions, CLASS_NAMES, rotation=35, ha="right")
    plt.yticks(positions, CLASS_NAMES)
    plt.xlabel("Predicted Class")
    plt.ylabel("True Class")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix.png"), dpi=300)
    plt.close()

    return probabilities, y_true, y_pred


# ================================================================
# 9. GRAD-CAM
# ================================================================

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.activations = None
        self.gradients = None

        self.forward_handle = target_layer.register_forward_hook(self.save_activation)
        self.backward_handle = target_layer.register_full_backward_hook(self.save_gradient)

    def save_activation(self, module, inputs, output):
        self.activations = output

    def save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def generate(self, image_tensor, class_index):
        self.model.zero_grad(set_to_none=True)
        output = self.model(image_tensor)
        score = output[:, class_index].sum()
        score.backward(retain_graph=False)

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(
            cam, size=image_tensor.shape[-2:], mode="bilinear", align_corners=False
        )
        cam = cam[0, 0].detach().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam

    def close(self):
        self.forward_handle.remove()
        self.backward_handle.remove()


def denormalize(tensor):
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    image = tensor.detach().cpu() * std + mean
    return np.clip(image.permute(1, 2, 0).numpy(), 0, 1)


def save_gradcam_examples(model, test_set):
    class_samples = {}
    for index in range(len(test_set)):
        _, label = test_set[index]
        if label not in class_samples:
            class_samples[label] = index
        if len(class_samples) == len(CLASS_NAMES):
            break

    cam_generator = GradCAM(model, model.backbone[-1])
    model.eval()

    for class_index, class_name in enumerate(CLASS_NAMES):
        if class_index not in class_samples:
            print(f"No test image available for Grad-CAM class: {class_name}")
            continue

        image_tensor, true_label = test_set[class_samples[class_index]]
        input_tensor = image_tensor.unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            predicted_class = model(input_tensor).argmax(dim=1).item()

        cam = cam_generator.generate(input_tensor, predicted_class)
        original = denormalize(image_tensor)
        heatmap = cv2.applyColorMap(
            np.uint8(255 * cam), cv2.COLORMAP_JET
        )
        heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB) / 255.0
        overlay = np.clip(0.45 * heatmap + 0.55 * original, 0, 1)

        fig, axes = plt.subplots(1, 2, figsize=(10, 5))
        axes[0].imshow(original)
        axes[0].set_title("Original Image", fontname="Times New Roman", fontweight="bold", fontsize=18)
        axes[1].imshow(overlay)
        axes[1].set_title("Grad-CAM", fontname="Times New Roman", fontweight="bold", fontsize=18)
        for ax in axes:
            ax.axis("off")
        fig.suptitle(
            f"{class_name} | True: {CLASS_NAMES[true_label]} | Predicted: {CLASS_NAMES[predicted_class]}",
            fontname="Times New Roman", fontweight="bold", fontsize=16
        )
        plt.tight_layout()
        safe_name = class_name.replace(" ", "_")
        plt.savefig(
            os.path.join(OUTPUT_DIR, f"GradCAM_{safe_name}.png"),
            dpi=300, bbox_inches="tight"
        )
        plt.close()

    cam_generator.close()


# ================================================================
# 10. SHAP EXPLANATIONS FOR ALL FOUR CLASSES
# ================================================================

def extract_shap_map(shap_values, class_index):
    if isinstance(shap_values, list):
        values = np.asarray(shap_values[class_index])
    else:
        values = np.asarray(shap_values)

        # Common SHAP output: (batch, channels, height, width, classes)
        if values.ndim == 5 and values.shape[-1] == len(CLASS_NAMES):
            values = values[..., class_index]
        # Alternative output: (classes, batch, channels, height, width)
        elif values.ndim == 5 and values.shape[0] == len(CLASS_NAMES):
            values = values[class_index]
        # Single-output shape: (batch, channels, height, width)
        elif values.ndim == 4:
            pass
        else:
            raise RuntimeError(f"Unrecognized SHAP output shape: {values.shape}")

    if values.ndim == 4:
        values = values[0]  # channels, height, width

    if values.ndim == 3 and values.shape[0] in (1, 3):
        signed_map = values.sum(axis=0)
    elif values.ndim == 2:
        signed_map = values
    else:
        raise RuntimeError(f"Cannot convert SHAP output to a 2-D map: {values.shape}")

    return signed_map


def save_shap_examples(model, train_set, test_set):
    try:
        import shap
    except ImportError as exc:
        raise ImportError(
            "SHAP is required. Install it with: pip install shap"
        ) from exc

    rng = np.random.default_rng(RANDOM_SEED)
    background_indices = rng.choice(
        len(train_set), size=min(SHAP_BACKGROUND_SIZE, len(train_set)), replace=False
    )
    background = torch.stack([train_set[int(i)][0] for i in background_indices]).to(DEVICE)

    class_samples = {}
    for index in range(len(test_set)):
        _, label = test_set[index]
        if label not in class_samples:
            class_samples[label] = index
        if len(class_samples) == len(CLASS_NAMES):
            break

    explainer = shap.GradientExplainer(model, background)
    model.eval()

    for class_index, class_name in enumerate(CLASS_NAMES):
        if class_index not in class_samples:
            print(f"No test image available for SHAP class: {class_name}")
            continue

        image_tensor, true_label = test_set[class_samples[class_index]]
        input_tensor = image_tensor.unsqueeze(0).to(DEVICE)

        with torch.no_grad():
            predicted_class = model(input_tensor).argmax(dim=1).item()

        shap_values = explainer.shap_values(
            input_tensor, nsamples=SHAP_NSAMPLES
        )
        signed_map = extract_shap_map(shap_values, predicted_class)

        # Display positive and negative contributions with a diverging map.
        limit = np.percentile(np.abs(signed_map), 99) + 1e-8
        signed_map = np.clip(signed_map / limit, -1, 1)
        original = denormalize(image_tensor)

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        axes[0].imshow(original)
        axes[0].set_title("Original Image", fontname="Times New Roman", fontweight="bold", fontsize=18)

        im = axes[1].imshow(signed_map, cmap="seismic", vmin=-1, vmax=1)
        axes[1].set_title("SHAP Heatmap", fontname="Times New Roman", fontweight="bold", fontsize=18)
        fig.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)

        axes[2].imshow(original)
        axes[2].imshow(
            signed_map, cmap="seismic", vmin=-1, vmax=1,
            alpha=0.48, interpolation="bilinear"
        )
        axes[2].set_title("SHAP Overlay", fontname="Times New Roman", fontweight="bold", fontsize=18)

        for ax in axes:
            ax.axis("off")

        fig.suptitle(
            f"{class_name} | True: {CLASS_NAMES[true_label]} | Explained: {CLASS_NAMES[predicted_class]}",
            fontname="Times New Roman", fontweight="bold", fontsize=16
        )
        plt.tight_layout()
        safe_name = class_name.replace(" ", "_")
        plt.savefig(
            os.path.join(OUTPUT_DIR, f"SHAP_{safe_name}.png"),
            dpi=300, bbox_inches="tight"
        )
        plt.close()


# ================================================================
# 11. DISEASE SEVERITY ESTIMATION AND MANAGEMENT
# ================================================================

def estimate_visual_severity(image_path, predicted_class):
    """
    Estimate visible lesion-area proportion using image color/texture cues.
    This is a visual proxy, not a laboratory-confirmed severity grade.
    """
    if predicted_class == "Healthy":
        return 0.0, "Healthy"

    bgr = cv2.imread(str(image_path))
    if bgr is None:
        return None, "Not available"

    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)

    # Brown/yellow necrotic and rust-like lesion color ranges
    brown_mask = (
        (h >= 3) & (h <= 35) &
        (s >= 35) & (v >= 25) & (v <= 230)
    )
    dark_necrotic_mask = (v < 75) & (s > 25)
    lesion_mask = brown_mask | dark_necrotic_mask

    kernel = np.ones((3, 3), np.uint8)
    lesion_mask = cv2.morphologyEx(
        lesion_mask.astype(np.uint8), cv2.MORPH_OPEN, kernel
    )
    lesion_fraction = float(lesion_mask.sum() / lesion_mask.size)

    if lesion_fraction < 0.05:
        severity = "Mild"
    elif lesion_fraction < 0.15:
        severity = "Moderate"
    else:
        severity = "Severe"

    return lesion_fraction, severity


MANAGEMENT_GUIDANCE = {
    "Healthy": {
        "action": "No disease treatment indicated from this image. Continue routine scouting.",
        "prevention": "Use clean seed, maintain balanced nutrition, avoid prolonged leaf wetness, and monitor the crop regularly."
    },
    "Northern Leaf Blight": {
        "action": "Remove or manage heavily infected crop residue where practical. Consider locally registered disease-control options only when field scouting and local extension guidance justify treatment.",
        "prevention": "Use resistant or tolerant hybrids, rotate crops, manage residue, and avoid excessive plant stress."
    },
    "Gray Leaf Spot": {
        "action": "Assess disease spread in the field and protect the canopy when justified by local disease-risk guidance. Use only locally registered products according to their labels.",
        "prevention": "Improve residue management, rotate crops, use tolerant hybrids, and reduce extended leaf-wetness conditions where feasible."
    },
    "Common Rust": {
        "action": "Scout surrounding plants and monitor disease progression. Seek local extension advice before applying a registered fungicide.",
        "prevention": "Use resistant hybrids where available and monitor the crop during cool, humid conditions."
    }
}


def get_management_recommendation(predicted_class, confidence, severity):
    guidance = MANAGEMENT_GUIDANCE[predicted_class]

    if predicted_class == "Healthy":
        priority = "Routine monitoring"
    elif severity == "Severe":
        priority = "High: field inspection and local agronomic consultation"
    elif severity == "Moderate":
        priority = "Medium: inspect spread and monitor frequently"
    else:
        priority = "Watch: confirm symptoms and continue scouting"

    return {
        "Predicted Disease": predicted_class,
        "Model Confidence": round(float(confidence), 4),
        "Visual Severity": severity,
        "Management Priority": priority,
        "Recommended Action": guidance["action"],
        "Preventive Measures": guidance["prevention"]
    }


def save_management_results(model, test_set, test_loader, thresholds):
    model.eval()
    rows = []

    # Obtain the image path for each test subset item.
    for i in range(len(test_set)):
        image_tensor, true_label = test_set[i]
        with torch.no_grad():
            logits = model(image_tensor.unsqueeze(0).to(DEVICE))
            probs = torch.softmax(logits, dim=1).cpu().numpy()[0]

        calibrated = probs / np.maximum(thresholds, 1e-4)
        pred_idx = int(calibrated.argmax())
        pred_class = CLASS_NAMES[pred_idx]
        confidence = float(probs[pred_idx])

        if isinstance(test_set, Subset):
            original_dataset = test_set.dataset
            original_index = test_set.indices[i]
            image_path = original_dataset.samples[original_index][0]
        else:
            image_path = test_set.samples[i][0]

        lesion_fraction, severity = estimate_visual_severity(image_path, pred_class)
        recommendation = get_management_recommendation(
            pred_class, confidence, severity
        )

        rows.append({
            "Image": os.path.basename(image_path),
            "True Class": CLASS_NAMES[true_label],
            "Predicted Class": pred_class,
            "Lesion Area Fraction": lesion_fraction,
            **recommendation
        })

    pd.DataFrame(rows).to_csv(
        os.path.join(OUTPUT_DIR, "disease_management_recommendations.csv"),
        index=False
    )

    with open(os.path.join(OUTPUT_DIR, "disease_management_recommendations.json"), "w") as f:
        json.dump(rows, f, indent=4)


# ================================================================
# 12. MAIN EXECUTION
# ================================================================

def main():
    print("=" * 72)
    print("MLPF + SDRGNN + HEOA MAIZE LEAF DISEASE CLASSIFICATION")
    print("=" * 72)

    train_loader, val_loader, test_loader, train_set, val_set, test_set = make_loaders()

    model = SDRGNN(num_classes=len(CLASS_NAMES)).to(DEVICE)
    print("\nModel parameters:", sum(p.numel() for p in model.parameters() if p.requires_grad))

    model = train_model(model, train_loader, val_loader, train_set)

    # HEOA optimizes class-specific decision thresholds using validation labels.
    val_probabilities, val_labels = collect_probabilities(model, val_loader)
    best_thresholds, best_val_f1 = heoa_optimize_thresholds(
        val_probabilities, val_labels
    )

    print("\nHEOA OPTIMIZED CLASS THRESHOLDS")
    for name, value in zip(CLASS_NAMES, best_thresholds):
        print(f"{name:24s}: {value:.4f}")
    print(f"Best validation macro-F1: {best_val_f1:.4f}")

    np.save(
        os.path.join(OUTPUT_DIR, "heoa_class_thresholds.npy"),
        best_thresholds
    )

    with open(os.path.join(OUTPUT_DIR, "model_configuration.json"), "w") as f:
        json.dump({
            "classes": CLASS_NAMES,
            "image_size": IMAGE_SIZE,
            "mlpf_particles": MLPF_PARTICLES,
            "graph_neighbors": GRAPH_NEIGHBORS,
            "spectral_loss_weight": SPECTRAL_LOSS_WEIGHT,
            "heoa_thresholds": best_thresholds.tolist(),
            "device": str(DEVICE)
        }, f, indent=4)

    evaluate_test_set(model, test_loader, best_thresholds)

    # Explainability outputs for one held-out image from each available class.
    save_gradcam_examples(model, test_set)
    save_shap_examples(model, train_set, test_set)

    # Image-based severity proxy and disease-specific management guidance.
    save_management_results(model, test_set, test_loader, best_thresholds)

    print("\nCompleted. Results saved in:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()

