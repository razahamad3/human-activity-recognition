"""
Human Activity Recognition — Hybrid Machine Learning on the UCI HAR Dataset
----------------------------------------------------------------------------
Companion project to the paper:
    "Hybrid Machine Learning Techniques to Detect Real-Time Human Activity
     Using UCI Dataset" (EAI Endorsed Transactions on Internet of Things).

This script trains and compares three classifiers — a Support Vector Machine,
a Random Forest, and a Multi-Layer Perceptron — plus a soft-voting ensemble
that combines them (the "hybrid" model), on the public UCI Human Activity
Recognition Using Smartphones dataset (561 sensor features, 6 activities:
walking, walking upstairs, walking downstairs, sitting, standing, laying).

The dataset is downloaded automatically from the UCI Machine Learning
Repository on first run and cached under data/.

Outputs:
    - results/metrics.json       (accuracy + macro-F1 for every model)
    - results/confusion_matrix.png (confusion matrix of the best model)

Run:
    python train.py
"""

import json
import urllib.request
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    ConfusionMatrixDisplay,
)
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

RANDOM_STATE = 42
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"
DATASET_URL = (
    "https://archive.ics.uci.edu/static/public/240/"
    "human+activity+recognition+using+smartphones.zip"
)
DATASET_DIR = DATA_DIR / "UCI HAR Dataset"


# ---------------------------------------------------------------------------
# 1. Dataset download / loading
# ---------------------------------------------------------------------------
def ensure_dataset() -> Path:
    """Download and extract the UCI HAR dataset if it is not already cached."""
    if (DATASET_DIR / "train" / "X_train.txt").exists():
        return DATASET_DIR
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    outer_zip = DATA_DIR / "har_outer.zip"
    print(f"Downloading UCI HAR dataset from {DATASET_URL} ...")
    urllib.request.urlretrieve(DATASET_URL, outer_zip)
    with zipfile.ZipFile(outer_zip) as zf:
        zf.extractall(DATA_DIR)
    inner_zip = DATA_DIR / "UCI HAR Dataset.zip"
    with zipfile.ZipFile(inner_zip) as zf:
        zf.extractall(DATA_DIR)
    return DATASET_DIR


def load_split(split: str):
    X = pd.read_csv(
        DATASET_DIR / split / f"X_{split}.txt", sep=r"\s+", header=None
    ).values
    y = pd.read_csv(
        DATASET_DIR / split / f"y_{split}.txt", sep=r"\s+", header=None
    ).values.ravel()
    return X, y


def load_activity_labels() -> dict:
    labels = {}
    with open(DATASET_DIR / "activity_labels.txt") as f:
        for line in f:
            code, name = line.split()
            labels[int(code)] = name.replace("_", " ").title()
    return labels


# ---------------------------------------------------------------------------
# 2. Models
# ---------------------------------------------------------------------------
def build_models() -> dict:
    svm = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("svc", SVC(C=10, gamma="scale", probability=True,
                        random_state=RANDOM_STATE)),
        ]
    )
    rf = RandomForestClassifier(
        n_estimators=300, n_jobs=-1, random_state=RANDOM_STATE
    )
    mlp = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "mlp",
                MLPClassifier(
                    hidden_layer_sizes=(128, 64),
                    activation="relu",
                    max_iter=300,
                    early_stopping=True,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    hybrid = VotingClassifier(
        estimators=[("svm", svm), ("rf", rf), ("mlp", mlp)],
        voting="soft",
    )
    return {
        "SVM (RBF)": svm,
        "Random Forest": rf,
        "MLP (128, 64)": mlp,
        "Hybrid Ensemble (soft voting)": hybrid,
    }


# ---------------------------------------------------------------------------
# 3. Train / evaluate
# ---------------------------------------------------------------------------
def main() -> None:
    ensure_dataset()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    X_train, y_train = load_split("train")
    X_test, y_test = load_split("test")
    labels = load_activity_labels()
    label_names = [labels[c] for c in sorted(labels)]

    print(f"Train: {X_train.shape}  Test: {X_test.shape}")
    print(f"Activities: {label_names}\n")

    metrics = {}
    predictions = {}
    for name, model in build_models().items():
        print(f"Training {name} ...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        predictions[name] = y_pred
        metrics[name] = {
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "macro_f1": round(float(f1_score(y_test, y_pred, average="macro")), 4),
        }
        print(f"  accuracy={metrics[name]['accuracy']:.4f}  "
              f"macro-F1={metrics[name]['macro_f1']:.4f}")

    best_name = max(metrics, key=lambda k: metrics[k]["accuracy"])
    print(f"\nBest model: {best_name}")
    print(classification_report(y_test, predictions[best_name],
                                target_names=label_names))

    cm = confusion_matrix(y_test, predictions[best_name])
    fig, ax = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay(cm, display_labels=label_names).plot(
        ax=ax, cmap="Blues", xticks_rotation=30, colorbar=False
    )
    ax.set_title(f"Confusion matrix — {best_name} (UCI HAR test set)")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    with open(RESULTS_DIR / "metrics.json", "w") as f:
        json.dump(
            {
                "dataset": "UCI Human Activity Recognition Using Smartphones",
                "train_samples": int(len(X_train)),
                "test_samples": int(len(X_test)),
                "n_features": int(X_train.shape[1]),
                "models": metrics,
                "best_model": best_name,
            },
            f,
            indent=2,
        )
    print(f"Saved {RESULTS_DIR / 'metrics.json'}")
    print(f"Saved {RESULTS_DIR / 'confusion_matrix.png'}")


if __name__ == "__main__":
    main()
