import json
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelBinarizer, LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression

from src.utils import RANDOM_STATE, ensure_dirs, save_json


class StackingEnsemble:
    def __init__(self, base_models, meta_model, n_splits=5, random_state=RANDOM_STATE):
        self.base_models = base_models
        self.meta_model = meta_model
        self.n_splits = n_splits
        self.random_state = random_state

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        n_classes = len(self.classes_)
        self.base_models_ = [clone(model) for model in self.base_models]
        self.meta_model_ = clone(self.meta_model)

        oof_predictions = np.zeros((X.shape[0], n_classes * len(self.base_models_)))
        kfold = StratifiedKFold(n_splits=self.n_splits, shuffle=True, random_state=self.random_state)

        for model_idx, model in enumerate(self.base_models_):
            oof_model = np.zeros((X.shape[0], n_classes))
            for train_idx, val_idx in kfold.split(X, y):
                model_clone = clone(model)
                model_clone.fit(X[train_idx], y[train_idx])
                oof_model[val_idx] = model_clone.predict_proba(X[val_idx])
            model.fit(X, y)
            start = model_idx * n_classes
            end = start + n_classes
            oof_predictions[:, start:end] = oof_model

        self.meta_model_.fit(oof_predictions, y)
        return self

    def predict_proba(self, X):
        meta_features = np.hstack([model.predict_proba(X) for model in self.base_models_])
        return self.meta_model_.predict_proba(meta_features)

    def predict(self, X):
        meta_features = np.hstack([model.predict_proba(X) for model in self.base_models_])
        return self.meta_model_.predict(meta_features)


def evaluate_model(model, X, y, label_encoder: LabelEncoder, output_dir: Path, prefix: str) -> Dict:
    preds = model.predict(X)
    probs = model.predict_proba(X)

    metrics = {
        "accuracy": float(accuracy_score(y, preds)),
        "precision": float(precision_score(y, preds, average="macro", zero_division=0)),
        "recall": float(recall_score(y, preds, average="macro", zero_division=0)),
        "f1_score": float(f1_score(y, preds, average="macro", zero_division=0)),
        "classification_report": classification_report(y, preds, target_names=label_encoder.classes_, zero_division=0),
    }

    cm = confusion_matrix(y, preds)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=label_encoder.classes_)
    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    cm_path = output_dir / f"confusion_matrix_{prefix}.png"
    fig.tight_layout()
    fig.savefig(cm_path, dpi=200)
    plt.close(fig)

    lb = LabelBinarizer()
    y_bin = lb.fit_transform(y)
    if y_bin.shape[1] == 1:
        y_bin = np.hstack([1 - y_bin, y_bin])

    roc_auc = roc_auc_score(y_bin, probs, average="macro", multi_class="ovr")
    metrics["roc_auc_macro"] = float(roc_auc)

    fig, ax = plt.subplots(figsize=(6, 5))
    for i, class_name in enumerate(label_encoder.classes_):
        fpr, tpr, _ = roc_curve(y_bin[:, i], probs[:, i])
        ax.plot(fpr, tpr, label=f"{class_name}")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"ROC Curve ({prefix})")
    ax.legend(loc="lower right")
    roc_path = output_dir / f"roc_curve_{prefix}.png"
    fig.tight_layout()
    fig.savefig(roc_path, dpi=200)
    plt.close(fig)

    return metrics


def train_pipeline(feature_path: Path, model_dir: Path) -> Tuple[Dict, Dict]:
    ensure_dirs(model_dir)
    df = pd.read_csv(feature_path)

    feature_cols = [
        "delta",
        "theta",
        "alpha",
        "beta",
        "gamma",
        "alpha_theta_ratio",
        "beta_theta_ratio",
        "attention",
        "meditation",
        "sleep_duration",
        "screen_time",
        "activity_level",
    ]

    X = df[feature_cols].values
    y = df["label"].values

    label_encoder = LabelEncoder()
    y_enc = label_encoder.fit_transform(y)

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y_enc, test_size=0.3, stratify=y_enc, random_state=RANDOM_STATE
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=RANDOM_STATE
    )

    scaler = StandardScaler().fit(X_train)
    X_train_s = scaler.transform(X_train)
    X_val_s = scaler.transform(X_val)

    base_models = [
        RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE),
        SVC(probability=True, kernel="rbf", C=2.0, gamma="scale", random_state=RANDOM_STATE),
        GradientBoostingClassifier(random_state=RANDOM_STATE),
        KNeighborsClassifier(n_neighbors=7),
    ]

    meta_model = LogisticRegression(max_iter=2000, multi_class="multinomial")

    stacker = StackingEnsemble(base_models, meta_model)
    stacker.fit(X_train_s, y_train)

    val_metrics = evaluate_model(stacker, X_val_s, y_val, label_encoder, model_dir, prefix="val")

    scaler_final = StandardScaler().fit(np.vstack([X_train, X_val]))
    X_trainval_s = scaler_final.transform(np.vstack([X_train, X_val]))
    X_test_s = scaler_final.transform(X_test)

    stacker_final = StackingEnsemble(base_models, meta_model)
    stacker_final.fit(X_trainval_s, np.concatenate([y_train, y_val]))

    test_metrics = evaluate_model(stacker_final, X_test_s, y_test, label_encoder, model_dir, prefix="test")

    bundle = {
        "base_models": stacker_final.base_models_,
        "meta_model": stacker_final.meta_model_,
        "scaler": scaler_final,
        "label_encoder": label_encoder,
        "feature_names": feature_cols,
    }

    model_path = model_dir / "stacking_bundle.pkl"
    joblib.dump(bundle, model_path)

    metrics_path = model_dir / "metrics.json"
    save_json({"validation": val_metrics, "test": test_metrics}, metrics_path)

    feature_defaults = df[feature_cols].median().to_dict()
    info = {
        "model_path": str(model_path),
        "feature_count": len(feature_cols),
        "classes": label_encoder.classes_.tolist(),
        "dataset": "Confused EEG (wanghaohan/confused-eeg)",
        "feature_defaults": feature_defaults,
    }
    save_json(info, model_dir / "model_info.json")

    return val_metrics, test_metrics


if __name__ == "__main__":
    feature_path = Path("data/features/feature_set.csv")
    model_dir = Path("models")
    train_pipeline(feature_path, model_dir)
