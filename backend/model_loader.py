from pathlib import Path
from typing import Dict, Tuple

import joblib
import numpy as np


class ModelLoader:
    def __init__(self, model_path: Path):
        self.model_path = Path(model_path)
        self.bundle = joblib.load(self.model_path)

    @property
    def feature_names(self):
        return self.bundle["feature_names"]

    def predict(self, features: Dict[str, float]) -> Tuple[str, float, Dict[str, float]]:
        X = np.array([features[name] for name in self.feature_names], dtype=float).reshape(1, -1)
        X_scaled = self.bundle["scaler"].transform(X)
        meta_features = np.hstack([model.predict_proba(X_scaled) for model in self.bundle["base_models"]])
        probs = self.bundle["meta_model"].predict_proba(meta_features)[0]
        label_idx = int(np.argmax(probs))
        label = self.bundle["label_encoder"].inverse_transform([label_idx])[0]
        confidence = float(probs[label_idx])
        class_probs = {
            self.bundle["label_encoder"].classes_[i]: float(probs[i]) for i in range(len(probs))
        }
        return label, confidence, class_probs
