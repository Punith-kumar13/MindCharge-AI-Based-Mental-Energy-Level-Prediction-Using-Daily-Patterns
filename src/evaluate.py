from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import classification_report


def evaluate_saved_model(feature_path: Path, model_path: Path):
    bundle = joblib.load(model_path)
    df = pd.read_csv(feature_path)
    X = df[bundle["feature_names"]].values
    y = bundle["label_encoder"].transform(df["label"].values)

    X_scaled = bundle["scaler"].transform(X)
    meta_features = np.hstack([model.predict_proba(X_scaled) for model in bundle["base_models"]])
    preds = bundle["meta_model"].predict(meta_features)

    return classification_report(y, preds, target_names=bundle["label_encoder"].classes_)


if __name__ == "__main__":
    report = evaluate_saved_model(Path("data/features/feature_set.csv"), Path("models/stacking_bundle.pkl"))
    print(report)
