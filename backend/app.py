import os
import sys
from pathlib import Path
from typing import Dict

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request
from flask_cors import CORS

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from backend.db import fetch_history, init_db, insert_prediction
from backend.model_loader import ModelLoader
from src.feature_extraction import extract_bandpowers
from src.preprocessing import DEFAULT_SAMPLE_RATE, preprocess_signal


MODEL_PATH = ROOT_DIR / "models" / "stacking_bundle.pkl"
MODEL_INFO_PATH = ROOT_DIR / "models" / "model_info.json"
DB_PATH = ROOT_DIR / "data" / "processed" / "predictions.db"


def create_app(model_path: Path = MODEL_PATH) -> Flask:
    app = Flask(
        __name__,
        template_folder=str(ROOT_DIR / "frontend" / "templates"),
        static_folder=str(ROOT_DIR / "frontend" / "static"),
    )
    app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0
    CORS(app)

    model = ModelLoader(model_path)
    init_db(DB_PATH)

    def parse_float(value, name: str) -> float:
        try:
            return float(value)
        except (TypeError, ValueError):
            raise ValueError(f"Invalid or missing value for {name}")

    def features_from_bandpowers(data: Dict[str, float]) -> Dict[str, float]:
        delta = parse_float(data.get("delta"), "delta")
        theta = parse_float(data.get("theta"), "theta")
        alpha = parse_float(data.get("alpha"), "alpha")
        beta = parse_float(data.get("beta"), "beta")
        gamma = parse_float(data.get("gamma"), "gamma")
        attention = parse_float(data.get("attention"), "attention")
        meditation = parse_float(data.get("meditation"), "meditation")
        sleep_duration = parse_float(data.get("sleep_duration"), "sleep_duration")
        screen_time = parse_float(data.get("screen_time"), "screen_time")
        activity_level = parse_float(data.get("activity_level"), "activity_level")

        alpha_theta_ratio = alpha / (theta + 1e-6)
        beta_theta_ratio = beta / (theta + 1e-6)

        return {
            "delta": delta,
            "theta": theta,
            "alpha": alpha,
            "beta": beta,
            "gamma": gamma,
            "alpha_theta_ratio": alpha_theta_ratio,
            "beta_theta_ratio": beta_theta_ratio,
            "attention": attention,
            "meditation": meditation,
            "sleep_duration": sleep_duration,
            "screen_time": screen_time,
            "activity_level": activity_level,
        }

    def features_from_file(file_storage, data: Dict[str, float]) -> Dict[str, float]:
        csv = pd.read_csv(file_storage)
        numeric_cols = csv.select_dtypes(include=["number"]).columns
        if len(numeric_cols) == 0:
            raise ValueError("Uploaded file must contain at least one numeric column")
        signal = csv[numeric_cols[0]].dropna().values.astype(float)
        if len(signal) < 16:
            raise ValueError("Uploaded signal is too short for feature extraction")
        processed = preprocess_signal(signal, fs=DEFAULT_SAMPLE_RATE)
        bandpowers = extract_bandpowers(processed, fs=DEFAULT_SAMPLE_RATE)

        data = {
            **bandpowers,
            "attention": data.get("attention"),
            "meditation": data.get("meditation"),
            "sleep_duration": data.get("sleep_duration"),
            "screen_time": data.get("screen_time"),
            "activity_level": data.get("activity_level"),
        }
        return features_from_bandpowers(data)

    @app.route("/")
    def index():
        return render_template("index.html")

    @app.after_request
    def add_no_cache_headers(response):
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        response.headers["Pragma"] = "no-cache"
        response.headers["Expires"] = "0"
        return response

    @app.route("/health")
    def health():
        return jsonify({"status": "ok"})

    @app.route("/model-info")
    def model_info():
        if MODEL_INFO_PATH.exists():
            with open(MODEL_INFO_PATH, "r", encoding="utf-8") as f:
                return jsonify(json.load(f))
        return jsonify({"model_path": str(model_path), "features": model.feature_names})

    @app.route("/predict", methods=["POST"])
    def predict():
        try:
            if request.files:
                file_storage = request.files.get("eeg_file")
                if not file_storage:
                    raise ValueError("Missing eeg_file in upload")
                payload = request.form.to_dict()
                features = features_from_file(file_storage, payload)
            else:
                payload = request.get_json(force=True)
                features = features_from_bandpowers(payload)

            label, confidence, class_probs = model.predict(features)

            insert_prediction(
                DB_PATH,
                {
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    "prediction": label,
                    "confidence": confidence,
                    "class_probabilities": json.dumps(class_probs),
                    "features": json.dumps(features),
                },
            )
            return jsonify(
                {
                    "prediction": label,
                    "confidence": confidence,
                    "class_probabilities": class_probs,
                }
            )
        except Exception as exc:
            return jsonify({"error": str(exc)}), 400

    @app.route("/history")
    def history():
        try:
            limit = int(request.args.get("limit", 200))
            limit = max(1, min(limit, 1000))
            return jsonify({"items": fetch_history(DB_PATH, limit=limit)})
        except Exception as exc:
            return jsonify({"error": str(exc)}), 400

    return app


if __name__ == "__main__":
    app = create_app()
    app.run(host="0.0.0.0", port=5000, debug=False)
