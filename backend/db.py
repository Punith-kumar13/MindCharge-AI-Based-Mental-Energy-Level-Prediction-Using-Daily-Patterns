import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List

DB_NAME = "predictions.db"


def get_connection(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                prediction TEXT NOT NULL,
                confidence REAL NOT NULL,
                class_probabilities TEXT NOT NULL,
                features TEXT NOT NULL
            )
            """
        )
        conn.commit()


def insert_prediction(db_path: Path, payload: Dict[str, Any]) -> None:
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO predictions (created_at, prediction, confidence, class_probabilities, features)
            VALUES (:created_at, :prediction, :confidence, :class_probabilities, :features)
            """,
            payload,
        )
        conn.commit()


def fetch_history(db_path: Path, limit: int = 200) -> List[Dict[str, Any]]:
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, created_at, prediction, confidence, class_probabilities, features
            FROM predictions
            ORDER BY id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()

    history = []
    for row in rows:
        history.append(
            {
                "id": row["id"],
                "created_at": row["created_at"],
                "prediction": row["prediction"],
                "confidence": row["confidence"],
                "class_probabilities": json.loads(row["class_probabilities"]),
                "features": json.loads(row["features"]),
            }
        )
    return history
