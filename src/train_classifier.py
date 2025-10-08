#!/usr/bin/env python3
"""
train_classifier.py  –  robust against “only one class” edge‑case.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import json
from datetime import datetime
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

DATA_DIR = Path("data")
FEATS = ["pc", "A00", "A01", "A10", "A11", "lag", "net_miles"]
DIST_CSV = DATA_DIR / "station_distances.csv"

WORKDIR = Path(__file__).resolve().parents[1] / "workdir"
WORKDIR.mkdir(exist_ok=True)


# ─── helpers ─────────────────────────────────────────────────────────────────────
def load_feature_table() -> pd.DataFrame:
    return pd.read_parquet(WORKDIR / "pair_feats.parquet")


def load_labels() -> pd.DataFrame:
    lbl_path = WORKDIR / "labels_seed.csv"
    if not lbl_path.exists():
        return pd.DataFrame(columns=["src", "dst", "label"])
    return pd.read_csv(lbl_path, dtype={"src": int, "dst": int, "label": int})


def merge_feats_labels() -> pd.DataFrame:
    X = load_feature_table()  # has pc, A00..A11, lag
    y = load_labels()
    Xy = X.merge(y, on=["src", "dst", "lag"], how="left").fillna({"label": 0})

    # attach network distance
    dist = load_distance()
    Xy = Xy.merge(dist, on=["src", "dst"], how="left")
    Xy["net_miles"] = Xy["net_miles"].fillna(9999.0)  # sentinel for unknown

    return Xy


def load_distance():
    dist = pd.read_csv(
        DIST_CSV,
        dtype={"src_station_id": int, "dst_station_id": int, "dist_miles": float},
    )
    # make it symmetric so (j,i) matches too
    flipped = dist.rename(
        columns={"src_station_id": "dst_station_id", "dst_station_id": "src_station_id"}
    )
    dist = pd.concat([dist, flipped], ignore_index=True)
    return dist.rename(
        columns={
            "src_station_id": "src",
            "dst_station_id": "dst",
            "dist_miles": "net_miles",
        }
    )


def train_random_forest(df: pd.DataFrame) -> tuple[RandomForestClassifier, float | None]:
    """Returns a trained RF and validation AUC (None if only one class)."""
    X, y = df[FEATS], df["label"]

    # Guard: if both classes present we can stratify; else use full data
    if len(np.unique(y)) > 1:
        X_tr, X_val, y_tr, y_val = train_test_split(
            X, y, test_size=0.2, stratify=y, random_state=42
        )
    else:
        X_tr, y_tr = X, y
        X_val = y_val = None

    rf = RandomForestClassifier(
        n_estimators=400,
        min_samples_leaf=2,
        class_weight="balanced",
        n_jobs=-1,
        random_state=42,
    ).fit(X_tr, y_tr)

    auc = None
    if y_val is not None:
        auc = float(roc_auc_score(y_val, rf.predict_proba(X_val)[:, 1]))  # Ensure float type
        val_positives = int(y_val.sum())  # Convert numpy int64 to Python int
        total_val = len(y_val)
        print(f"Validation AUC: {auc:.4f}  (val positives = {val_positives}/{total_val})")
        print(f"Training set: {len(y_tr)} samples, Validation set: {len(y_val)} samples")
    else:
        print("Only one label class available – RF trained but AUC skipped.")

    return rf, auc


# ─── main ────────────────────────────────────────────────────────────────────────
def save_auc_metrics(auc: float | None, n_labels: int) -> None:
    """Save AUC metrics to a JSON file for tracking improvements."""
    metrics_file = WORKDIR / "auc_metrics.json"
    
    # Convert numpy types to Python native types for JSON serialization
    auc = float(auc) if auc is not None else None
    n_labels = int(n_labels)
    
    # Load existing metrics or create new
    if metrics_file.exists():
        try:
            with open(metrics_file, 'r') as f:
                metrics = json.load(f)
        except (json.JSONDecodeError, FileNotFoundError) as e:
            print(f"⚠️  Corrupted metrics file, creating fresh one. Error: {e}")
            metrics = {"history": []}
    else:
        metrics = {"history": []}
    
    # Add current metrics
    metrics["history"].append({
        "timestamp": datetime.now().isoformat(),
        "auc": auc,
        "n_labels": n_labels
    })
    
    # Keep only last 100 entries
    metrics["history"] = metrics["history"][-100:]
    
    # Calculate improvement if we have previous AUC
    if len(metrics["history"]) > 1 and auc is not None:
        prev_auc = None
        for entry in reversed(metrics["history"][:-1]):
            if entry["auc"] is not None:
                prev_auc = entry["auc"]
                break
        if prev_auc is not None:
            improvement = float(auc - prev_auc)
            improvement_pct = float(((auc - prev_auc) / prev_auc) * 100)
            metrics["last_improvement"] = improvement
            metrics["last_improvement_pct"] = improvement_pct
    
    metrics["current_auc"] = auc
    metrics["current_n_labels"] = n_labels
    
    # Atomic write to prevent corruption
    temp_file = metrics_file.with_suffix('.tmp')
    try:
        with open(temp_file, 'w') as f:
            json.dump(metrics, f, indent=2)
        temp_file.replace(metrics_file)  # Atomic move
    except Exception as e:
        print(f"⚠️  Error saving metrics: {e}")
        # Clean up temp file if it exists
        temp_file.unlink(missing_ok=True)


def main() -> float | None:
    df = merge_feats_labels()

    if len(np.unique(df["label"])) > 1:
        # Normal two‑class training
        clf, auc = train_random_forest(df)
        scores = clf.predict_proba(df[FEATS])[:, 1]
        if auc is not None:
            print(f"Model trained with AUC: {auc:.4f}")

    else:
        # Fallback: no positive labels yet
        print("⚠️  No positive examples found. " "Using raw pc as provisional scores.")
        scores = df["pc"].to_numpy()
        auc = None

    df["score"] = scores
    df["uncert"] = 1.0 - np.abs(scores - 0.5) * 2.0  # 0 = certain, 1 = uncertain

    df.to_parquet(
        WORKDIR / "pair_scores.parquet",
        engine="pyarrow",  # or "fastparquet" if you prefer
        compression="zstd",
        index=False,
    )
    print("Wrote data/pair_scores.parquet")
    
    # Save AUC metrics for tracking
    n_labels = int((df["label"] == 1).sum())  # Convert numpy int64 to Python int
    save_auc_metrics(auc, n_labels)
    
    return auc


if __name__ == "__main__":
    main()
