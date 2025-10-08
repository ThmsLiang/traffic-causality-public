#!/usr/bin/env python3
"""
update_model.py
---------------
Nightly (or on‑demand) job that ingests freshly reviewed labels and
re‑trains the causal‑link Random Forest.

Directory layout (relative to this script):

    data/
        labels_seed.csv   – canonical label store (src,dst,label)
        labels_new.csv    – appended by ui/review.py   (src,dst,label)
        pair_feats.parquet
        pair_scores.parquet
"""

from __future__ import annotations

import os
import json
from pathlib import Path
import pandas as pd

import src.train_classifier as tc  # re‑use the functions you already tested

# ─── paths ──────────────────────────────────────────────────────────────────────
WORKDIR = Path(__file__).resolve().parents[1] / "workdir"
WORKDIR.mkdir(exist_ok=True)

DATA_DIR = Path("data")
NEW_FILE = WORKDIR / "labels_new.csv"
SEED_FILE = WORKDIR / "labels_seed.csv"


# ─── helper: merge feedback ─────────────────────────────────────────────────────
def merge_new_labels() -> int:
    """
    Move rows from labels_new.csv into labels_seed.csv.
    Returns the number of *new* labels added (after de‑duplication).
    """
    if not NEW_FILE.exists() or NEW_FILE.stat().st_size == 0:
        print("No new labels to ingest.")
        return 0

    new_df = pd.read_csv(NEW_FILE, dtype={"src": int, "dst": int, "lag": int, "label": int})
    print(f"Found {len(new_df)} rows in labels_new.csv")

    if SEED_FILE.exists():
        seed_df = pd.read_csv(SEED_FILE, dtype={"src": int, "dst": int, "lag": int, "label": int})
        combined = pd.concat([seed_df, new_df], ignore_index=True)
        # Keep the *latest* decision for duplicates
        combined = (
            combined.sort_values("label")  # 0 before 1 so 1 wins on dup
            .drop_duplicates(subset=["src", "dst", "lag"], keep="last")
            .reset_index(drop=True)
        )
    else:
        combined = new_df.drop_duplicates(subset=["src", "dst", "lag"]).reset_index(drop=True)

    combined.to_csv(SEED_FILE, index=False)
    os.remove(NEW_FILE)  # clear the feedback inbox

    added = len(combined) - (len(seed_df) if "seed_df" in locals() else 0)
    print(f"Merged labels: +{added} new rows (total {len(combined)})")
    return added


def get_auc_improvement() -> dict:
    """Get the AUC improvement from the last training."""
    metrics_file = WORKDIR / "auc_metrics.json"
    
    if not metrics_file.exists():
        return {"improvement": None, "current_auc": None, "previous_auc": None}
    
    try:
        with open(metrics_file, 'r') as f:
            metrics = json.load(f)
    except (json.JSONDecodeError, FileNotFoundError) as e:
        print(f"⚠️  Corrupted metrics file detected, creating fresh one. Error: {e}")
        # Remove corrupted file and return empty metrics
        try:
            metrics_file.unlink(missing_ok=True)
        except:
            pass
        return {"improvement": None, "current_auc": None, "previous_auc": None}
    
    return {
        "improvement": metrics.get("last_improvement"),
        "improvement_pct": metrics.get("last_improvement_pct"),
        "current_auc": metrics.get("current_auc"),
        "n_labels": metrics.get("current_n_labels", 0)
    }


# ---- NEW helper for the UI ----------------------------------------------------
def quick_update() -> tuple[int, dict]:
    """
    Merge labels_new.csv into labels_seed.csv and retrain immediately.
    Returns tuple of (number of new labels, AUC improvement metrics).
    """
    added = merge_new_labels()
    print("Retraining model from Streamlit…")
    
    # Get AUC before retraining (from last saved metrics)
    prev_metrics = get_auc_improvement()
    prev_auc = prev_metrics["current_auc"]
    
    # Retrain and get new AUC
    new_auc = tc.main()  # Now returns AUC
    
    # Get updated metrics with improvement
    new_metrics = get_auc_improvement()
    
    return added, new_metrics


# ─── main ────────────────────────────────────────────────────────────────────────
def main() -> None:
    added = merge_new_labels()

    # Always retrain – even if no new labels, we might have rebuilt pair_feats
    print("Retraining Random Forest...")
    auc = tc.main()  # calls the previously‑implemented training routine
    
    # Show improvement
    metrics = get_auc_improvement()
    if metrics["improvement"] is not None:
        print(f"AUC Improvement: {metrics['improvement']:+.4f} ({metrics['improvement_pct']:+.2f}%)")
    if auc is not None:
        print(f"Current AUC: {auc:.4f}")
    print("✅ Model update complete.")


if __name__ == "__main__":
    main()
