#!/usr/bin/env python3
"""
impact_calculator.py - Calculate potential AUC impact of labeling decisions
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
import src.train_classifier as tc

WORKDIR = Path(__file__).resolve().parents[1] / "workdir"
FEATS = ["pc", "A00", "A01", "A10", "A11", "lag", "net_miles"]


def calculate_impact_for_pair(pair_row: pd.Series, full_df: pd.DataFrame, n_samples: int = 2) -> dict:
    """
    Calculate the potential AUC impact of labeling a specific pair.
    
    Args:
        pair_row: Row from the dataframe representing the pair to evaluate
        full_df: Full feature+label dataframe 
        n_samples: Number of bootstrap samples to average over
        
    Returns:
        dict with 'accept_impact', 'reject_impact', 'max_impact', 'recommended_action'
    """
    # Get current labels (exclude the pair we're testing)
    current_df = full_df.copy()
    pair_mask = (
        (current_df['src'] == pair_row['src']) & 
        (current_df['dst'] == pair_row['dst']) & 
        (current_df['lag'] == pair_row['lag'])
    )
    
    # If this pair already has a label, use unlabeled version for comparison
    if current_df.loc[pair_mask, 'label'].iloc[0] != 0:
        current_df.loc[pair_mask, 'label'] = 0
    
    # Only proceed if we have both classes in current labels
    if len(np.unique(current_df['label'])) <= 1:
        return {
            'accept_impact': 0.0,
            'reject_impact': 0.0, 
            'max_impact': 0.0,
            'recommended_action': 'accept',  # Default when no baseline
            'baseline_auc': None,
            'confidence': 0.0
        }
    
    impacts_accept = []
    impacts_reject = []
    baseline_aucs = []
    
    # Bootstrap sampling for more robust estimates
    for _ in range(n_samples):
        try:
            # Split data for validation
            X, y = current_df[FEATS], current_df['label']
            X_train, X_val, y_train, y_val = train_test_split(
                X, y, test_size=0.2, stratify=y, random_state=np.random.randint(0, 10000)
            )
            
            # Train baseline model (fast version)
            rf_baseline = RandomForestClassifier(
                n_estimators=50,  # Much fewer trees for speed
                min_samples_leaf=5,  # Higher min samples for speed
                max_depth=10,  # Limit depth for speed
                class_weight="balanced",
                n_jobs=-1,
                random_state=42,
            ).fit(X_train, y_train)
            
            baseline_auc = roc_auc_score(y_val, rf_baseline.predict_proba(X_val)[:, 1])
            baseline_aucs.append(baseline_auc)
            
            # Test scenario 1: Accept (label as positive)
            df_accept = current_df.copy()
            df_accept.loc[pair_mask, 'label'] = 1
            X_acc, y_acc = df_accept[FEATS], df_accept['label']
            
            if len(np.unique(y_acc)) > 1:  # Check we still have both classes
                X_train_acc, X_val_acc, y_train_acc, y_val_acc = train_test_split(
                    X_acc, y_acc, test_size=0.2, stratify=y_acc, 
                    random_state=np.random.randint(0, 10000)
                )
                
                rf_accept = RandomForestClassifier(
                    n_estimators=50,
                    min_samples_leaf=5,
                    max_depth=10,
                    class_weight="balanced",
                    n_jobs=-1,
                    random_state=42,
                ).fit(X_train_acc, y_train_acc)
                
                accept_auc = roc_auc_score(y_val_acc, rf_accept.predict_proba(X_val_acc)[:, 1])
                impacts_accept.append(accept_auc - baseline_auc)
            else:
                impacts_accept.append(0.0)
            
            # Test scenario 2: Reject (keep as negative) - already set above
            impacts_reject.append(0.0)  # Rejecting means keeping current state
            
        except Exception as e:
            # Handle edge cases gracefully
            impacts_accept.append(0.0)
            impacts_reject.append(0.0)
            baseline_aucs.append(0.5)  # Default AUC
    
    # Calculate average impacts
    avg_accept_impact = np.mean(impacts_accept)
    avg_reject_impact = np.mean(impacts_reject)
    avg_baseline_auc = np.mean(baseline_aucs)
    
    # Determine recommendation
    if avg_accept_impact > avg_reject_impact:
        recommended_action = 'accept'
        max_impact = avg_accept_impact
    else:
        recommended_action = 'reject'
        max_impact = abs(avg_reject_impact)
    
    # Calculate confidence (inverse of standard deviation)
    confidence = 1.0 / (1.0 + np.std(impacts_accept + impacts_reject))
    
    return {
        'accept_impact': avg_accept_impact,
        'reject_impact': avg_reject_impact,
        'max_impact': max_impact,
        'recommended_action': recommended_action,
        'baseline_auc': avg_baseline_auc,
        'confidence': confidence
    }


def get_impact_ranked_pairs(pairs_df: pd.DataFrame, full_df: pd.DataFrame, 
                           candidate_size: int = 20, final_size: int = 5) -> pd.DataFrame:
    """
    Select and rank pairs by their potential AUC impact.
    
    Args:
        pairs_df: Candidate pairs (already filtered for uncertainty etc.)
        full_df: Full feature+label dataframe
        candidate_size: Number of pairs to calculate impact for
        final_size: Number of top pairs to return
        
    Returns:
        DataFrame with impact metrics added, sorted by max_impact descending
    """
    # Randomly sample candidates to avoid computational explosion
    if len(pairs_df) > candidate_size:
        sample_pairs = pairs_df.sample(n=candidate_size, random_state=42).copy()
    else:
        sample_pairs = pairs_df.copy()
    
    # Calculate impact for each pair
    impact_results = []
    for idx, row in sample_pairs.iterrows():
        impact = calculate_impact_for_pair(row, full_df, n_samples=1)  # Single sample for speed
        impact_results.append(impact)
    
    # Add impact metrics to dataframe
    for key in ['accept_impact', 'reject_impact', 'max_impact', 'recommended_action', 'confidence']:
        sample_pairs[key] = [r[key] for r in impact_results]
    
    # Sort by max impact (descending) and return top pairs
    return sample_pairs.nlargest(final_size, 'max_impact').reset_index(drop=True)