#!/usr/bin/env python3
"""
Evaluate the trained model and generate visualizations.
"""

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix, roc_curve, precision_recall_curve,
    roc_auc_score, accuracy_score, precision_score, recall_score, f1_score
)
import joblib

# Setup paths
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
EMBEDDINGS_DIR = DATA_DIR / "embeddings"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

REPORTS_DIR.mkdir(parents=True, exist_ok=True)

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 8)

def load_data_and_model():
    """Load embeddings, labels, and trained model."""
    embeddings_file = EMBEDDINGS_DIR / "embeddings.npy"
    labels_file = EMBEDDINGS_DIR / "labels.csv"
    model_file = MODELS_DIR / "model.joblib"
    scaler_file = MODELS_DIR / "scaler.joblib"
    
    X = np.load(embeddings_file)
    df = pd.read_csv(labels_file)
    y = df['label'].values
    
    model = joblib.load(model_file)
    scaler = joblib.load(scaler_file)
    
    return X, y, model, scaler

def find_optimal_threshold(y_true, y_proba):
    """Find optimal threshold using F1 score."""
    thresholds = np.arange(0.1, 0.95, 0.05)
    f1_scores = []
    
    for threshold in thresholds:
        y_pred = (y_proba >= threshold).astype(int)
        f1 = f1_score(y_true, y_pred)
        f1_scores.append(f1)
    
    optimal_idx = np.argmax(f1_scores)
    optimal_threshold = thresholds[optimal_idx]
    optimal_f1 = f1_scores[optimal_idx]
    
    return optimal_threshold, optimal_f1, thresholds, f1_scores

def plot_confusion_matrix(y_true, y_pred, save_path):
    """Plot and save confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['not_me', 'me'],
                yticklabels=['not_me', 'me'])
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved confusion matrix to {save_path}")

def plot_roc_curve(y_true, y_proba, save_path):
    """Plot and save ROC curve."""
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    auc = roc_auc_score(y_true, y_proba)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, label=f'ROC Curve (AUC = {auc:.3f})', linewidth=2)
    plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved ROC curve to {save_path}")

def plot_pr_curve(y_true, y_proba, save_path):
    """Plot and save Precision-Recall curve."""
    precision, recall, _ = precision_recall_curve(y_true, y_proba)
    pr_auc = np.trapz(precision, recall)
    
    plt.figure(figsize=(8, 6))
    plt.plot(recall, precision, label=f'PR Curve (AUC = {pr_auc:.3f})', linewidth=2)
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.title('Precision-Recall Curve')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved PR curve to {save_path}")

def plot_threshold_analysis(thresholds, f1_scores, optimal_threshold, save_path):
    """Plot threshold analysis."""
    plt.figure(figsize=(10, 6))
    plt.plot(thresholds, f1_scores, marker='o', linewidth=2, markersize=6)
    plt.axvline(optimal_threshold, color='r', linestyle='--', 
                label=f'Optimal Threshold = {optimal_threshold:.2f}')
    plt.xlabel('Threshold')
    plt.ylabel('F1 Score')
    plt.title('Threshold Analysis')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved threshold analysis to {save_path}")

def main():
    print("=" * 50)
    print("Model Evaluation")
    print("=" * 50)
    
    # Load data and model
    print("\nLoading data and model...")
    X, y, model, scaler = load_data_and_model()
    
    # Scale features
    X_scaled = scaler.transform(X)
    
    # Get predictions
    y_pred = model.predict(X_scaled)
    y_proba = model.predict_proba(X_scaled)[:, 1]
    
    # Calculate metrics
    accuracy = accuracy_score(y, y_pred)
    precision = precision_score(y, y_pred)
    recall = recall_score(y, y_pred)
    f1 = f1_score(y, y_pred)
    auc = roc_auc_score(y, y_proba)
    
    print(f"\nMetrics (threshold=0.5):")
    print(f"  Accuracy: {accuracy:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall: {recall:.4f}")
    print(f"  F1 Score: {f1:.4f}")
    print(f"  ROC-AUC: {auc:.4f}")
    
    # Find optimal threshold
    print("\nFinding optimal threshold...")
    optimal_threshold, optimal_f1, thresholds, f1_scores = find_optimal_threshold(y, y_proba)
    print(f"Optimal threshold: {optimal_threshold:.3f} (F1={optimal_f1:.4f})")
    
    # Evaluate with optimal threshold
    y_pred_optimal = (y_proba >= optimal_threshold).astype(int)
    accuracy_optimal = accuracy_score(y, y_pred_optimal)
    precision_optimal = precision_score(y, y_pred_optimal)
    recall_optimal = recall_score(y, y_pred_optimal)
    
    print(f"\nMetrics (threshold={optimal_threshold:.3f}):")
    print(f"  Accuracy: {accuracy_optimal:.4f}")
    print(f"  Precision: {precision_optimal:.4f}")
    print(f"  Recall: {recall_optimal:.4f}")
    print(f"  F1 Score: {optimal_f1:.4f}")
    
    # Generate visualizations
    print("\nGenerating visualizations...")
    plot_confusion_matrix(y, y_pred, REPORTS_DIR / "confusion_matrix.png")
    plot_roc_curve(y, y_proba, REPORTS_DIR / "roc_curve.png")
    plot_pr_curve(y, y_proba, REPORTS_DIR / "pr_curve.png")
    plot_threshold_analysis(thresholds, f1_scores, optimal_threshold, 
                           REPORTS_DIR / "threshold_analysis.png")
    
    # Save evaluation results
    results = {
        'threshold_0.5': {
            'accuracy': float(accuracy),
            'precision': float(precision),
            'recall': float(recall),
            'f1': float(f1),
            'auc': float(auc)
        },
        'optimal_threshold': {
            'threshold': float(optimal_threshold),
            'accuracy': float(accuracy_optimal),
            'precision': float(precision_optimal),
            'recall': float(recall_optimal),
            'f1': float(optimal_f1)
        },
        'recommended_threshold': float(optimal_threshold)
    }
    
    results_file = REPORTS_DIR / "evaluation_results.json"
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\nSaved evaluation results to {results_file}")
    print("\n" + "=" * 50)
    print("Evaluation completed!")
    print("=" * 50)
    print(f"\nRecommendation: Use threshold = {optimal_threshold:.3f} for production")

if __name__ == "__main__":
    main()

