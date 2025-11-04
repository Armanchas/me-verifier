#!/usr/bin/env python3
"""
Train a Logistic Regression classifier on facial embeddings.
"""

import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report
import joblib

# Setup paths
PROJECT_ROOT = Path(__file__).parent
DATA_DIR = PROJECT_ROOT / "data"
EMBEDDINGS_DIR = DATA_DIR / "embeddings"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)

def load_embeddings():
    """
    Load embeddings and labels from disk.
    
    Returns:
        X: numpy array of embeddings (n_samples, 512)
        y: numpy array of labels (n_samples,)
    """
    embeddings_file = EMBEDDINGS_DIR / "embeddings.npy"
    labels_file = EMBEDDINGS_DIR / "labels.csv"
    
    if not embeddings_file.exists():
        raise FileNotFoundError(f"Embeddings file not found: {embeddings_file}")
    if not labels_file.exists():
        raise FileNotFoundError(f"Labels file not found: {labels_file}")
    
    X = np.load(embeddings_file)
    df = pd.read_csv(labels_file)
    y = df['label'].values
    
    if len(X) != len(y):
        raise ValueError(f"Mismatch: {len(X)} embeddings but {len(y)} labels")
    
    return X, y

def train_model(X_train, y_train, X_val, y_val):
    """
    Train a Logistic Regression classifier.
    
    Args:
        X_train: Training embeddings
        y_train: Training labels
        X_val: Validation embeddings
        y_val: Validation labels
        
    Returns:
        Trained model and scaler
    """
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    
    # Train classifier
    print("Training Logistic Regression classifier...")
    clf = LogisticRegression(max_iter=200, random_state=42, solver='lbfgs')
    clf.fit(X_train_scaled, y_train)
    
    # Evaluate on validation set
    y_val_pred = clf.predict(X_val_scaled)
    y_val_proba = clf.predict_proba(X_val_scaled)[:, 1]
    
    val_accuracy = accuracy_score(y_val, y_val_pred)
    val_auc = roc_auc_score(y_val, y_val_proba)
    
    print(f"\nValidation Metrics:")
    print(f"  Accuracy: {val_accuracy:.4f}")
    print(f"  ROC-AUC: {val_auc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_val, y_val_pred, target_names=['not_me', 'me']))
    
    return clf, scaler

def main():
    print("=" * 50)
    print("Training Face Verification Model")
    print("=" * 50)
    
    # Load data
    print("\nLoading embeddings and labels...")
    X, y = load_embeddings()
    print(f"Loaded {len(X)} samples")
    print(f"  - 'me' (label=1): {np.sum(y == 1)}")
    print(f"  - 'not_me' (label=0): {np.sum(y == 0)}")
    
    # Split data
    print("\nSplitting data into train/validation sets...")
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Training set: {len(X_train)} samples")
    print(f"Validation set: {len(X_val)} samples")
    
    # Train model
    model, scaler = train_model(X_train, y_train, X_val, y_val)
    
    # Save model and scaler
    model_file = MODELS_DIR / "model.joblib"
    scaler_file = MODELS_DIR / "scaler.joblib"
    
    joblib.dump(model, model_file)
    joblib.dump(scaler, scaler_file)
    print(f"\nSaved model to {model_file}")
    print(f"Saved scaler to {scaler_file}")
    
    # Calculate final metrics
    X_train_scaled = scaler.transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    
    train_accuracy = accuracy_score(y_train, model.predict(X_train_scaled))
    val_accuracy = accuracy_score(y_val, model.predict(X_val_scaled))
    val_auc = roc_auc_score(y_val, model.predict_proba(X_val_scaled)[:, 1])
    
    # Save metrics
    metrics = {
        'train_accuracy': float(train_accuracy),
        'val_accuracy': float(val_accuracy),
        'val_auc': float(val_auc),
        'n_train': int(len(X_train)),
        'n_val': int(len(X_val)),
        'n_features': int(X.shape[1])
    }
    
    metrics_file = REPORTS_DIR / "metrics.json"
    with open(metrics_file, 'w') as f:
        json.dump(metrics, f, indent=2)
    
    print(f"\nSaved metrics to {metrics_file}")
    print("\n" + "=" * 50)
    print("Training completed successfully!")
    print("=" * 50)

if __name__ == "__main__":
    main()

