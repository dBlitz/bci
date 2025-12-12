"""Metrics utilities for BCI experiments."""
import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score
from typing import Dict, Tuple
import torch


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Compute classification metrics.

    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels

    Returns:
        Dictionary with accuracy, balanced_accuracy, f1_macro, f1_weighted
    """
    return {
        'accuracy': accuracy_score(y_true, y_pred),
        'balanced_accuracy': balanced_accuracy_score(y_true, y_pred),
        'f1_macro': f1_score(y_true, y_pred, average='macro'),
        'f1_weighted': f1_score(y_true, y_pred, average='weighted')
    }


def compute_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, normalize: bool = True) -> np.ndarray:
    """
    Compute confusion matrix.

    Args:
        y_true: Ground truth labels
        y_pred: Predicted labels
        normalize: Whether to normalize by row (true class)

    Returns:
        Confusion matrix
    """
    cm = confusion_matrix(y_true, y_pred)
    if normalize:
        cm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    return cm


def information_transfer_rate(accuracy: float, n_classes: int, trial_duration: float) -> float:
    """
    Compute Information Transfer Rate (ITR) in bits per minute.

    Based on Wolpaw et al. 2000 formula.

    Args:
        accuracy: Classification accuracy (0-1)
        n_classes: Number of classes
        trial_duration: Duration of each trial in seconds

    Returns:
        ITR in bits per minute
    """
    if accuracy <= 0 or accuracy >= 1:
        return 0.0

    p = accuracy
    n = n_classes

    # Bits per trial
    if p == 1.0:
        bits = np.log2(n)
    else:
        bits = np.log2(n) + p * np.log2(p) + (1 - p) * np.log2((1 - p) / (n - 1))

    # Convert to bits per minute
    trials_per_min = 60.0 / trial_duration
    return bits * trials_per_min


class EarlyStopping:
    """Early stopping to prevent overfitting."""

    def __init__(self, patience: int = 10, min_delta: float = 0.0, mode: str = 'min'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.best_model_state = None

    def __call__(self, score: float, model: torch.nn.Module) -> bool:
        if self.best_score is None:
            self.best_score = score
            self.best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            return False

        if self.mode == 'min':
            improved = score < self.best_score - self.min_delta
        else:
            improved = score > self.best_score + self.min_delta

        if improved:
            self.best_score = score
            self.best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True

        return self.early_stop

    def load_best_model(self, model: torch.nn.Module):
        if self.best_model_state is not None:
            model.load_state_dict(self.best_model_state)
