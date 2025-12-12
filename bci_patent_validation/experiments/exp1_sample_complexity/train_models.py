"""
Experiment 1: Train and compare baseline vs physics-informed models.

Compares:
- Model A (baseline): EEGNet on raw sensor data
- Model B (ours): EEGNet on physics-projected source estimates
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from typing import Dict, List, Tuple
import json
from tqdm import tqdm

from models.eegnet import EEGNet
from models.physics_encoder import PhysicsInformedEEGNet
from experiments.exp1_sample_complexity.simulate_data import generate_dataset, split_dataset
from utils.metrics import compute_metrics, EarlyStopping


def train_epoch(
    model: nn.Module,
    dataloader: DataLoader,
    optimizer: optim.Optimizer,
    criterion: nn.Module,
    device: torch.device
) -> float:
    """Train for one epoch."""
    model.train()
    total_loss = 0

    for X_batch, y_batch in dataloader:
        X_batch = X_batch.to(device)
        y_batch = y_batch.to(device)

        optimizer.zero_grad()
        outputs = model(X_batch)
        loss = criterion(outputs, y_batch)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(y_batch)

    return total_loss / len(dataloader.dataset)


def evaluate(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Evaluate model."""
    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for X_batch, y_batch in dataloader:
            X_batch = X_batch.to(device)
            outputs = model(X_batch)
            preds = outputs.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(y_batch.numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    accuracy = (all_preds == all_labels).mean()

    return accuracy, all_preds, all_labels


def train_model(
    model: nn.Module,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    n_epochs: int = 100,
    batch_size: int = 32,
    lr: float = 1e-3,
    patience: int = 15,
    device: torch.device = None
) -> Tuple[nn.Module, Dict]:
    """
    Train a model and return it along with training history.
    """
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = model.to(device)

    # Create dataloaders
    train_dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.long)
    )
    test_dataset = TensorDataset(
        torch.tensor(X_test, dtype=torch.float32),
        torch.tensor(y_test, dtype=torch.long)
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
    early_stopping = EarlyStopping(patience=patience, mode='max')

    history = {
        'train_loss': [],
        'train_acc': [],
        'test_acc': []
    }

    for epoch in range(n_epochs):
        train_loss = train_epoch(model, train_loader, optimizer, criterion, device)
        train_acc, _, _ = evaluate(model, train_loader, device)
        test_acc, _, _ = evaluate(model, test_loader, device)

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['test_acc'].append(test_acc)

        scheduler.step(test_acc)

        if early_stopping(test_acc, model):
            break

    early_stopping.load_best_model(model)
    return model, history


def run_sample_complexity_experiment(
    train_sizes: List[int] = [10, 25, 50, 100, 250, 500],
    n_folds: int = 5,
    snr_db: float = 5.0,
    n_epochs: int = 100,
    results_dir: Path = None
) -> Dict:
    """
    Run the sample complexity experiment.

    Compares baseline EEGNet vs physics-informed model across different
    training set sizes.
    """
    if results_dir is None:
        results_dir = Path(__file__).parent.parent.parent / 'results'
    results_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Generate full dataset
    print("Generating synthetic data...")
    X, y, leadfield = generate_dataset(
        n_trials_per_class=200,
        n_channels=64,
        n_sources=100,
        n_samples=256,
        snr_db=snr_db,
        seed=42
    )

    n_channels, n_samples = X.shape[1], X.shape[2]
    n_classes = len(np.unique(y))
    n_sources = leadfield.shape[0]

    results = {
        'train_sizes': train_sizes,
        'baseline': {'train_acc': [], 'test_acc': []},
        'physics': {'train_acc': [], 'test_acc': []}
    }

    for train_size in tqdm(train_sizes, desc="Training sizes"):
        baseline_train_accs = []
        baseline_test_accs = []
        physics_train_accs = []
        physics_test_accs = []

        for fold in range(n_folds):
            # Split data
            X_train, y_train, X_test, y_test = split_dataset(
                X, y, train_size=train_size, seed=42 + fold
            )

            # Baseline model
            baseline_model = EEGNet(
                n_channels=n_channels,
                n_samples=n_samples,
                n_classes=n_classes
            )

            baseline_model, baseline_hist = train_model(
                baseline_model, X_train, y_train, X_test, y_test,
                n_epochs=n_epochs, device=device
            )

            baseline_train_accs.append(baseline_hist['train_acc'][-1])
            baseline_test_accs.append(baseline_hist['test_acc'][-1])

            # Physics-informed model
            physics_model = PhysicsInformedEEGNet(
                leadfield=leadfield,
                n_sources=n_sources,
                n_channels=n_channels,
                n_samples=n_samples,
                n_classes=n_classes
            )

            physics_model, physics_hist = train_model(
                physics_model, X_train, y_train, X_test, y_test,
                n_epochs=n_epochs, device=device
            )

            physics_train_accs.append(physics_hist['train_acc'][-1])
            physics_test_accs.append(physics_hist['test_acc'][-1])

        results['baseline']['train_acc'].append(baseline_train_accs)
        results['baseline']['test_acc'].append(baseline_test_accs)
        results['physics']['train_acc'].append(physics_train_accs)
        results['physics']['test_acc'].append(physics_test_accs)

        # Print progress
        print(f"\nTrain size: {train_size}")
        print(f"  Baseline: {np.mean(baseline_test_accs):.3f} ± {np.std(baseline_test_accs):.3f}")
        print(f"  Physics:  {np.mean(physics_test_accs):.3f} ± {np.std(physics_test_accs):.3f}")

    # Save results
    results_file = results_dir / 'exp1_sample_complexity.json'
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\nResults saved to {results_file}")
    return results


if __name__ == '__main__':
    results = run_sample_complexity_experiment(
        train_sizes=[10, 25, 50, 100, 250, 500],
        n_folds=5,
        snr_db=5.0,
        n_epochs=100
    )
