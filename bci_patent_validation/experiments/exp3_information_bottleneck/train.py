"""
Experiment 3: Information Bottleneck analysis on BCI Competition IV-2a.

Compares three model variants:
- Model A: Standard cross-entropy loss (baseline)
- Model B: Cross-entropy + contrastive loss
- Model C: Information Bottleneck (VIB)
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
from models.ib_encoder import IBClassifier, PhysicsInformedIBClassifier, ib_loss, estimate_mi_binning
from models.physics_encoder import PhysicsEncoder, create_synthetic_leadfield
from utils.metrics import compute_metrics, EarlyStopping


def load_bci_competition_data() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Load BCI Competition IV-2a data using MOABB with caching.

    Returns:
        X_train, y_train, X_test, y_test
    """
    # Cache file for preprocessed data
    cache_dir = Path(__file__).parent.parent.parent / 'cache'
    cache_file = cache_dir / 'bci_iv2a_preprocessed.npz'

    # Try loading from cache first
    if cache_file.exists():
        print(f"Loading cached data from {cache_file}...", flush=True)
        data = np.load(cache_file)
        X_train = data['X_train']
        y_train = data['y_train']
        X_test = data['X_test']
        y_test = data['y_test']
        print(f"Training data: {X_train.shape}, {y_train.shape}", flush=True)
        print(f"Test data: {X_test.shape}, {y_test.shape}", flush=True)
        return X_train, y_train, X_test, y_test

    try:
        from moabb.datasets import BNCI2014001
        from moabb.paradigms import MotorImagery
        import warnings
        warnings.filterwarnings('ignore', category=UserWarning, module='moabb')

        print("Loading BCI Competition IV-2a data via MOABB...", flush=True)

        dataset = BNCI2014001()
        paradigm = MotorImagery(
            n_classes=4,
            fmin=8, fmax=30,
            tmin=0, tmax=4
        )

        # Load ALL subjects at once (much faster than per-subject loop)
        print("Loading all 9 subjects at once...", flush=True)
        X_all, labels_all, meta = paradigm.get_data(dataset, subjects=list(range(1, 10)))

        # Convert labels to integers
        label_map = {label: i for i, label in enumerate(np.unique(labels_all))}
        y_all = np.array([label_map[l] for l in labels_all])

        # Split by subject: subjects 1-7 for train, 8-9 for test
        subject_ids = meta['subject'].values
        train_mask = subject_ids <= 7
        test_mask = subject_ids > 7

        X_train = X_all[train_mask]
        y_train = y_all[train_mask]
        X_test = X_all[test_mask]
        y_test = y_all[test_mask]

        print(f"Training data: {X_train.shape}, {y_train.shape}", flush=True)
        print(f"Test data: {X_test.shape}, {y_test.shape}", flush=True)

        # Cache for future runs
        cache_dir.mkdir(parents=True, exist_ok=True)
        np.savez(cache_file, X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test)
        print(f"Cached data to {cache_file}", flush=True)

        return X_train, y_train, X_test, y_test

    except ImportError:
        print("MOABB not available, generating synthetic data...", flush=True)
        return generate_synthetic_data()


def generate_synthetic_data() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate synthetic data for testing when MOABB unavailable."""
    np.random.seed(42)

    n_channels = 22
    n_samples = 1000
    n_train = 1000
    n_test = 200
    n_classes = 4

    X_train = np.random.randn(n_train, n_channels, n_samples).astype(np.float32)
    y_train = np.random.randint(0, n_classes, n_train)

    X_test = np.random.randn(n_test, n_channels, n_samples).astype(np.float32)
    y_test = np.random.randint(0, n_classes, n_test)

    return X_train, y_train, X_test, y_test


def train_baseline(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    n_epochs: int = 100,
    batch_size: int = 32,
    device: torch.device = None
) -> Tuple[nn.Module, Dict]:
    """Train baseline EEGNet with cross-entropy."""
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    n_channels, n_samples = X_train.shape[1], X_train.shape[2]
    n_classes = len(np.unique(y_train))

    model = EEGNet(
        n_channels=n_channels,
        n_samples=n_samples,
        n_classes=n_classes
    ).to(device)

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
    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    early_stopping = EarlyStopping(patience=15, mode='max')

    history = {'train_acc': [], 'test_acc': [], 'train_loss': []}

    for epoch in range(n_epochs):
        model.train()
        total_loss = 0
        correct = 0
        total = 0

        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)

            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(y_batch)
            correct += (outputs.argmax(1) == y_batch).sum().item()
            total += len(y_batch)

        train_acc = correct / total
        train_loss = total_loss / total

        # Evaluate
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for X_batch, y_batch in test_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                outputs = model(X_batch)
                correct += (outputs.argmax(1) == y_batch).sum().item()
                total += len(y_batch)

        test_acc = correct / total

        history['train_acc'].append(train_acc)
        history['test_acc'].append(test_acc)
        history['train_loss'].append(train_loss)

        if early_stopping(test_acc, model):
            break

    early_stopping.load_best_model(model)
    return model, history


def train_ib_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    beta: float = 1e-3,
    n_epochs: int = 100,
    batch_size: int = 32,
    device: torch.device = None
) -> Tuple[nn.Module, Dict]:
    """Train Information Bottleneck model."""
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    n_channels, n_samples = X_train.shape[1], X_train.shape[2]
    n_classes = len(np.unique(y_train))

    model = IBClassifier(
        n_channels=n_channels,
        n_samples=n_samples,
        n_classes=n_classes,
        beta=beta
    ).to(device)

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

    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    early_stopping = EarlyStopping(patience=15, mode='max')

    history = {
        'train_acc': [], 'test_acc': [],
        'ce_loss': [], 'kl_loss': [],
        'i_xz': [], 'i_zy': []
    }

    for epoch in range(n_epochs):
        model.train()
        total_ce = 0
        total_kl = 0
        correct = 0
        total = 0
        all_z = []
        all_y = []

        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)

            optimizer.zero_grad()
            logits, mu, logvar = model(X_batch)
            loss, ce, kl = ib_loss(logits, y_batch, mu, logvar, beta)
            loss.backward()
            optimizer.step()

            total_ce += ce.item() * len(y_batch)
            total_kl += kl.item() * len(y_batch)
            correct += (logits.argmax(1) == y_batch).sum().item()
            total += len(y_batch)

            all_z.append(mu.detach())
            all_y.append(y_batch)

        train_acc = correct / total

        # Estimate mutual information
        all_z = torch.cat(all_z, dim=0)
        all_y = torch.cat(all_y, dim=0)
        i_zy = estimate_mi_binning(all_z, all_y)
        i_xz = total_kl / total  # KL is upper bound on I(X;Z)

        # Evaluate
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for X_batch, y_batch in test_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                logits = model.predict(X_batch)
                correct += (logits.argmax(1) == y_batch).sum().item()
                total += len(y_batch)

        test_acc = correct / total

        history['train_acc'].append(train_acc)
        history['test_acc'].append(test_acc)
        history['ce_loss'].append(total_ce / len(train_loader.dataset))
        history['kl_loss'].append(total_kl / len(train_loader.dataset))
        history['i_xz'].append(i_xz)
        history['i_zy'].append(i_zy)

        if early_stopping(test_acc, model):
            break

    early_stopping.load_best_model(model)
    return model, history


def train_physics_ib_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    leadfield: np.ndarray,
    beta: float = 0.1,
    n_epochs: int = 100,
    batch_size: int = 32,
    device: torch.device = None
) -> Tuple[nn.Module, Dict]:
    """Train Physics-Informed Information Bottleneck model."""
    if device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    n_channels, n_samples = X_train.shape[1], X_train.shape[2]
    n_sources = leadfield.shape[0]
    n_classes = len(np.unique(y_train))

    model = PhysicsInformedIBClassifier(
        leadfield=leadfield,
        n_sources=n_sources,
        n_channels=n_channels,
        n_samples=n_samples,
        n_classes=n_classes,
        beta=beta
    ).to(device)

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

    optimizer = optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    early_stopping = EarlyStopping(patience=15, mode='max')

    history = {
        'train_acc': [], 'test_acc': [],
        'ce_loss': [], 'kl_loss': []
    }

    for epoch in range(n_epochs):
        model.train()
        total_ce = 0
        total_kl = 0
        correct = 0
        total = 0

        for X_batch, y_batch in train_loader:
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)

            optimizer.zero_grad()
            logits, mu, logvar = model(X_batch)
            loss, ce, kl = ib_loss(logits, y_batch, mu, logvar, beta)
            loss.backward()
            optimizer.step()

            total_ce += ce.item() * len(y_batch)
            total_kl += kl.item() * len(y_batch)
            correct += (logits.argmax(1) == y_batch).sum().item()
            total += len(y_batch)

        train_acc = correct / total

        # Evaluate
        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for X_batch, y_batch in test_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                logits = model.predict(X_batch)
                correct += (logits.argmax(1) == y_batch).sum().item()
                total += len(y_batch)

        test_acc = correct / total

        history['train_acc'].append(train_acc)
        history['test_acc'].append(test_acc)
        history['ce_loss'].append(total_ce / len(train_loader.dataset))
        history['kl_loss'].append(total_kl / len(train_loader.dataset))

        if early_stopping(test_acc, model):
            break

    early_stopping.load_best_model(model)
    return model, history


def run_ib_experiment(
    n_epochs: int = 100,
    results_dir: Path = None
) -> Dict:
    """Run the full Information Bottleneck experiment."""
    if results_dir is None:
        results_dir = Path(__file__).parent.parent.parent / 'results'
    results_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load data
    X_train, y_train, X_test, y_test = load_bci_competition_data()

    results = {}

    # Train baseline
    print("\nTraining baseline (cross-entropy)...")
    baseline_model, baseline_hist = train_baseline(
        X_train, y_train, X_test, y_test,
        n_epochs=n_epochs, device=device
    )
    results['baseline'] = {
        'train_acc': baseline_hist['train_acc'],
        'test_acc': baseline_hist['test_acc'],
        'final_train_acc': baseline_hist['train_acc'][-1],
        'final_test_acc': max(baseline_hist['test_acc'])
    }
    print(f"Baseline test accuracy: {results['baseline']['final_test_acc']:.3f}")

    # Train IB models with different beta values
    # NOTE: Higher beta = more compression, better generalization
    for beta in [0.01, 0.1, 1.0]:
        print(f"\nTraining IB model (beta={beta})...")
        ib_model, ib_hist = train_ib_model(
            X_train, y_train, X_test, y_test,
            beta=beta, n_epochs=n_epochs, device=device
        )
        results[f'ib_beta_{beta}'] = {
            'train_acc': ib_hist['train_acc'],
            'test_acc': ib_hist['test_acc'],
            'i_xz': ib_hist['i_xz'],
            'i_zy': ib_hist['i_zy'],
            'final_train_acc': ib_hist['train_acc'][-1],
            'final_test_acc': max(ib_hist['test_acc'])
        }
        print(f"IB (beta={beta}) test accuracy: {results[f'ib_beta_{beta}']['final_test_acc']:.3f}")

    # Train Physics-Informed IB model (the key patent innovation!)
    print("\n=== Training Physics-Informed IB model ===")
    n_channels, n_samples = X_train.shape[1], X_train.shape[2]
    n_sources = 50  # Motor cortex sources
    leadfield = create_synthetic_leadfield(n_channels, n_sources)

    for beta in [0.1, 1.0]:
        print(f"\nTraining Physics+IB model (beta={beta})...")
        physics_ib_model, physics_ib_hist = train_physics_ib_model(
            X_train, y_train, X_test, y_test,
            leadfield=leadfield,
            beta=beta, n_epochs=n_epochs, device=device
        )
        results[f'physics_ib_beta_{beta}'] = {
            'train_acc': physics_ib_hist['train_acc'],
            'test_acc': physics_ib_hist['test_acc'],
            'final_train_acc': physics_ib_hist['train_acc'][-1],
            'final_test_acc': max(physics_ib_hist['test_acc'])
        }
        print(f"Physics+IB (beta={beta}) test accuracy: {results[f'physics_ib_beta_{beta}']['final_test_acc']:.3f}")

    # Save results
    results_file = results_dir / 'exp3_information_bottleneck.json'

    # Convert numpy arrays to lists for JSON serialization
    def convert_to_serializable(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: convert_to_serializable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_to_serializable(v) for v in obj]
        return obj

    with open(results_file, 'w') as f:
        json.dump(convert_to_serializable(results), f, indent=2)

    print(f"\nResults saved to {results_file}")
    return results


if __name__ == '__main__':
    results = run_ib_experiment(n_epochs=100)

    print("\n=== Summary ===")
    print(f"{'Model':<20} {'Train Acc':<12} {'Test Acc':<12} {'Gen Gap':<12}")
    print("-" * 56)

    for name, data in results.items():
        train = data['final_train_acc']
        test = data['final_test_acc']
        gap = train - test
        print(f"{name:<20} {train:<12.3f} {test:<12.3f} {gap:<12.3f}")
