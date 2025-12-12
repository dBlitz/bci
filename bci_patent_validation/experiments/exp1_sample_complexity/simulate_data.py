"""
Experiment 1: Simulate motor imagery data using forward model.

This generates synthetic MEG/EEG data by:
1. Defining dipole sources in motor cortex regions
2. Creating 4-class activation patterns
3. Projecting through forward model to get sensor data
4. Adding realistic noise
"""
import numpy as np
import torch
from typing import Tuple, Dict, Optional
from pathlib import Path


def create_motor_cortex_sources(n_sources: int = 100, seed: int = 42) -> np.ndarray:
    """
    Create source positions in left/right motor cortex.

    Returns:
        source_positions: (n_sources, 3) array of xyz positions
    """
    np.random.seed(seed)

    n_per_hemisphere = n_sources // 2

    # Left motor cortex (roughly x < 0)
    left_sources = np.random.randn(n_per_hemisphere, 3) * 10
    left_sources[:, 0] -= 30  # Shift left
    left_sources[:, 2] += 50  # Shift up (dorsal)

    # Right motor cortex
    right_sources = np.random.randn(n_per_hemisphere, 3) * 10
    right_sources[:, 0] += 30  # Shift right
    right_sources[:, 2] += 50

    return np.vstack([left_sources, right_sources])


def create_leadfield_matrix(
    source_positions: np.ndarray,
    n_channels: int = 64,
    seed: int = 42
) -> np.ndarray:
    """
    Create a simplified leadfield matrix based on distance.

    In practice, this would come from MNE's forward model computation.

    Args:
        source_positions: (n_sources, 3) source positions
        n_channels: Number of sensor channels

    Returns:
        leadfield: (n_sources, n_channels) forward model
    """
    np.random.seed(seed)

    n_sources = source_positions.shape[0]

    # Create sensor positions on a hemisphere
    theta = np.linspace(0, 2 * np.pi, n_channels, endpoint=False)
    phi = np.linspace(0.1, np.pi / 2, n_channels // 4 + 1)[:-1]
    phi = np.tile(phi, 4)[:n_channels]

    sensor_positions = np.stack([
        80 * np.sin(phi) * np.cos(theta),
        80 * np.sin(phi) * np.sin(theta),
        80 * np.cos(phi)
    ], axis=-1)

    # Compute leadfield based on distance (simplified dipole model)
    leadfield = np.zeros((n_sources, n_channels))
    for i, sp in enumerate(source_positions):
        for j, cp in enumerate(sensor_positions):
            dist = np.linalg.norm(sp - cp) + 10  # Add offset
            # Include orientation effect (simplified)
            orientation = (cp - sp) / np.linalg.norm(cp - sp)
            leadfield[i, j] = orientation[2] / (dist ** 2)

    # Normalize
    leadfield = leadfield / (np.abs(leadfield).max() + 1e-10)

    return leadfield.astype(np.float32)


def generate_source_activations(
    n_sources: int,
    n_samples: int,
    n_trials: int,
    class_label: int,
    fs: float = 250.0,
    seed: Optional[int] = None
) -> np.ndarray:
    """
    Generate source activations for a given class.

    Classes:
        0: Left hand MI - activates right motor cortex (sources n_sources//2:)
        1: Right hand MI - activates left motor cortex (sources :n_sources//2)
        2: Feet MI - activates medial sources (central sources)
        3: Tongue MI - activates lateral sources

    Args:
        n_sources: Number of sources
        n_samples: Number of time samples
        n_trials: Number of trials
        class_label: Class index (0-3)
        fs: Sampling frequency
        seed: Random seed

    Returns:
        source_data: (n_trials, n_sources, n_samples)
    """
    if seed is not None:
        np.random.seed(seed)

    n_half = n_sources // 2
    t = np.arange(n_samples) / fs

    # Base oscillation in mu (10 Hz) and beta (20 Hz) bands
    mu_freq = 10 + np.random.randn() * 0.5
    beta_freq = 20 + np.random.randn() * 1

    source_data = np.zeros((n_trials, n_sources, n_samples))

    for trial in range(n_trials):
        # Background activity (low amplitude)
        background = 0.1 * np.random.randn(n_sources, n_samples)

        # Class-specific activation pattern
        if class_label == 0:  # Left hand - right hemisphere ERD
            active_sources = np.arange(n_half, n_sources)
            # Event-related desynchronization (power decrease)
            erd = -0.5 * np.sin(2 * np.pi * mu_freq * t)
        elif class_label == 1:  # Right hand - left hemisphere ERD
            active_sources = np.arange(0, n_half)
            erd = -0.5 * np.sin(2 * np.pi * mu_freq * t)
        elif class_label == 2:  # Feet - medial (central sources)
            active_sources = np.arange(n_half // 2, n_half + n_half // 2)
            erd = -0.4 * np.sin(2 * np.pi * beta_freq * t)
        else:  # Tongue - lateral sources
            active_sources = np.concatenate([
                np.arange(0, n_half // 4),
                np.arange(n_sources - n_half // 4, n_sources)
            ])
            erd = -0.3 * np.sin(2 * np.pi * mu_freq * t)

        # Apply activation with some spatial spread
        activation = np.zeros((n_sources, n_samples))
        for src in active_sources:
            # Add some variability
            phase = np.random.rand() * 2 * np.pi
            amplitude = 0.5 + 0.3 * np.random.rand()
            activation[src] = amplitude * np.sin(2 * np.pi * mu_freq * t + phase)
            activation[src] *= np.exp(-((t - 0.5) ** 2) / 0.1)  # Envelope

        source_data[trial] = background + activation

    return source_data.astype(np.float32)


def project_to_sensors(
    source_data: np.ndarray,
    leadfield: np.ndarray,
    snr_db: float = 10.0,
    seed: Optional[int] = None
) -> np.ndarray:
    """
    Project source data to sensor space and add noise.

    Args:
        source_data: (n_trials, n_sources, n_samples)
        leadfield: (n_sources, n_channels)
        snr_db: Signal-to-noise ratio in dB
        seed: Random seed

    Returns:
        sensor_data: (n_trials, n_channels, n_samples)
    """
    if seed is not None:
        np.random.seed(seed)

    n_trials, n_sources, n_samples = source_data.shape
    n_channels = leadfield.shape[1]

    # Forward projection: y = G @ x
    # leadfield: (n_sources, n_channels), source_data: (n_trials, n_sources, n_samples)
    # output: (n_trials, n_channels, n_samples)
    sensor_data = np.einsum('sc,bst->bct', leadfield, source_data)

    # Add noise
    signal_power = np.mean(sensor_data ** 2)
    snr_linear = 10 ** (snr_db / 10)
    noise_power = signal_power / snr_linear
    noise = np.sqrt(noise_power) * np.random.randn(n_trials, n_channels, n_samples)

    sensor_data = sensor_data + noise

    return sensor_data.astype(np.float32)


def generate_dataset(
    n_trials_per_class: int = 100,
    n_channels: int = 64,
    n_sources: int = 100,
    n_samples: int = 256,
    fs: float = 250.0,
    snr_db: float = 5.0,
    seed: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate complete synthetic BCI dataset.

    Args:
        n_trials_per_class: Number of trials per class
        n_channels: Number of sensor channels
        n_sources: Number of sources
        n_samples: Number of time samples
        fs: Sampling frequency
        snr_db: Signal-to-noise ratio
        seed: Random seed

    Returns:
        X: Sensor data (n_trials, n_channels, n_samples)
        y: Labels (n_trials,)
        leadfield: Forward model (n_sources, n_channels)
    """
    np.random.seed(seed)

    # Create forward model
    source_positions = create_motor_cortex_sources(n_sources, seed)
    leadfield = create_leadfield_matrix(source_positions, n_channels, seed)

    X_list = []
    y_list = []

    for class_label in range(4):
        # Generate source activations
        source_data = generate_source_activations(
            n_sources=n_sources,
            n_samples=n_samples,
            n_trials=n_trials_per_class,
            class_label=class_label,
            fs=fs,
            seed=seed + class_label
        )

        # Project to sensors
        sensor_data = project_to_sensors(
            source_data=source_data,
            leadfield=leadfield,
            snr_db=snr_db,
            seed=seed + class_label + 100
        )

        X_list.append(sensor_data)
        y_list.append(np.full(n_trials_per_class, class_label))

    X = np.concatenate(X_list, axis=0)
    y = np.concatenate(y_list, axis=0)

    # Shuffle
    perm = np.random.permutation(len(y))
    X = X[perm]
    y = y[perm]

    return X, y, leadfield


def split_dataset(
    X: np.ndarray,
    y: np.ndarray,
    train_size: int,
    seed: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Split dataset into train and test sets.

    Args:
        X: Data (n_trials, n_channels, n_samples)
        y: Labels (n_trials,)
        train_size: Number of training samples
        seed: Random seed

    Returns:
        X_train, y_train, X_test, y_test
    """
    np.random.seed(seed)

    n_classes = len(np.unique(y))
    train_per_class = train_size // n_classes

    train_idx = []
    test_idx = []

    for c in range(n_classes):
        class_idx = np.where(y == c)[0]
        np.random.shuffle(class_idx)

        train_idx.extend(class_idx[:train_per_class])
        test_idx.extend(class_idx[train_per_class:])

    train_idx = np.array(train_idx)
    test_idx = np.array(test_idx)
    np.random.shuffle(train_idx)
    np.random.shuffle(test_idx)

    return X[train_idx], y[train_idx], X[test_idx], y[test_idx]


if __name__ == '__main__':
    # Test data generation
    X, y, leadfield = generate_dataset(
        n_trials_per_class=50,
        n_channels=64,
        n_sources=100,
        n_samples=256,
        snr_db=5.0
    )

    print(f"Data shape: {X.shape}")
    print(f"Labels shape: {y.shape}")
    print(f"Leadfield shape: {leadfield.shape}")
    print(f"Class distribution: {np.bincount(y)}")
