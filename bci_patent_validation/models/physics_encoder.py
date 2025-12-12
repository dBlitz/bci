"""
Physics-informed encoder that uses forward model constraints.
Projects sensor data to source space using minimum-norm estimates.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional, Tuple


class PhysicsEncoder(nn.Module):
    """
    Physics-informed encoder that projects sensor data to source space.

    Uses the forward model (leadfield matrix) to constrain the representation
    to be consistent with known biophysics of neural signal propagation.

    Args:
        leadfield: Forward model matrix (n_sources, n_channels)
        n_sources: Number of source locations
        n_channels: Number of sensor channels
        n_samples: Number of time samples
        regularization: Regularization parameter for pseudo-inverse
    """

    def __init__(
        self,
        leadfield: np.ndarray,
        n_sources: int,
        n_channels: int,
        n_samples: int,
        regularization: float = 0.1
    ):
        super().__init__()

        self.n_sources = n_sources
        self.n_channels = n_channels
        self.n_samples = n_samples

        # Compute pseudo-inverse of leadfield (inverse operator)
        # G: (n_sources, n_channels) - forward model
        # G^+: (n_channels, n_sources) - inverse operator
        G = torch.tensor(leadfield, dtype=torch.float32)

        # Tikhonov regularized pseudo-inverse: (G^T G + λI)^(-1) G^T
        GtG = G.T @ G
        reg_term = regularization * torch.eye(GtG.shape[0])
        inverse_op = torch.linalg.solve(GtG + reg_term, G.T)

        self.register_buffer('inverse_operator', inverse_op)
        self.register_buffer('forward_model', G)

        # Learnable source-space processing
        self.source_conv = nn.Conv1d(n_sources, n_sources, kernel_size=5, padding=2, groups=1)
        self.source_bn = nn.BatchNorm1d(n_sources)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Project sensor data to source space.

        Args:
            x: Sensor data (batch, n_channels, n_samples)

        Returns:
            Source estimates (batch, n_sources, n_samples)
        """
        batch_size = x.shape[0]

        # Apply inverse operator: (batch, n_channels, n_samples) -> (batch, n_sources, n_samples)
        # For each time point: s = G^+ @ m
        x = torch.einsum('cs,bct->bst', self.inverse_operator, x)

        # Apply learned source-space processing
        x = self.source_conv(x)
        x = self.source_bn(x)
        x = F.elu(x)

        return x

    def reconstruct(self, sources: torch.Tensor) -> torch.Tensor:
        """
        Reconstruct sensor data from source estimates.

        Args:
            sources: Source estimates (batch, n_sources, n_samples)

        Returns:
            Reconstructed sensor data (batch, n_channels, n_samples)
        """
        # Apply forward model: m = G @ s
        return torch.einsum('sc,bst->bct', self.forward_model, sources)


class PhysicsInformedEEGNet(nn.Module):
    """
    EEGNet with physics-informed source-space projection.

    First projects sensor data to source space using the forward model,
    then applies standard CNN classification.
    """

    def __init__(
        self,
        leadfield: np.ndarray,
        n_sources: int,
        n_channels: int,
        n_samples: int,
        n_classes: int,
        regularization: float = 0.1,
        F1: int = 8,
        D: int = 2,
        dropout_rate: float = 0.5
    ):
        super().__init__()

        self.physics_encoder = PhysicsEncoder(
            leadfield=leadfield,
            n_sources=n_sources,
            n_channels=n_channels,
            n_samples=n_samples,
            regularization=regularization
        )

        # Reduce source space dimensionally for practical CNN processing
        # Select ROI sources or use PCA
        self.source_reduction = nn.Conv1d(n_sources, n_channels, kernel_size=1)

        F2 = F1 * D

        # Temporal convolution (on reduced source representation)
        self.conv1 = nn.Conv2d(1, F1, (1, 64), padding=(0, 32), bias=False)
        self.bn1 = nn.BatchNorm2d(F1)

        # Spatial convolution
        self.conv2 = nn.Conv2d(F1, F1 * D, (n_channels, 1), groups=F1, bias=False)
        self.bn2 = nn.BatchNorm2d(F1 * D)
        self.pool1 = nn.AvgPool2d((1, 4))
        self.dropout1 = nn.Dropout(dropout_rate)

        # Separable convolution
        self.conv3 = nn.Conv2d(F1 * D, F2, (1, 16), padding=(0, 8), groups=F1 * D, bias=False)
        self.conv4 = nn.Conv2d(F2, F2, (1, 1), bias=False)
        self.bn3 = nn.BatchNorm2d(F2)
        self.pool2 = nn.AvgPool2d((1, 8))
        self.dropout2 = nn.Dropout(dropout_rate)

        # Classifier
        self.fc_input_size = F2 * (n_samples // 32)
        self.fc = nn.Linear(self.fc_input_size, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with physics-informed projection.

        Args:
            x: Sensor data (batch, n_channels, n_samples)

        Returns:
            Class logits (batch, n_classes)
        """
        # Project to source space
        x = self.physics_encoder(x)

        # Reduce dimensionality
        x = self.source_reduction(x)

        # Add channel dimension for Conv2d
        x = x.unsqueeze(1)

        # EEGNet-style processing
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = F.elu(x)
        x = self.pool1(x)
        x = self.dropout1(x)

        x = self.conv3(x)
        x = self.conv4(x)
        x = self.bn3(x)
        x = F.elu(x)
        x = self.pool2(x)
        x = self.dropout2(x)

        x = x.flatten(1)
        x = self.fc(x)

        return x


def create_synthetic_leadfield(n_channels: int, n_sources: int, seed: int = 42) -> np.ndarray:
    """
    Create a synthetic leadfield matrix for testing.

    In practice, this would come from MNE's forward model computation.
    This creates a plausible structure where nearby sources have similar patterns.
    """
    np.random.seed(seed)

    # Create source positions (on a grid for simplicity)
    n_side = int(np.ceil(np.sqrt(n_sources)))
    source_pos = np.stack(np.meshgrid(
        np.linspace(-1, 1, n_side),
        np.linspace(-1, 1, n_side)
    ), axis=-1).reshape(-1, 2)[:n_sources]

    # Create channel positions (on a hemisphere)
    theta = np.linspace(0, 2 * np.pi, n_channels, endpoint=False)
    channel_pos = np.stack([np.cos(theta), np.sin(theta)], axis=-1)

    # Leadfield based on distance (simplified dipole model)
    leadfield = np.zeros((n_sources, n_channels))
    for i, sp in enumerate(source_pos):
        for j, cp in enumerate(channel_pos):
            dist = np.linalg.norm(sp - cp) + 0.5  # Add offset to avoid singularity
            leadfield[i, j] = 1.0 / (dist ** 2)

    # Normalize
    leadfield = leadfield / np.linalg.norm(leadfield, axis=1, keepdims=True)

    return leadfield.astype(np.float32)
