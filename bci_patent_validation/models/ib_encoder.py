"""
Information Bottleneck encoder for BCI.
Implements Variational Information Bottleneck (VIB) loss.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Optional


class VariationalEncoder(nn.Module):
    """
    Variational encoder that outputs mean and log-variance.
    Used for Information Bottleneck objective.
    """

    def __init__(
        self,
        n_channels: int,
        n_samples: int,
        latent_dim: int = 64,
        F1: int = 8,
        D: int = 2
    ):
        super().__init__()

        self.latent_dim = latent_dim
        F2 = F1 * D

        # EEGNet-style feature extraction
        self.conv1 = nn.Conv2d(1, F1, (1, 64), padding=(0, 32), bias=False)
        self.bn1 = nn.BatchNorm2d(F1)
        self.conv2 = nn.Conv2d(F1, F1 * D, (n_channels, 1), groups=F1, bias=False)
        self.bn2 = nn.BatchNorm2d(F1 * D)
        self.pool1 = nn.AvgPool2d((1, 4))

        self.conv3 = nn.Conv2d(F1 * D, F2, (1, 16), padding=(0, 8), groups=F1 * D, bias=False)
        self.conv4 = nn.Conv2d(F2, F2, (1, 1), bias=False)
        self.bn3 = nn.BatchNorm2d(F2)
        self.pool2 = nn.AvgPool2d((1, 8))

        # Compute feature size
        self.feature_size = F2 * (n_samples // 32)

        # Variational layers (mean and log-variance)
        self.fc_mu = nn.Linear(self.feature_size, latent_dim)
        self.fc_logvar = nn.Linear(self.feature_size, latent_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Encode input to latent distribution.

        Args:
            x: Input tensor (batch, channels, samples)

        Returns:
            z: Sampled latent (batch, latent_dim)
            mu: Mean of latent distribution (batch, latent_dim)
            logvar: Log-variance of latent distribution (batch, latent_dim)
        """
        if x.dim() == 3:
            x = x.unsqueeze(1)

        # Feature extraction
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = F.elu(x)
        x = self.pool1(x)

        x = self.conv3(x)
        x = self.conv4(x)
        x = self.bn3(x)
        x = F.elu(x)
        x = self.pool2(x)

        x = x.flatten(1)

        # Variational parameters
        mu = self.fc_mu(x)
        logvar = self.fc_logvar(x)

        # Reparameterization trick
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mu + eps * std

        return z, mu, logvar


class IBClassifier(nn.Module):
    """
    Information Bottleneck classifier.

    Combines variational encoder with classifier head.
    Implements VIB loss: minimize I(X;Z) - β * I(Z;Y)
    """

    def __init__(
        self,
        n_channels: int,
        n_samples: int,
        n_classes: int,
        latent_dim: int = 64,
        beta: float = 1e-3
    ):
        super().__init__()

        self.beta = beta
        self.latent_dim = latent_dim
        self.n_classes = n_classes

        self.encoder = VariationalEncoder(
            n_channels=n_channels,
            n_samples=n_samples,
            latent_dim=latent_dim
        )

        self.classifier = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(latent_dim, n_classes)
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass returning logits and variational parameters.

        Returns:
            logits: Class logits (batch, n_classes)
            mu: Latent mean (batch, latent_dim)
            logvar: Latent log-variance (batch, latent_dim)
        """
        z, mu, logvar = self.encoder(x)
        logits = self.classifier(z)
        return logits, mu, logvar

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Get class predictions (uses mean, no sampling)."""
        _, mu, _ = self.encoder(x)
        return self.classifier(mu)

    def get_latent(self, x: torch.Tensor) -> torch.Tensor:
        """Get deterministic latent representation (mean)."""
        _, mu, _ = self.encoder(x)
        return mu


def kl_divergence_standard_normal(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """
    KL divergence between q(z|x) = N(mu, sigma^2) and p(z) = N(0, I).

    KL(q||p) = -0.5 * sum(1 + log(sigma^2) - mu^2 - sigma^2)
    """
    return -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1)


def ib_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    beta: float = 1e-3
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Information Bottleneck loss.

    L = CE(y, y_hat) + β * KL(q(z|x) || p(z))

    The KL term upper bounds I(X;Z), so minimizing it compresses the representation.
    The CE term lower bounds I(Z;Y), so minimizing it preserves task-relevant information.

    Args:
        logits: Predicted class logits (batch, n_classes)
        targets: True class labels (batch,)
        mu: Latent mean (batch, latent_dim)
        logvar: Latent log-variance (batch, latent_dim)
        beta: Trade-off parameter

    Returns:
        total_loss: Combined IB loss
        ce_loss: Cross-entropy component
        kl_loss: KL divergence component (mean over batch)
    """
    ce_loss = F.cross_entropy(logits, targets)
    kl_loss = kl_divergence_standard_normal(mu, logvar).mean()
    total_loss = ce_loss + beta * kl_loss

    return total_loss, ce_loss, kl_loss


class MINEEstimator(nn.Module):
    """
    Mutual Information Neural Estimation (MINE).
    Used to estimate I(X;Z) and I(Z;Y) for information plane analysis.
    """

    def __init__(self, x_dim: int, z_dim: int, hidden_dim: int = 128):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(x_dim + z_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        """Compute T(x, z) for MINE bound."""
        xz = torch.cat([x, z], dim=1)
        return self.net(xz)

    def estimate_mi(
        self,
        x: torch.Tensor,
        z: torch.Tensor,
        z_marginal: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        Estimate mutual information using MINE bound.

        I(X;Z) >= E[T(x,z)] - log(E[exp(T(x,z'))])

        where z' is drawn from marginal p(z).
        """
        if z_marginal is None:
            # Shuffle z to get marginal samples
            z_marginal = z[torch.randperm(z.shape[0])]

        # Joint term: E[T(x,z)]
        t_joint = self.forward(x, z).mean()

        # Marginal term: log(E[exp(T(x,z'))])
        t_marginal = self.forward(x, z_marginal)
        t_marginal = torch.logsumexp(t_marginal, dim=0) - np.log(t_marginal.shape[0])

        return t_joint - t_marginal


class PhysicsInformedIBClassifier(nn.Module):
    """
    Physics-Informed Information Bottleneck classifier.

    Combines:
    1. Physics projection (sensor -> source space via pseudo-inverse)
    2. Variational Information Bottleneck (compression + task relevance)

    This is the key innovation: physics constraints + IB = better generalization.
    """

    def __init__(
        self,
        leadfield: np.ndarray,
        n_sources: int,
        n_channels: int,
        n_samples: int,
        n_classes: int,
        latent_dim: int = 64,
        beta: float = 0.1,
        lambda_reg: float = 1e-4
    ):
        super().__init__()

        self.beta = beta
        self.n_sources = n_sources
        self.latent_dim = latent_dim

        # Physics projection layer (frozen - not learned)
        G = torch.tensor(leadfield, dtype=torch.float32)  # (n_sources, n_channels)
        GtG = G @ G.T
        GtG_reg = GtG + lambda_reg * torch.eye(n_sources)
        pseudo_inv = torch.linalg.solve(GtG_reg, G)  # (n_sources, n_channels)
        self.register_buffer('physics_proj', pseudo_inv)

        # Source-space variational encoder
        F1, D = 8, 2
        F2 = F1 * D

        self.conv1 = nn.Conv2d(1, F1, (1, 64), padding=(0, 32), bias=False)
        self.bn1 = nn.BatchNorm2d(F1)
        self.conv2 = nn.Conv2d(F1, F1 * D, (n_sources, 1), groups=F1, bias=False)
        self.bn2 = nn.BatchNorm2d(F1 * D)
        self.pool1 = nn.AvgPool2d((1, 4))

        self.conv3 = nn.Conv2d(F1 * D, F2, (1, 16), padding=(0, 8), groups=F1 * D, bias=False)
        self.conv4 = nn.Conv2d(F2, F2, (1, 1), bias=False)
        self.bn3 = nn.BatchNorm2d(F2)
        self.pool2 = nn.AvgPool2d((1, 8))

        self.feature_size = F2 * (n_samples // 32)

        # Variational bottleneck
        self.fc_mu = nn.Linear(self.feature_size, latent_dim)
        self.fc_logvar = nn.Linear(self.feature_size, latent_dim)

        # Classifier
        self.classifier = nn.Sequential(
            nn.Linear(latent_dim, latent_dim),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(latent_dim, n_classes)
        )

    def physics_project(self, x: torch.Tensor) -> torch.Tensor:
        """Project from sensor space to source space."""
        # x: (batch, channels, samples)
        # physics_proj: (n_sources, n_channels)
        # output: (batch, n_sources, samples)
        return torch.einsum('sc,bct->bst', self.physics_proj, x)

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode to variational latent space."""
        # Project to source space first
        x = self.physics_project(x)  # (batch, n_sources, samples)
        x = x.unsqueeze(1)  # (batch, 1, n_sources, samples)

        # Feature extraction in source space
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = F.elu(x)
        x = self.pool1(x)

        x = self.conv3(x)
        x = self.conv4(x)
        x = self.bn3(x)
        x = F.elu(x)
        x = self.pool2(x)

        x = x.flatten(1)

        # Variational parameters
        mu = self.fc_mu(x)
        logvar = self.fc_logvar(x)

        # Reparameterization
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mu + eps * std

        return z, mu, logvar

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z, mu, logvar = self.encode(x)
        logits = self.classifier(z)
        return logits, mu, logvar

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Deterministic prediction using mean."""
        _, mu, _ = self.encode(x)
        return self.classifier(mu)


def estimate_mi_binning(z: torch.Tensor, y: torch.Tensor, n_bins: int = 30) -> float:
    """
    Estimate I(Z;Y) using binning.
    Simple but biased estimator, useful for visualization.

    Args:
        z: Latent representations (batch, latent_dim)
        y: Class labels (batch,)
        n_bins: Number of bins per dimension

    Returns:
        Estimated mutual information in nats
    """
    z = z.detach().cpu().numpy()
    y = y.detach().cpu().numpy()

    # Use first 2 dimensions of z for tractability
    z = z[:, :2] if z.shape[1] > 2 else z

    # Bin the z values
    z_binned = np.zeros(z.shape[0], dtype=int)
    for i in range(z.shape[1]):
        bins = np.linspace(z[:, i].min() - 1e-6, z[:, i].max() + 1e-6, n_bins + 1)
        z_binned = z_binned * n_bins + np.digitize(z[:, i], bins) - 1

    # Compute joint and marginal probabilities
    n_samples = len(y)
    n_classes = int(y.max()) + 1
    n_z_bins = n_bins ** z.shape[1]

    p_zy = np.zeros((n_z_bins, n_classes))
    for zi, yi in zip(z_binned, y):
        p_zy[zi, int(yi)] += 1
    p_zy = p_zy / n_samples

    p_z = p_zy.sum(axis=1)
    p_y = p_zy.sum(axis=0)

    # Compute MI: sum p(z,y) log(p(z,y) / (p(z)p(y)))
    mi = 0.0
    for zi in range(n_z_bins):
        for yi in range(n_classes):
            if p_zy[zi, yi] > 0 and p_z[zi] > 0 and p_y[yi] > 0:
                mi += p_zy[zi, yi] * np.log(p_zy[zi, yi] / (p_z[zi] * p_y[yi]))

    return mi
