"""
EEGNet implementation in PyTorch.
Based on Lawhern et al. 2018: EEGNet: A Compact Convolutional Neural Network for EEG-based BCIs
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class EEGNet(nn.Module):
    """
    EEGNet: Compact CNN for EEG-based BCIs.

    Args:
        n_channels: Number of EEG/MEG channels
        n_samples: Number of time samples per trial
        n_classes: Number of output classes
        F1: Number of temporal filters (default: 8)
        D: Depth multiplier for depthwise conv (default: 2)
        F2: Number of pointwise filters (default: F1 * D)
        kernel_length: Length of temporal kernel (default: 64)
        dropout_rate: Dropout probability (default: 0.5)
    """

    def __init__(
        self,
        n_channels: int,
        n_samples: int,
        n_classes: int,
        F1: int = 8,
        D: int = 2,
        F2: int = None,
        kernel_length: int = 64,
        dropout_rate: float = 0.5
    ):
        super().__init__()

        if F2 is None:
            F2 = F1 * D

        self.n_channels = n_channels
        self.n_samples = n_samples
        self.n_classes = n_classes

        # Block 1: Temporal convolution
        self.conv1 = nn.Conv2d(1, F1, (1, kernel_length), padding=(0, kernel_length // 2), bias=False)
        self.bn1 = nn.BatchNorm2d(F1)

        # Block 1: Depthwise spatial convolution
        self.conv2 = nn.Conv2d(F1, F1 * D, (n_channels, 1), groups=F1, bias=False)
        self.bn2 = nn.BatchNorm2d(F1 * D)
        self.pool1 = nn.AvgPool2d((1, 4))
        self.dropout1 = nn.Dropout(dropout_rate)

        # Block 2: Separable convolution
        self.conv3 = nn.Conv2d(F1 * D, F2, (1, 16), padding=(0, 8), groups=F1 * D, bias=False)
        self.conv4 = nn.Conv2d(F2, F2, (1, 1), bias=False)
        self.bn3 = nn.BatchNorm2d(F2)
        self.pool2 = nn.AvgPool2d((1, 8))
        self.dropout2 = nn.Dropout(dropout_rate)

        # Calculate flattened size
        self._calculate_fc_input_size(n_channels, n_samples, F1, D, F2, kernel_length)

        # Classifier
        self.fc = nn.Linear(self.fc_input_size, n_classes)

    def _calculate_fc_input_size(self, n_channels, n_samples, F1, D, F2, kernel_length):
        """Calculate the size of flattened features before FC layer."""
        # After conv1 + bn1: (F1, n_channels, n_samples)
        # After conv2 + bn2: (F1*D, 1, n_samples)
        # After pool1: (F1*D, 1, n_samples // 4)
        # After conv3 + conv4 + bn3: (F2, 1, n_samples // 4)
        # After pool2: (F2, 1, n_samples // 32)
        self.fc_input_size = F2 * (n_samples // 32)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor of shape (batch, channels, samples) or (batch, 1, channels, samples)

        Returns:
            Logits tensor of shape (batch, n_classes)
        """
        # Add channel dimension if needed
        if x.dim() == 3:
            x = x.unsqueeze(1)  # (batch, 1, channels, samples)

        # Block 1
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = F.elu(x)
        x = self.pool1(x)
        x = self.dropout1(x)

        # Block 2
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.bn3(x)
        x = F.elu(x)
        x = self.pool2(x)
        x = self.dropout2(x)

        # Classifier
        x = x.flatten(1)
        x = self.fc(x)

        return x

    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """Extract features before the final classifier."""
        if x.dim() == 3:
            x = x.unsqueeze(1)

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

        return x.flatten(1)


class ShallowConvNet(nn.Module):
    """
    Shallow ConvNet for EEG classification.
    Based on Schirrmeister et al. 2017.
    """

    def __init__(
        self,
        n_channels: int,
        n_samples: int,
        n_classes: int,
        n_filters: int = 40,
        dropout_rate: float = 0.5
    ):
        super().__init__()

        # Temporal convolution
        self.conv_time = nn.Conv2d(1, n_filters, (1, 25), bias=False)

        # Spatial convolution
        self.conv_spatial = nn.Conv2d(n_filters, n_filters, (n_channels, 1), bias=False)
        self.bn = nn.BatchNorm2d(n_filters)

        # Pooling
        self.pool = nn.AvgPool2d((1, 75), stride=(1, 15))
        self.dropout = nn.Dropout(dropout_rate)

        # Calculate output size
        temporal_out = n_samples - 25 + 1
        pooled_out = (temporal_out - 75) // 15 + 1
        self.fc_input_size = n_filters * pooled_out

        self.fc = nn.Linear(self.fc_input_size, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 3:
            x = x.unsqueeze(1)

        x = self.conv_time(x)
        x = self.conv_spatial(x)
        x = self.bn(x)
        x = x ** 2  # Square activation
        x = self.pool(x)
        x = torch.log(torch.clamp(x, min=1e-6))  # Log activation
        x = self.dropout(x)
        x = x.flatten(1)
        x = self.fc(x)

        return x
