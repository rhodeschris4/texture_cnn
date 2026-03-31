"""
Model Architecture Module
CNN for FFT spectra, MLP for DSP features, and their fusion.
v2: Deeper CNN with residual connections, better regularization.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    """Simple residual block: two conv layers with a skip connection."""

    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        residual = x
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        x = F.relu(x + residual)
        return x


class CNNBranch(nn.Module):
    """Deeper CNN with residual blocks for processing FFT magnitude spectra.

    Architecture:
        Conv 32 (stride 2) → ResBlock → Conv 64 (stride 2) → ResBlock →
        Conv 128 (stride 2) → ResBlock → Conv 256 (stride 2) → ResBlock →
        AdaptiveAvgPool → FC

    Input: (B, 1, fft_size, fft_size)
    Output: (B, feat_dim)
    """

    def __init__(self, feat_dim: int = 256):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm2d(32),
            nn.ReLU(),
        )
        self.stage1 = nn.Sequential(
            ResBlock(32),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
        )
        self.stage2 = nn.Sequential(
            ResBlock(64),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
        )
        self.stage3 = nn.Sequential(
            ResBlock(128),
            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)  # global average pool -> (B, 256, 1, 1)
        self.fc = nn.Sequential(
            nn.Linear(256, feat_dim),
            nn.ReLU(),
            nn.Dropout(0.4),
        )

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x


class MLPBranch(nn.Module):
    """MLP for processing the 80-dim DSP feature vector.

    Input: (B, 80)
    Output: (B, mlp_feat_dim)
    """

    def __init__(self, input_dim: int = 80, feat_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.BatchNorm1d(input_dim),
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, feat_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
        )

    def forward(self, x):
        return self.net(x)


class TextureClassifier(nn.Module):
    """Hybrid CNN+MLP model for texture classification.

    Args:
        num_classes: Number of material classes (11 for KTH-TIPS2).
        use_dsp: Whether to include the DSP feature branch.
        dsp_dim: Dimensionality of DSP feature vector (80).
        cnn_feat_dim: CNN branch output dimension.
        mlp_feat_dim: MLP branch output dimension.
    """

    def __init__(
        self,
        num_classes: int = 11,
        use_dsp: bool = True,
        dsp_dim: int = 80,
        cnn_feat_dim: int = 256,
        mlp_feat_dim: int = 64,
    ):
        super().__init__()
        self.use_dsp = use_dsp

        self.cnn = CNNBranch(feat_dim=cnn_feat_dim)

        if use_dsp:
            self.mlp = MLPBranch(input_dim=dsp_dim, feat_dim=mlp_feat_dim)
            fusion_dim = cnn_feat_dim + mlp_feat_dim
        else:
            self.mlp = None
            fusion_dim = cnn_feat_dim

        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(128, num_classes),
        )

    def forward(self, spectrum: torch.Tensor, dsp: torch.Tensor = None) -> torch.Tensor:
        cnn_feat = self.cnn(spectrum)

        if self.use_dsp and dsp is not None:
            mlp_feat = self.mlp(dsp)
            fused = torch.cat([cnn_feat, mlp_feat], dim=1)
        else:
            fused = cnn_feat

        logits = self.classifier(fused)
        return logits
