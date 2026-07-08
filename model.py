"""
Model Architecture Module v2
Deeper CNN with residual blocks, MLP for DSP features, and fusion.
Supports configurable input channels (1 for grayscale, 3 for RGB).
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

    Input: (B, in_channels, H, W)
    Output: (B, feat_dim)
    """

    def __init__(self, in_channels: int = 1, feat_dim: int = 256):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=5, stride=2, padding=2),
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
        self.pool = nn.AdaptiveAvgPool2d(1)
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
    """MLP for processing the 80-dim DSP feature vector."""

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
        in_channels: 1 for grayscale FFT, 3 for RGB FFT.
        use_dsp: Whether to include the DSP feature branch.
        dsp_dim: Dimensionality of DSP feature vector (80).
        cnn_feat_dim: CNN branch output dimension.
        mlp_feat_dim: MLP branch output dimension.
    """

    def __init__(
        self,
        num_classes: int = 11,
        in_channels: int = 1,
        use_cnn: bool = True,
        use_dsp: bool = True,
        dsp_dim: int = 80,
        cnn_feat_dim: int = 256,
        mlp_feat_dim: int = 64,
    ):
        super().__init__()
        assert use_cnn or use_dsp, "Model needs at least one branch (CNN or DSP)."
        self.use_cnn = use_cnn
        self.use_dsp = use_dsp

        fusion_dim = 0
        if use_cnn:
            self.cnn = CNNBranch(in_channels=in_channels, feat_dim=cnn_feat_dim)
            fusion_dim += cnn_feat_dim
        else:
            self.cnn = None

        if use_dsp:
            self.mlp = MLPBranch(input_dim=dsp_dim, feat_dim=mlp_feat_dim)
            fusion_dim += mlp_feat_dim
        else:
            self.mlp = None

        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(128, num_classes),
        )

    def forward(
        self, spectrum: torch.Tensor = None, dsp: torch.Tensor = None
    ) -> torch.Tensor:
        feats = []
        if self.use_cnn:
            feats.append(self.cnn(spectrum))
        if self.use_dsp and dsp is not None:
            feats.append(self.mlp(dsp))

        fused = feats[0] if len(feats) == 1 else torch.cat(feats, dim=1)
        logits = self.classifier(fused)
        return logits
