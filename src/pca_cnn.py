"""Band-axis PCA of the 16-band image stack, and the CNN classifier."""
import numpy as np
import torch.nn as nn
from sklearn.decomposition import PCA

from encoding import minmax_per_image


class BandPCA:
    """PCA along the band axis: every pixel of every image is one observation with 16 variables.
    Bands are z-scored first (PCA on the correlation matrix). Fit on training images only."""

    def fit(self, bands, k=None, seed=42):
        X = self._flat(bands)
        self.center_ = X.mean(0)
        sd = X.std(0)
        sd[sd < 1e-12] = 1.0
        self.scale_ = sd
        self.pca_ = PCA(n_components=k or X.shape[1], svd_solver='full',
                        random_state=seed).fit((X - self.center_) / self.scale_)
        return self

    @staticmethod
    def _flat(bands):
        return bands.transpose(0, 2, 3, 1).reshape(-1, bands.shape[1]).astype(np.float32)

    def transform(self, bands, k=3):
        """(N, 16, H, W) -> (N, k, H, W), each component image min-max scaled to [0, 1]."""
        N, B, H, W = bands.shape
        Xs = (self._flat(bands) - self.center_) / self.scale_
        Z = (Xs - self.pca_.mean_) @ self.pca_.components_[:k].T
        Z = np.ascontiguousarray(Z.reshape(N, H, W, k).transpose(0, 3, 1, 2)).astype(np.float32)
        for c in range(k):
            Z[:, c] = minmax_per_image(Z[:, c])
        return Z


class CNNModel(nn.Module):
    """Four convolution blocks, global average pooling and two dense layers.
    in_channels = 16 (all bands) or k (PCA)."""

    def __init__(self, in_channels=16, num_classes=4, dropout=0.3):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)))
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(256, 128), nn.ReLU(), nn.Dropout(dropout),
                                nn.Linear(128, num_classes))

    def forward(self, x):
        return self.fc(self.conv(x))
