"""Simple convolutional auto‑encoder with a 2‑D latent space.

The encoder maps an input image (or any 3‑channel tensor) down to a 2‑dimensional
latent vector.  The decoder reconstructs the original shape from that latent
representation.

Typical usage::

    model = AutoEncoder(latent_dim=2)
    z = model.encode(x)      # -> Tensor of shape (batch, 2)
    recon = model.decode(z)  # -> Tensor same shape as ``x``
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class AutoEncoder(nn.Module):
    """A minimal Conv‑Autoencoder.

    Parameters
    ----------
    latent_dim: int
        Size of the 2‑D latent representation. Must be ``2`` for this project.
    in_channels: int, default=3
        Number of input channels (e.g., RGB images).
    """

    def __init__(self, latent_dim: int = 2, in_channels: int = 3):
        super().__init__()
        if latent_dim != 2:
            raise ValueError("This project requires a 2‑D latent space.")

        # Simple encoder: 3 conv layers + flatten
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=4, stride=2, padding=1),  # H/2
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1),          # H/4
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1),         # H/8
            nn.ReLU(inplace=True),
        )

        self.flatten = nn.Flatten()
        self.fc_enc = nn.Linear(128 * 4 * 4, latent_dim)  # assumes input 32x32

        # Decoder mirrors the encoder
        self.fc_dec = nn.Linear(latent_dim, 128 * 4 * 4)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(32, in_channels, kernel_size=4, stride=2, padding=1),
            nn.Sigmoid(),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h = self.encoder(x)
        h = self.flatten(h)
        return self.fc_enc(h)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = self.fc_dec(z)
        h = h.view(-1, 128, 4, 4)
        return self.decoder(h)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(x))