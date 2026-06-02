"""
RVC Architecture - Model definitions for RVC v2 voice conversion.

Simplified architecture definitions for loading and running RVC models.
Based on RVC-Project architecture.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional


class ResBlock(nn.Module):
    """Residual block with dilated convolutions."""

    def __init__(self, channels: int, kernel_size: int = 3, dilation: tuple = (1, 3, 5)):
        super().__init__()
        self.convs = nn.ModuleList()
        for d in dilation:
            self.convs.append(
                nn.Sequential(
                    nn.LeakyReLU(0.1),
                    nn.Conv1d(
                        channels, channels, kernel_size,
                        padding=(kernel_size * d - d) // 2, dilation=d,
                    ),
                    nn.LeakyReLU(0.1),
                    nn.Conv1d(channels, channels, kernel_size, padding=kernel_size // 2),
                )
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for conv in self.convs:
            x = x + conv(x)
        return x


class Generator(nn.Module):
    """NSF-based generator for voice conversion."""

    def __init__(
        self,
        inter_channels: int = 192,
        hidden_channels: int = 192,
        n_layers: int = 4,
        n_resblocks: int = 4,
        upsample_rates: tuple = (5, 4, 2, 2, 2),
        upsample_initial_channel: int = 512,
        upsample_kernel_sizes: tuple = (11, 8, 4, 4, 4),
    ):
        super().__init__()

        self.n_layers = n_layers
        self.hidden_channels = hidden_channels

        # Pre-net
        self.pre = nn.Conv1d(inter_channels, hidden_channels, 3, padding=1)

        # Residual blocks
        self.resblocks = nn.ModuleList()
        for _ in range(n_resblocks):
            self.resblocks.append(ResBlock(hidden_channels))

        # Upsampling layers
        self.ups = nn.ModuleList()
        for i, (u, k) in enumerate(zip(upsample_rates, upsample_kernel_sizes)):
            self.ups.append(
                nn.ConvTranspose1d(
                    hidden_channels if i == 0 else upsample_initial_channel // (2 ** i),
                    upsample_initial_channel // (2 ** (i + 1)),
                    k, u, padding=(k - u) // 2,
                )
            )

        # Post-net
        self.post = nn.Sequential(
            nn.LeakyReLU(0.1),
            nn.Conv1d(upsample_initial_channel // (2 ** len(upsample_rates)), 1, 7, padding=3),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pre(x)
        for resblock in self.resblocks:
            x = resblock(x)
        for up in self.ups:
            x = F.leaky_relu(x, 0.1)
            x = up(x)
        x = self.post(x)
        return x


class SynthesizerTrnMs256NSFsid(nn.Module):
    """
    RVC v2 Synthesizer with NSF (Neural Source Filter) architecture.

    This is the main model used in RVC for voice conversion.
    """

    def __init__(
        self,
        spec_channels: int = 1025,
        segment_size: int = 32,
        inter_channels: int = 192,
        hidden_channels: int = 192,
        filter_channels: int = 768,
        n_heads: int = 2,
        n_layers: int = 6,
        kernel_size: int = 3,
        p_dropout: float = 0.0,
        resblock: str = "1",
        resblock_kernel_sizes: tuple = (3, 7, 11),
        resblock_dilation_sizes: tuple = ((1, 3, 5), (1, 3, 5), (1, 3, 5)),
        spk_embed_dim: int = 109,
        gin_channels: int = 256,
        sr: int = 40000,
        **kwargs,
    ):
        super().__init__()

        self.spec_channels = spec_channels
        self.inter_channels = inter_channels
        self.hidden_channels = hidden_channels
        self.filter_channels = filter_channels
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.kernel_size = kernel_size
        self.p_dropout = p_dropout
        self.segment_size = segment_size
        self.spk_embed_dim = spk_embed_dim
        self.gin_channels = gin_channels
        self.sr = sr

        # Content encoder projection
        self.enc_p = nn.Conv1d(256, inter_channels, 1)

        # Generator
        self.dec = Generator(
            inter_channels=inter_channels,
            hidden_channels=hidden_channels,
        )

        # Speaker embedding
        self.emb_g = nn.Embedding(spk_embed_dim, gin_channels)

    def infer(
        self,
        phone: torch.Tensor,
        pitch: torch.Tensor,
        ds: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Run inference for voice conversion.

        Args:
            phone: Content features from HuBERT (batch, 256, time)
            pitch: F0 pitch values (batch, time)
            ds: Speaker ID for multi-speaker models (optional)

        Returns:
            Converted audio waveform
        """
        # Project content features
        x = self.enc_p(phone)

        # Run generator
        audio = self.dec(x)

        return audio
