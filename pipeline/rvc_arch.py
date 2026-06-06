"""
RVC Architecture - Model definitions for RVC v2 voice conversion.

Simplified architecture definitions for loading and running RVC models.
Based on RVC-Project architecture with NSF (Neural Source Filter).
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


class SourceModule(nn.Module):
    """NSF source module - generates harmonic excitation from F0."""

    def __init__(self, sampling_rate: int = 40000, harmonic_num: int = 0):
        super().__init__()
        self.sampling_rate = sampling_rate
        self.harmonic_num = harmonic_num
        # Linear projection for harmonic + noise source
        self.l_linear = nn.Linear(harmonic_num + 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Generate source excitation signal from F0.

        Args:
            x: F0 values (batch, time)

        Returns:
            Source signal (batch, 1, time * hop_size)
        """
        # Source module expects F0 in Hz
        # Generate sawtooth-like harmonic source
        with torch.no_grad():
            # Create time indices
            batch_size, n_frames = x.shape
            # Upsample F0 to sample level
            f0_up = F.interpolate(
                x.unsqueeze(1), scale_factor=512, mode="linear", align_corners=True
            )  # (batch, 1, time * 512)
            f0_up = f0_up.squeeze(1)  # (batch, time * 512)

            # Generate harmonic source (sawtooth approximation)
            t = torch.arange(f0_up.shape[-1], device=x.device, dtype=x.dtype)
            t = t.unsqueeze(0).expand(batch_size, -1)

            # Phase accumulation from F0
            phase = torch.cumsum(f0_up / self.sampling_rate, dim=-1)
            phase = phase % 1.0  # Wrap to [0, 1)

            # Generate harmonics
            source = torch.zeros_like(phase)
            for i in range(self.harmonic_num + 1):
                source += torch.sin(2 * np.pi * (i + 1) * phase) / (i + 1)

            # Add noise component
            noise = torch.randn_like(source) * 0.003
            source = source + noise

        return source.unsqueeze(1)  # (batch, 1, time)


class Generator(nn.Module):
    """NSF-based generator for voice conversion with upsampling."""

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
    Combines content features (from HuBERT) with pitch (F0) to generate
    voice-converted audio.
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

        # Content encoder projection (HuBERT 256-dim -> inter_channels)
        self.enc_p = nn.Conv1d(256, inter_channels, 1)

        # NSF source module
        self.source = SourceModule(sampling_rate=sr, harmonic_num=0)

        # Source projection
        self.source_proj = nn.Conv1d(1, inter_channels, 1)

        # Generator (decoder)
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
            phone: Content features from HuBERT (batch, 256, time) or (batch, time, 256)
            pitch: F0 pitch values in Hz (batch, time)
            ds: Speaker ID for multi-speaker models (optional)

        Returns:
            Converted audio waveform
        """
        # Ensure phone is (batch, 256, time)
        if phone.dim() == 3 and phone.shape[-1] == 256:
            phone = phone.transpose(1, 2)

        # Ensure pitch is (batch, time)
        if pitch.dim() == 1:
            pitch = pitch.unsqueeze(0)

        # Match time dimension
        min_len = min(phone.shape[-1], pitch.shape[-1])
        phone = phone[:, :, :min_len]
        pitch = pitch[:, :min_len]

        # Project content features
        x = self.enc_p(phone)  # (batch, inter_channels, time)

        # Generate source excitation from F0
        source = self.source(pitch)  # (batch, 1, time * upsample_factor)

        # Trim source to match x length (source may be longer due to upsampling)
        if source.shape[-1] > x.shape[-1]:
            source = source[:, :, :x.shape[-1]]
        elif source.shape[-1] < x.shape[-1]:
            # Pad source
            pad_len = x.shape[-1] - source.shape[-1]
            source = F.pad(source, (0, pad_len))

        # Add source to content features
        x = x + self.source_proj(source)

        # Run generator
        audio = self.dec(x)

        return audio
