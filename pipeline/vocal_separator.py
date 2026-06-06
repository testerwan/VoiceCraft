"""
Vocal Separator - Separate vocals from instrumental using Demucs.

Input: audio file path (mp3/wav/flac)
Output: vocal.wav, instrumental.wav
"""

import os
import torch
import torchaudio
from pathlib import Path
from dataclasses import dataclass
from typing import Optional

from .device import resolve_device


@dataclass
class SeparationResult:
    vocal_path: str
    instrumental_path: str
    sample_rate: int


class VocalSeparator:
    """Separate vocals from instrumental using Demucs."""

    def __init__(
        self,
        model_name: str = "htdemucs",
        device: str = "cuda",
        shifts: int = 1,
        overlap: float = 0.25,
    ):
        self.model_name = model_name
        self.device = resolve_device(device)
        self.shifts = shifts
        self.overlap = overlap
        self._model = None

    def _load_model(self):
        """Lazy load the Demucs model."""
        if self._model is None:
            from demucs.pretrained import get_model
            from demucs.apply import BagOfModels

            self._model = get_model(self.model_name)
            if isinstance(self._model, BagOfModels):
                self._model = self._model.models[0]
            self._model.to(self.device)
            self._model.eval()

    def separate(
        self,
        input_path: str,
        output_dir: Optional[str] = None,
    ) -> SeparationResult:
        """
        Separate vocals from instrumental.

        Args:
            input_path: Path to input audio file
            output_dir: Directory to save separated files (default: same as input)

        Returns:
            SeparationResult with paths to vocal and instrumental files
        """
        from demucs.apply import apply_model
        from demucs.audio import save_audio

        input_path = Path(input_path)
        if output_dir is None:
            output_dir = input_path.parent
        else:
            output_dir = Path(output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)

        # Load audio
        wav, sr = torchaudio.load(str(input_path))

        # Resample if needed (Demucs expects 44100 Hz)
        if sr != 44100:
            wav = torchaudio.transforms.Resample(sr, 44100)(wav)
            sr = 44100

        # Ensure stereo
        if wav.shape[0] == 1:
            wav = wav.repeat(2, 1)

        # Add batch dimension
        wav = wav.unsqueeze(0).to(self.device)

        # Load model and separate
        self._load_model()

        with torch.no_grad():
            sources = apply_model(
                self._model,
                wav,
                shifts=self.shifts,
                overlap=self.overlap,
                device=self.device,
            )

        # sources shape: (batch, n_sources, channels, time)
        # Demucs outputs: drums, bass, other, vocals
        source_names = self._model.sources
        vocal_idx = source_names.index("vocals")

        vocals = sources[0, vocal_idx]  # (channels, time)
        # Instrumental = sum of all non-vocal sources
        instrumental = sources[0].sum(dim=0) - vocals

        # Save files
        stem = input_path.stem
        vocal_path = output_dir / f"{stem}_vocals.wav"
        instrumental_path = output_dir / f"{stem}_instrumental.wav"

        save_audio(vocals.cpu(), str(vocal_path), sr)
        save_audio(instrumental.cpu(), str(instrumental_path), sr)

        return SeparationResult(
            vocal_path=str(vocal_path),
            instrumental_path=str(instrumental_path),
            sample_rate=sr,
        )
