"""
Mixer - Mix vocal and instrumental tracks.

Input: vocal audio + instrumental audio
Output: mixed audio file
"""

import numpy as np
import soundfile as sf
from pathlib import Path
from dataclasses import dataclass
from typing import Optional, Literal


@dataclass
class MixResult:
    output_path: str
    duration: float
    sample_rate: int


class Mixer:
    """Mix vocal and instrumental tracks."""

    def __init__(
        self,
        vocal_volume: float = 1.0,
        instrumental_volume: float = 1.0,
        output_format: Literal["wav", "mp3", "flac"] = "wav",
        sample_rate: int = 44100,
    ):
        self.vocal_volume = vocal_volume
        self.instrumental_volume = instrumental_volume
        self.output_format = output_format
        self.sample_rate = sample_rate

    def mix(
        self,
        vocal_path: Optional[str] = None,
        instrumental_path: Optional[str] = None,
        vocal_audio: Optional[np.ndarray] = None,
        instrumental_audio: Optional[np.ndarray] = None,
        output_path: Optional[str] = None,
    ) -> MixResult:
        """
        Mix vocal and instrumental tracks.

        Args:
            vocal_path: Path to vocal audio file
            instrumental_path: Path to instrumental audio file
            vocal_audio: Vocal audio as numpy array (alternative to path)
            instrumental_audio: Instrumental audio as numpy array (alternative to path)
            output_path: Output file path

        Returns:
            MixResult with output path and metadata
        """
        # Load audio if paths provided
        if vocal_path and vocal_audio is None:
            vocal_audio, sr_v = sf.read(vocal_path)
            if sr_v != self.sample_rate:
                import librosa
                vocal_audio = librosa.resample(
                    vocal_audio.T, orig_sr=sr_v, target_sr=self.sample_rate
                ).T
            # Ensure mono or stereo
            if vocal_audio.ndim == 1:
                vocal_audio = np.stack([vocal_audio, vocal_audio], axis=-1)

        if instrumental_path and instrumental_audio is None:
            instrumental_audio, sr_i = sf.read(instrumental_path)
            if sr_i != self.sample_rate:
                import librosa
                instrumental_audio = librosa.resample(
                    instrumental_audio.T, orig_sr=sr_i, target_sr=self.sample_rate
                ).T
            if instrumental_audio.ndim == 1:
                instrumental_audio = np.stack([instrumental_audio, instrumental_audio], axis=-1)

        # Validate inputs
        if vocal_audio is None and instrumental_audio is None:
            raise ValueError("Must provide at least one audio source")

        # If only one source, return it directly
        if vocal_audio is None:
            mixed = instrumental_audio * self.instrumental_volume
        elif instrumental_audio is None:
            mixed = vocal_audio * self.vocal_volume
        else:
            # Align lengths
            min_len = min(len(vocal_audio), len(instrumental_audio))
            vocal_audio = vocal_audio[:min_len]
            instrumental_audio = instrumental_audio[:min_len]

            # Mix with volume adjustment
            mixed = (
                vocal_audio * self.vocal_volume +
                instrumental_audio * self.instrumental_volume
            )

        # Normalize to prevent clipping
        max_val = np.abs(mixed).max()
        if max_val > 0.99:
            mixed = mixed / max_val * 0.95

        # Generate output path if not provided
        if output_path is None:
            output_path = f"output/mix.{self.output_format}"

        # Ensure output directory exists
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Write output
        sf.write(str(output_path), mixed, self.sample_rate)

        return MixResult(
            output_path=str(output_path),
            duration=len(mixed) / self.sample_rate,
            sample_rate=self.sample_rate,
        )
