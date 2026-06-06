"""
Melody Extractor - Extract F0 (fundamental frequency) from vocals.

Input: vocal audio file path
Output: F0 curve (pitch at each time frame)
"""

import numpy as np
import torch
from pathlib import Path
from dataclasses import dataclass
from typing import Optional, Literal

from .device import resolve_device


@dataclass
class MelodyData:
    """Melody information extracted from vocals."""
    f0: np.ndarray          # F0 values in Hz (0 for unvoiced frames)
    times: np.ndarray       # Time in seconds for each frame
    voiced: np.ndarray      # Boolean mask of voiced frames
    midi_notes: np.ndarray  # F0 converted to MIDI note numbers
    tempo: float            # Detected tempo in BPM
    beat_times: np.ndarray  # Beat timestamps


class MelodyExtractor:
    """Extract melody (F0 curve) from vocal audio."""

    def __init__(
        self,
        method: Literal["rmvpe", "crepe", "harvest"] = "rmvpe",
        fmin: float = 50.0,
        fmax: float = 1100.0,
        frame_period: float = 0.01,
        device: str = "cuda",
    ):
        self.method = method
        self.fmin = fmin
        self.fmax = fmax
        self.frame_period = frame_period
        self.device = resolve_device(device)

    def extract(self, audio_path: str) -> MelodyData:
        """
        Extract melody from vocal audio.

        Args:
            audio_path: Path to vocal audio file

        Returns:
            MelodyData with F0 curve and timing information
        """
        import librosa

        # Load audio
        y, sr = librosa.load(audio_path, sr=None)

        # Extract F0 based on method
        if self.method == "rmvpe":
            f0, times = self._extract_rmvpe(y, sr)
        elif self.method == "crepe":
            f0, times = self._extract_crepe(y, sr)
        else:
            f0, times = self._extract_harvest(y, sr)

        # Convert to MIDI notes (0 for unvoiced)
        midi_notes = np.zeros_like(f0)
        voiced_mask = f0 > 0
        midi_notes[voiced_mask] = 12 * np.log2(f0[voiced_mask] / 440.0) + 69

        # Extract tempo and beats
        tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr)
        beat_times = librosa.frames_to_time(beat_frames, sr=sr)

        return MelodyData(
            f0=f0,
            times=times,
            voiced=voiced_mask,
            midi_notes=midi_notes,
            tempo=float(tempo),
            beat_times=beat_times,
        )

    def _extract_rmvpe(self, y: np.ndarray, sr: int):
        """Extract F0 using RMVPE (most accurate for singing)."""
        try:
            from rmvpe import RMVPE

            model = RMVPE("checkpoints/rmvpe.pt", device=self.device)
            f0 = model.infer_from_audio(y, sr, self.fmin, self.fmax)

            # Generate time array
            hop_length = int(sr * self.frame_period)
            times = np.arange(len(f0)) * self.frame_period

            return f0, times
        except ImportError:
            print("RMVPE not available, falling back to librosa pyin")
            return self._extract_fallback(y, sr)

    def _extract_crepe(self, y: np.ndarray, sr: int):
        """Extract F0 using CREPE (neural network based)."""
        try:
            import torchcrepe

            # Resample to 16kHz for CREPE
            if sr != 16000:
                import librosa
                y_16k = librosa.resample(y, orig_sr=sr, target_sr=16000)
            else:
                y_16k = y

            audio_tensor = torch.from_numpy(y_16k).float().unsqueeze(0).to(self.device)

            f0, confidence = torchcrepe.predict(
                audio_tensor,
                16000,
                self.fmin,
                self.fmax,
                batch_size=2048,
                device=self.device,
                return_periodicity=True,
            )

            f0 = f0.squeeze(0).cpu().numpy()
            confidence = confidence.squeeze(0).cpu().numpy()

            # Filter low confidence
            f0[confidence < 0.5] = 0

            times = np.arange(len(f0)) * self.frame_period
            return f0, times
        except ImportError:
            print("CREPE not available, falling back to librosa pyin")
            return self._extract_fallback(y, sr)

    def _extract_harvest(self, y: np.ndarray, sr: int):
        """Extract F0 using Harvest (from pyworld)."""
        try:
            import pyworld as pw

            f0, sp, ap = pw.harvest(
                y.astype(np.float64),
                sr,
                f0_floor=self.fmin,
                f0_ceil=self.fmax,
                frame_period=self.frame_period * 1000,
            )

            times = np.arange(len(f0)) * self.frame_period
            return f0, times
        except ImportError:
            print("PyWorld not available, falling back to librosa pyin")
            return self._extract_fallback(y, sr)

    def _extract_fallback(self, y: np.ndarray, sr: int):
        """Fallback F0 extraction using librosa pyin."""
        import librosa

        f0, voiced_flag, _ = librosa.pyin(
            y,
            fmin=self.fmin,
            fmax=self.fmax,
            sr=sr,
            hop_length=int(sr * self.frame_period),
        )

        # Replace NaN with 0
        f0 = np.nan_to_num(f0, nan=0.0)
        times = np.arange(len(f0)) * self.frame_period

        return f0, times
