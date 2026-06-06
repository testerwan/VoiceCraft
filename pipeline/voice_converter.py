"""
Voice Converter - Convert singing voice timbre using RVC.

Input: synthesized vocal + RVC model (trained on original singer)
Output: vocal with original singer's timbre

Supports two backends:
1. Standalone RVC inference (built-in, no Applio dependency)
2. Applio RVC pipeline (if Applio is installed)
"""

import numpy as np
import torch
from pathlib import Path
from dataclasses import dataclass
from typing import Optional

from .device import resolve_device


@dataclass
class ConversionResult:
    audio: np.ndarray
    sample_rate: int
    duration: float


class VoiceConverter:
    """Convert voice timbre using RVC (Retrieval-based Voice Conversion)."""

    def __init__(
        self,
        model_path: str = "",
        index_path: str = "",
        f0_up_key: int = 0,
        f0_method: str = "rmvpe",
        index_rate: float = 0.5,
        filter_radius: int = 3,
        rms_mix_rate: float = 0.25,
        protect: float = 0.33,
        device: str = "cuda",
    ):
        self.model_path = model_path
        self.index_path = index_path
        self.f0_up_key = f0_up_key
        self.f0_method = f0_method
        self.index_rate = index_rate
        self.filter_radius = filter_radius
        self.rms_mix_rate = rms_mix_rate
        self.protect = protect
        self.device = resolve_device(device)
        self._backend = None
        self._rvc = None

    def _load_model(self):
        """Load RVC model - tries standalone first, then Applio."""
        if self._backend is not None:
            return

        if not self.model_path:
            self._backend = "none"
            return

        # Try standalone RVC inference
        try:
            from .rvc_inference import RVCInference

            self._rvc = RVCInference(
                model_path=self.model_path,
                index_path=self.index_path,
                device=self.device,
            )
            if self._rvc.load_model():
                self._backend = "standalone"
                print("Using standalone RVC inference")
                return
        except Exception as e:
            print(f"Standalone RVC failed: {e}")

        # Try Applio backend
        try:
            import sys
            applio_path = Path(__file__).parent.parent / "applio"
            if applio_path.exists():
                sys.path.insert(0, str(applio_path))
                from rvc.infer.pipeline import Pipeline
                self._backend = "applio"
                print("Using Applio RVC pipeline")
                return
        except ImportError:
            pass

        self._backend = "none"
        print("No RVC backend available. Voice conversion will be skipped.")

    def convert(
        self,
        audio: np.ndarray,
        sample_rate: int = 44100,
    ) -> ConversionResult:
        """
        Convert voice timbre.

        Args:
            audio: Input audio waveform
            sample_rate: Sample rate of input audio

        Returns:
            ConversionResult with converted audio
        """
        self._load_model()

        if self._backend == "none":
            return ConversionResult(
                audio=audio,
                sample_rate=sample_rate,
                duration=len(audio) / sample_rate,
            )

        # Ensure float32
        audio = audio.astype(np.float32)

        # Normalize
        max_val = np.abs(audio).max()
        if max_val > 0:
            audio = audio / max_val * 0.95

        # Run conversion based on backend
        if self._backend == "standalone":
            converted = self._convert_standalone(audio, sample_rate)
        elif self._backend == "applio":
            converted = self._convert_applio(audio, sample_rate)
        else:
            converted = audio

        # Normalize output
        max_val = np.abs(converted).max()
        if max_val > 0:
            converted = converted / max_val * 0.95

        return ConversionResult(
            audio=converted,
            sample_rate=sample_rate,
            duration=len(converted) / sample_rate,
        )

    def _convert_standalone(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        """Convert using standalone RVC inference."""
        return self._rvc.convert(
            audio=audio,
            sample_rate=sample_rate,
            f0_up_key=self.f0_up_key,
            f0_method=self.f0_method,
            index_rate=self.index_rate,
            filter_radius=self.filter_radius,
            rms_mix_rate=self.rms_mix_rate,
            protect=self.protect,
        )

    def _convert_applio(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        """Convert using Applio RVC pipeline."""
        try:
            import sys
            applio_path = Path(__file__).parent.parent / "applio"
            sys.path.insert(0, str(applio_path))

            # Resample to 16kHz for RVC
            if sample_rate != 16000:
                import librosa
                audio_16k = librosa.resample(audio, orig_sr=sample_rate, target_sr=16000)
            else:
                audio_16k = audio

            # Extract F0
            f0 = self._extract_f0(audio_16k, 16000)
            if self.f0_up_key != 0:
                f0 = f0 * (2 ** (self.f0_up_key / 12))

            # Load model
            cpt = torch.load(self.model_path, map_location="cpu")
            from rvc.infer.lib.infer_pack.models import SynthesizerTrnMs256NSFsid
            net_g = SynthesizerTrnMs256NSFsid(*cpt["config"], is_half=False)
            net_g.load_state_dict(cpt["weight"], strict=False)
            net_g.eval().to(self.device)

            # Run conversion
            from rvc.infer.pipeline import Pipeline
            pipeline = Pipeline(self.device)
            converted = pipeline.pipeline(
                model=net_g,
                net_g=net_g,
                vc_transform=0,
                input_audio=audio_16k,
                f0=f0,
                f0_up_key=self.f0_up_key,
                f0_method=self.f0_method,
                index_rate=self.index_rate,
                filter_radius=self.filter_radius,
                rms_mix_rate=self.rms_mix_rate,
                protect=self.protect,
            )

            # Resample back
            if sample_rate != 16000:
                import librosa
                converted = librosa.resample(converted, orig_sr=16000, target_sr=sample_rate)

            return converted

        except Exception as e:
            print(f"Applio conversion failed: {e}")
            return audio

    def _extract_f0(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """Extract F0 using the configured method."""
        if self.f0_method == "rmvpe":
            try:
                from rmvpe import RMVPE
                model = RMVPE("checkpoints/rmvpe.pt", device=self.device)
                return model.infer_from_audio(audio, sr)
            except ImportError:
                pass

        import librosa
        f0, _, _ = librosa.pyin(audio, fmin=50, fmax=1100, sr=sr)
        return np.nan_to_num(f0, nan=0.0)
