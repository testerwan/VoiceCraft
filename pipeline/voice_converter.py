"""
Voice Converter - Convert singing voice timbre using RVC.

Input: synthesized vocal + RVC model (trained on original singer)
Output: vocal with original singer's timbre
"""

import numpy as np
import torch
import torch.nn.functional as F
from pathlib import Path
from dataclasses import dataclass
from typing import Optional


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
        self.device = device if torch.cuda.is_available() else "cpu"
        self._net_g = None
        self._vc = None

    def _load_model(self):
        """Load RVC model and index."""
        if self._net_g is not None:
            return

        try:
            import sys
            # Try to import from Applio's rvc module
            applio_path = Path(__file__).parent.parent / "applio"
            if applio_path.exists():
                sys.path.insert(0, str(applio_path))

            from rvc.infer.pipeline import Pipeline as VCConfig
            from rvc.infer.lib.infer_pack.models import SynthesizerTrnMs256NSFsid
            from fairseq import checkpoint_utils

            # Load model
            cpt = torch.load(self.model_path, map_location="cpu")
            self._net_g = SynthesizerTrnMs256NSFsid(*cpt["config"], is_half=False)
            self._net_g.load_state_dict(cpt["weight"], strict=False)
            self._net_g.eval().to(self.device)

            # Load index if available
            if self.index_path and Path(self.index_path).exists():
                import faiss
                self._index = faiss.read_index(self.index_path)

            self._vc = VCConfig(self.device)

        except ImportError as e:
            print(f"RVC not available: {e}. Voice conversion will be skipped.")
            self._net_g = None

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

        if self._net_g is None:
            # RVC not available, return original audio
            return ConversionResult(
                audio=audio,
                sample_rate=sample_rate,
                duration=len(audio) / sample_rate,
            )

        # Ensure audio is float32
        audio = audio.astype(np.float32)

        # Normalize
        max_val = np.abs(audio).max()
        if max_val > 0:
            audio = audio / max_val * 0.95

        # Resample to 16kHz for RVC processing
        if sample_rate != 16000:
            import librosa
            audio_16k = librosa.resample(audio, orig_sr=sample_rate, target_sr=16000)
        else:
            audio_16k = audio

        # Extract F0
        f0 = self._extract_f0(audio_16k, 16000)

        # Apply pitch shift
        if self.f0_up_key != 0:
            f0 = f0 * (2 ** (self.f0_up_key / 12))

        # Run voice conversion
        converted = self._run_conversion(audio_16k, f0)

        # Resample back to original sample rate
        if sample_rate != 16000:
            import librosa
            converted = librosa.resample(converted, orig_sr=16000, target_sr=sample_rate)

        # Normalize output
        max_val = np.abs(converted).max()
        if max_val > 0:
            converted = converted / max_val * 0.95

        return ConversionResult(
            audio=converted,
            sample_rate=sample_rate,
            duration=len(converted) / sample_rate,
        )

    def _extract_f0(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """Extract F0 using the configured method."""
        if self.f0_method == "rmvpe":
            try:
                from rmvpe import RMVPE
                model = RMVPE("checkpoints/rmvpe.pt", device=self.device)
                return model.infer_from_audio(audio, sr)
            except ImportError:
                pass

        # Fallback to librosa pyin
        import librosa
        f0, _, _ = librosa.pyin(audio, fmin=50, fmax=1100, sr=sr)
        return np.nan_to_num(f0, nan=0.0)

    def _run_conversion(self, audio: np.ndarray, f0: np.ndarray) -> np.ndarray:
        """Run the RVC voice conversion."""
        # This is a simplified version of RVC inference
        # Full implementation requires Applio's pipeline module
        try:
            from rvc.infer.pipeline import Pipeline

            pipeline = Pipeline(self.device)
            converted = pipeline.pipeline(
                model=self._net_g,
                net_g=self._net_g,
                vc_transform=0,
                input_audio=audio,
                f0=f0,
                f0_up_key=self.f0_up_key,
                f0_method=self.f0_method,
                index_rate=self.index_rate,
                filter_radius=self.filter_radius,
                rms_mix_rate=self.rms_mix_rate,
                protect=self.protect,
            )
            return converted
        except Exception as e:
            print(f"Voice conversion failed: {e}")
            return audio
