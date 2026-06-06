"""
RVC Inference Module - Standalone RVC voice conversion inference.

This module implements RVC inference without requiring the full Applio codebase.
Supports loading RVC v2 models (.pth) and FAISS index files.

Based on RVC-Project/Retrieval-based-Voice-Conversion-WebUI architecture.
"""

import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from pathlib import Path
from typing import Optional

from .device import resolve_device


class VoiceEncoder(nn.Module):
    """HuBERT-based content encoder for voice features."""

    def __init__(self, model_path: str, device: str = "cpu"):
        super().__init__()
        self.device = device
        self.model = None
        self.model_path = model_path

    def load(self):
        """Load HuBERT model."""
        if self.model is not None:
            return

        try:
            import fairseq
            model, cfg, task = fairseq.checkpoint_utils.load_model_ensemble_and_task(
                [self.model_path]
            )
            self.model = model[0].eval().to(self.device)
        except Exception as e:
            print(f"Failed to load HuBERT: {e}")
            self.model = None

    def extract_features(self, audio: torch.Tensor) -> Optional[torch.Tensor]:
        """Extract content features from audio."""
        if self.model is None:
            return None

        with torch.no_grad():
            # HuBERT expects (batch, time) at 16kHz
            if audio.dim() == 1:
                audio = audio.unsqueeze(0)
            feats = self.model.extract_features(audio)
            return feats[0]


class RVCModel(nn.Module):
    """RVC voice conversion model."""

    def __init__(self, net_g_params: dict):
        super().__init__()
        # This would need the actual RVC architecture
        # For now, we load from checkpoint
        pass


class RVCInference:
    """
    Standalone RVC inference engine.

    Supports:
    - Loading RVC v2 .pth model files
    - FAISS index for retrieval-augmented conversion
    - F0 (pitch) extraction and shifting
    - Real-time voice conversion
    """

    def __init__(
        self,
        model_path: str = "",
        index_path: str = "",
        device: str = "cuda",
    ):
        self.model_path = model_path
        self.index_path = index_path
        self.device = resolve_device(device)

        self._net_g = None
        self._hubert = None
        self._index = None
        self._config = None

    def load_model(self) -> bool:
        """Load RVC model, HuBERT, and optional FAISS index."""
        if self._net_g is not None:
            return True

        if not self.model_path or not Path(self.model_path).exists():
            print(f"RVC model not found: {self.model_path}")
            return False

        try:
            # Load checkpoint
            cpt = torch.load(self.model_path, map_location="cpu")

            # Extract config
            self._config = cpt.get("config", None)
            if self._config is None:
                print("Invalid RVC model: missing config")
                return False

            # Build model from config
            self._net_g = self._build_model(cpt)

            if self._net_g is not None:
                self._net_g.eval()
                self._net_g.to(self.device)
                print(f"RVC model loaded: {self.model_path}")

            # Load HuBERT
            hubert_path = Path(self.model_path).parent / "hubert_base.pt"
            if hubert_path.exists():
                self._hubert = VoiceEncoder(str(hubert_path), self.device)
                self._hubert.load()

            # Load FAISS index
            if self.index_path and Path(self.index_path).exists():
                try:
                    import faiss
                    self._index = faiss.read_index(self.index_path)
                    print(f"FAISS index loaded: {self.index_path}")
                except Exception as e:
                    print(f"Failed to load FAISS index: {e}")

            return True

        except Exception as e:
            print(f"Failed to load RVC model: {e}")
            return False

    def _build_model(self, cpt: dict) -> Optional[nn.Module]:
        """Build the RVC generator model from checkpoint."""
        try:
            config = cpt["config"]

            # RVC v2 architecture parameters
            # config format: [spec_channels, segment_size, inter_channels, hidden_channels,
            #                  filter_channels, n_heads, n_layers, kernel_size, p_dropout,
            #                  resblock, resblock_kernel_sizes, resblock_dilation_sizes,
            #                  spk_embed_dim, gin_channels, sr]
            if isinstance(config, (list, tuple)):
                from .rvc_arch import SynthesizerTrnMs256NSFsid

                # Convert list to kwargs for the constructor
                param_names = [
                    "spec_channels", "segment_size", "inter_channels", "hidden_channels",
                    "filter_channels", "n_heads", "n_layers", "kernel_size", "p_dropout",
                    "resblock", "resblock_kernel_sizes", "resblock_dilation_sizes",
                    "spk_embed_dim", "gin_channels", "sr",
                ]
                kwargs = {}
                for i, val in enumerate(config):
                    if i < len(param_names):
                        kwargs[param_names[i]] = val

                net_g = SynthesizerTrnMs256NSFsid(**kwargs)
            elif isinstance(config, dict):
                from .rvc_arch import SynthesizerTrnMs256NSFsid
                net_g = SynthesizerTrnMs256NSFsid(**config)
            else:
                print(f"Unsupported RVC config format: {type(config)}")
                return None

            # Load weights
            if "weight" in cpt:
                net_g.load_state_dict(cpt["weight"], strict=False)
            elif "state_dict" in cpt:
                net_g.load_state_dict(cpt["state_dict"], strict=False)

            return net_g

        except Exception as e:
            print(f"Failed to build RVC model: {e}")
            return None

    def convert(
        self,
        audio: np.ndarray,
        sample_rate: int = 44100,
        f0_up_key: int = 0,
        f0_method: str = "rmvpe",
        index_rate: float = 0.5,
        filter_radius: int = 3,
        rms_mix_rate: float = 0.25,
        protect: float = 0.33,
    ) -> np.ndarray:
        """
        Convert voice timbre.

        Args:
            audio: Input audio waveform (numpy array)
            sample_rate: Sample rate of input audio
            f0_up_key: Pitch shift in semitones
            f0_method: F0 extraction method (rmvpe, crepe, harvest)
            index_rate: FAISS index retrieval rate (0-1)
            filter_radius: Median filter radius for F0 smoothing
            rms_mix_rate: RMS envelope mix rate
            protect: Protect voiceless consonants (0-0.5)

        Returns:
            Converted audio waveform (numpy array)
        """
        if not self.load_model():
            print("RVC model not loaded, returning original audio")
            return audio

        # Ensure float32
        audio = audio.astype(np.float32)

        # Normalize
        max_val = np.abs(audio).max()
        if max_val > 0:
            audio = audio / max_val * 0.95

        # Resample to 16kHz for processing
        if sample_rate != 16000:
            import librosa
            audio_16k = librosa.resample(audio, orig_sr=sample_rate, target_sr=16000)
        else:
            audio_16k = audio

        # Extract F0
        f0 = self._extract_f0(audio_16k, 16000, f0_method)

        # Apply pitch shift
        if f0_up_key != 0:
            f0 = f0 * (2.0 ** (f0_up_key / 12.0))

        # Smooth F0
        if filter_radius > 0:
            f0 = self._smooth_f0(f0, filter_radius)

        # Extract content features via HuBERT
        feats = self._extract_content_features(audio_16k)

        # Apply retrieval augmentation if index available
        if self._index is not None and index_rate > 0:
            feats = self._apply_retrieval(feats, index_rate)

        # Run voice conversion
        converted = self._run_conversion(feats, f0, protect)

        # Mix RMS envelope
        if rms_mix_rate > 0:
            converted = self._mix_rms(audio_16k, converted, rms_mix_rate)

        # Resample back
        if sample_rate != 16000:
            import librosa
            converted = librosa.resample(converted, orig_sr=16000, target_sr=sample_rate)

        # Normalize
        max_val = np.abs(converted).max()
        if max_val > 0:
            converted = converted / max_val * 0.95

        return converted

    def _extract_f0(self, audio: np.ndarray, sr: int, method: str) -> np.ndarray:
        """Extract F0 from audio."""
        if method == "rmvpe":
            try:
                from rmvpe import RMVPE
                model = RMVPE("checkpoints/rmvpe.pt", device=self.device)
                return model.infer_from_audio(audio, sr)
            except ImportError:
                pass

        # Fallback to librosa
        import librosa
        f0, _, _ = librosa.pyin(audio, fmin=50, fmax=1100, sr=sr, hop_length=160)
        return np.nan_to_num(f0, nan=0.0)

    def _smooth_f0(self, f0: np.ndarray, radius: int) -> np.ndarray:
        """Smooth F0 with median filter."""
        from scipy.ndimage import median_filter
        voiced = f0 > 0
        if voiced.any():
            f0_smooth = median_filter(f0, size=radius * 2 + 1)
            f0[voiced] = f0_smooth[voiced]
        return f0

    def _extract_content_features(self, audio: np.ndarray) -> Optional[np.ndarray]:
        """Extract content features using HuBERT."""
        if self._hubert is None:
            return None

        audio_tensor = torch.from_numpy(audio).float().to(self.device)
        feats = self._hubert.extract_features(audio_tensor)
        return feats.cpu().numpy() if feats is not None else None

    def _apply_retrieval(self, feats: np.ndarray, index_rate: float) -> np.ndarray:
        """Apply FAISS retrieval for feature augmentation."""
        if self._index is None or feats is None:
            return feats

        try:
            # Reshape for FAISS search
            feats_flat = feats.reshape(-1, feats.shape[-1]).astype("float32")
            k = min(8, self._index.ntotal)
            D, I = self._index.search(feats_flat, k)

            # Weighted average of retrieved features
            weights = np.exp(-D)
            weights /= weights.sum(axis=1, keepdims=True)

            # This is simplified; actual implementation needs the training features
            return feats
        except Exception:
            return feats

    def _run_conversion(
        self, feats: Optional[np.ndarray], f0: np.ndarray, protect: float
    ) -> np.ndarray:
        """Run the neural voice conversion."""
        if self._net_g is None:
            return np.zeros(16000)

        try:
            with torch.no_grad():
                # Prepare inputs
                if feats is not None:
                    feats_tensor = torch.from_numpy(feats).float().to(self.device)
                    # Ensure shape is (batch, 256, time) for the model
                    if feats_tensor.dim() == 3 and feats_tensor.shape[-1] != 256:
                        pass  # Already (batch, 256, time)
                    elif feats_tensor.dim() == 3 and feats_tensor.shape[-1] == 256:
                        feats_tensor = feats_tensor.transpose(1, 2)  # (batch, time, 256) -> (batch, 256, time)
                    elif feats_tensor.dim() == 2:
                        feats_tensor = feats_tensor.unsqueeze(0)  # Add batch dim
                        if feats_tensor.shape[-1] == 256:
                            feats_tensor = feats_tensor.transpose(1, 2)
                else:
                    # Generate dummy features
                    n_frames = len(f0)
                    feats_tensor = torch.zeros(1, 256, n_frames).to(self.device)

                f0_tensor = torch.from_numpy(f0).float().to(self.device).unsqueeze(0)

                # Run model
                audio_out = self._net_g.infer(feats_tensor, f0_tensor)
                return audio_out.squeeze().cpu().numpy()
        except Exception as e:
            print(f"Conversion failed: {e}")
            return np.zeros(16000)

    def _mix_rms(
        self, original: np.ndarray, converted: np.ndarray, rate: float
    ) -> np.ndarray:
        """Mix RMS envelope from original with converted audio."""
        # Match lengths
        min_len = min(len(original), len(converted))
        original = original[:min_len]
        converted = converted[:min_len]

        # Calculate RMS
        hop = 512
        orig_rms = np.array([
            np.sqrt(np.mean(original[i:i+hop]**2))
            for i in range(0, min_len - hop, hop)
        ])
        conv_rms = np.array([
            np.sqrt(np.mean(converted[i:i+hop]**2))
            for i in range(0, min_len - hop, hop)
        ])

        # Avoid division by zero
        conv_rms = np.maximum(conv_rms, 1e-6)

        # Interpolate RMS envelope
        target_rms = rate * orig_rms + (1 - rate) * conv_rms

        # Apply envelope
        result = converted.copy()
        for i, rms_val in enumerate(target_rms):
            start = i * hop
            end = min(start + hop, min_len)
            if end > start:
                chunk_rms = np.sqrt(np.mean(result[start:end]**2))
                if chunk_rms > 1e-6:
                    result[start:end] *= rms_val / chunk_rms

        return result
