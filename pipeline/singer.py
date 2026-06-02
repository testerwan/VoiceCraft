"""
Singer - Synthesize new singing voice using DiffSinger.

Input: aligned lyrics (with timing and pitch)
Output: synthesized vocal audio
"""

import numpy as np
import torch
from pathlib import Path
from dataclasses import dataclass
from typing import Optional

from .lyrics_aligner import WordTiming


@dataclass
class SingingResult:
    audio: np.ndarray       # Synthesized audio waveform
    sample_rate: int        # Sample rate
    duration: float         # Duration in seconds


class Singer:
    """Synthesize singing voice using DiffSinger."""

    def __init__(
        self,
        model_path: str = "checkpoints/diffsinger/model.pth",
        vocoder: str = "nsf_hifigan",
        device: str = "cuda",
        speed: float = 1.0,
    ):
        self.model_path = model_path
        self.vocoder = vocoder
        self.device = device if torch.cuda.is_available() else "cpu"
        self.speed = speed
        self._model = None
        self._vocoder_model = None

    def _load_model(self):
        """Load DiffSinger model and vocoder."""
        if self._model is not None:
            return

        import sys
        sys.path.insert(0, str(Path(__file__).parent.parent / "diffsinger"))

        try:
            from diffsinger.infer import DiffSingerInference

            self._model = DiffSingerInference(
                model_path=self.model_path,
                device=self.device,
            )

            # Load vocoder
            if self.vocoder == "nsf_hifigan":
                from diffsinger.vocoder import NSFHiFiGAN
                self._vocoder_model = NSFHiFiGAN(device=self.device)

        except ImportError:
            print("DiffSinger not available. Using fallback synthesis.")
            self._model = None

    def synthesize(
        self,
        words: list[WordTiming],
        language: str = "zh",
    ) -> SingingResult:
        """
        Synthesize singing from aligned lyrics.

        Args:
            words: List of WordTiming with text, timing, and pitch
            language: Language code for phoneme conversion

        Returns:
            SingingResult with synthesized audio
        """
        self._load_model()

        if self._model is not None:
            return self._synthesize_diffsinger(words, language)
        else:
            return self._synthesize_fallback(words)

    def _synthesize_diffsinger(self, words: list[WordTiming], language: str) -> SingingResult:
        """Synthesize using DiffSinger model."""
        # Prepare input for DiffSinger
        phonemes = []
        durations = []
        pitches = []

        for word in words:
            # Convert text to phonemes
            ph = self._text_to_phoneme(word.word, language)
            phonemes.extend(ph)

            # Duration in frames (DiffSinger uses ~50 frames/sec)
            dur_frames = max(1, int((word.end - word.start) * 50 / self.speed))
            # Distribute frames across phonemes
            frames_per_ph = max(1, dur_frames // len(ph))
            durations.extend([frames_per_ph] * len(ph))

            # Pitch (MIDI note number)
            pitches.extend([word.pitch] * len(ph))

        # Run DiffSinger inference
        result = self._model.infer(
            phonemes=phonemes,
            durations=durations,
            pitches=pitches,
        )

        # Convert mel to audio using vocoder
        if self._vocoder_model is not None:
            audio = self._vocoder_model(result["mel"])
        else:
            audio = result.get("audio", np.zeros(44100))

        return SingingResult(
            audio=audio,
            sample_rate=44100,
            duration=len(audio) / 44100,
        )

    def _synthesize_fallback(self, words: list[WordTiming]) -> SingingResult:
        """
        Fallback synthesis using basic sine wave with pitch.
        For demo/testing when DiffSinger is not available.
        """
        sample_rate = 44100
        total_samples = 0
        audio_segments = []

        for word in words:
            duration = word.end - word.start
            n_samples = int(duration * sample_rate)

            # Generate sine wave at the target pitch
            if word.pitch > 0:
                freq = 440.0 * (2.0 ** ((word.pitch - 69) / 12.0))
                t = np.linspace(0, duration, n_samples, False)
                # Simple sine with envelope
                envelope = np.ones(n_samples)
                # Attack
                attack = min(int(0.05 * sample_rate), n_samples // 4)
                envelope[:attack] = np.linspace(0, 1, attack)
                # Release
                release = min(int(0.05 * sample_rate), n_samples // 4)
                envelope[-release:] = np.linspace(1, 0, release)

                signal = 0.3 * np.sin(2 * np.pi * freq * t) * envelope
            else:
                signal = np.zeros(n_samples)

            audio_segments.append(signal)
            total_samples += n_samples

        if audio_segments:
            audio = np.concatenate(audio_segments)
        else:
            audio = np.zeros(sample_rate)

        return SingingResult(
            audio=audio,
            sample_rate=sample_rate,
            duration=len(audio) / sample_rate,
        )

    def _text_to_phoneme(self, text: str, language: str) -> list[str]:
        """Convert text to phoneme sequence."""
        try:
            import g2p_en
            g2p = g2p_en.G2p()
            return g2p(text)
        except ImportError:
            pass

        # Fallback: use characters as phonemes
        # For Chinese, each character is roughly a phoneme unit
        return list(text)
