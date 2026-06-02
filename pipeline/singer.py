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
        Fallback synthesis with harmonics, formants, and vibrato.
        Produces a more natural singing-like sound for demo/testing.
        """
        sample_rate = 44100
        audio_segments = []

        for word in words:
            duration = word.end - word.start
            n_samples = max(1, int(duration * sample_rate))

            if word.pitch > 0:
                signal = self._generate_tone(word.pitch, duration, n_samples, sample_rate)
            else:
                signal = np.zeros(n_samples)

            audio_segments.append(signal)

        if audio_segments:
            audio = np.concatenate(audio_segments)
        else:
            audio = np.zeros(sample_rate)

        # Apply global smoothing to reduce clicks between segments
        audio = self._smooth_transitions(audio, sample_rate)

        return SingingResult(
            audio=audio,
            sample_rate=sample_rate,
            duration=len(audio) / sample_rate,
        )

    def _generate_tone(
        self, midi_note: float, duration: float, n_samples: int, sr: int
    ) -> np.ndarray:
        """Generate a singing-like tone with harmonics, formants, and vibrato."""
        freq = 440.0 * (2.0 ** ((midi_note - 69) / 12.0))
        t = np.linspace(0, duration, n_samples, False)

        # Vibrato (slight pitch modulation)
        vibrato_rate = 5.0  # Hz
        vibrato_depth = 0.003  # slight detune
        vibrato = vibrato_depth * np.sin(2 * np.pi * vibrato_rate * t)

        # Fundamental + harmonics (additive synthesis)
        signal = np.zeros(n_samples)
        harmonics = [
            (1.0, 1.0),    # fundamental
            (2.0, 0.6),    # 2nd harmonic
            (3.0, 0.35),   # 3rd
            (4.0, 0.2),    # 4th
            (5.0, 0.12),   # 5th
            (6.0, 0.08),   # 6th
            (7.0, 0.05),   # 7th
        ]
        for harmonic_num, amplitude in harmonics:
            h_freq = freq * harmonic_num * (1.0 + vibrato * harmonic_num)
            signal += amplitude * np.sin(2 * np.pi * h_freq * t)

        # Formant filtering (vowel-like resonance)
        # Approximate formants for a neutral "ah" vowel
        formants = [
            (800, 80),    # F1: 800 Hz, bandwidth 80 Hz
            (1200, 100),  # F2: 1200 Hz, bandwidth 100 Hz
            (2500, 120),  # F3: 2500 Hz, bandwidth 120 Hz
        ]
        signal = self._apply_formants(signal, formants, sr)

        # ADSR envelope
        envelope = self._adsr_envelope(
            n_samples, sr,
            attack=0.06, decay=0.08, sustain_level=0.75, release=0.08,
        )
        signal *= envelope

        # Normalize per-word
        max_val = np.abs(signal).max()
        if max_val > 0:
            signal = signal / max_val * 0.7

        return signal

    def _apply_formants(
        self, signal: np.ndarray, formants: list, sr: int
    ) -> np.ndarray:
        """Apply formant filtering to shape the vowel sound."""
        from scipy.signal import butter, filtfilt

        result = np.zeros_like(signal)
        for center_freq, bandwidth in formants:
            # Bandpass filter around each formant
            low = max(20, center_freq - bandwidth) / (sr / 2)
            high = min(sr / 2 - 1, center_freq + bandwidth) / (sr / 2)
            low = min(low, 0.99)
            high = min(high, 0.99)
            if low < high:
                b, a = butter(2, [low, high], btype="band")
                result += filtfilt(b, a, signal)
            else:
                result += signal * 0.1
        return result / max(len(formants), 1)

    def _adsr_envelope(
        self,
        n_samples: int,
        sr: int,
        attack: float = 0.05,
        decay: float = 0.05,
        sustain_level: float = 0.7,
        release: float = 0.05,
    ) -> np.ndarray:
        """Generate ADSR envelope."""
        env = np.zeros(n_samples)

        a_samples = min(int(attack * sr), n_samples // 4)
        d_samples = min(int(decay * sr), n_samples // 4)
        r_samples = min(int(release * sr), n_samples // 4)
        s_samples = max(0, n_samples - a_samples - d_samples - r_samples)

        idx = 0
        # Attack
        env[idx : idx + a_samples] = np.linspace(0, 1, a_samples)
        idx += a_samples
        # Decay
        env[idx : idx + d_samples] = np.linspace(1, sustain_level, d_samples)
        idx += d_samples
        # Sustain
        env[idx : idx + s_samples] = sustain_level
        idx += s_samples
        # Release
        env[idx : idx + r_samples] = np.linspace(sustain_level, 0, r_samples)

        return env

    def _smooth_transitions(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """Smooth clicks at word boundaries with crossfade."""
        # Apply a gentle low-pass filter to reduce harshness
        from scipy.signal import butter, filtfilt

        cutoff = 5000 / (sr / 2)
        cutoff = min(cutoff, 0.99)
        b, a = butter(3, cutoff, btype="low")
        smoothed = filtfilt(b, a, audio)

        # Blend original and smoothed (keep some brightness)
        return 0.7 * smoothed + 0.3 * audio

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
