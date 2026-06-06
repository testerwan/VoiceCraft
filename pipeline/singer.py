"""
Singer - Synthesize new singing voice using DiffSinger.

Input: aligned lyrics (with timing and pitch)
Output: synthesized vocal audio

DiffSinger integration:
1. Creates a .ds JSON file with phonemes, notes, and F0 data
2. Calls DiffSinger's inference script via subprocess
3. Falls back to harmonic synthesis for testing

Install DiffSinger:
    git clone https://github.com/openvpi/DiffSinger.git
    pip install -r DiffSinger/requirements.txt
"""

import os
import json
import subprocess
import tempfile
import numpy as np
import torch
from pathlib import Path
from dataclasses import dataclass
from typing import Optional

from .lyrics_aligner import WordTiming
from .device import resolve_device


@dataclass
class SingingResult:
    audio: np.ndarray       # Synthesized audio waveform
    sample_rate: int        # Sample rate
    duration: float         # Duration in seconds


# MIDI note name mapping
MIDI_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']


def midi_to_name(midi_note: int) -> str:
    """Convert MIDI note number to name (e.g., 60 -> 'C4')."""
    if midi_note <= 0:
        return "rest"
    octave = (midi_note // 12) - 1
    name = MIDI_NAMES[midi_note % 12]
    return f"{name}{octave}"


def _chinese_to_phonemes(text: str) -> list[str]:
    """Convert Chinese text to phoneme sequence using pypinyin.

    Looks up each pinyin syllable in the DiffSinger dictionary to get
    the correct phoneme sequence (e.g., 'ni' -> ['n', 'i']).
    """
    try:
        from pypinyin import pinyin, Style

        # Load DiffSinger dictionary for phoneme lookup
        dict_path = _find_diffsinger_dictionary()
        pinyin_to_phonemes = {}
        if dict_path:
            with open(dict_path, 'r', encoding='utf8') as f:
                for line in f:
                    parts = line.strip().split('\t')
                    if len(parts) >= 2:
                        pinyin_to_phonemes[parts[0]] = parts[1].split()

        py = pinyin(text, style=Style.NORMAL, errors="ignore")
        phonemes = []
        for p in py:
            if p and p[0]:
                pinyin_syllable = p[0]
                if pinyin_syllable in pinyin_to_phonemes:
                    phonemes.extend(pinyin_to_phonemes[pinyin_syllable])
                else:
                    # Fallback: use the pinyin as-is
                    phonemes.append(pinyin_syllable)
        return phonemes if phonemes else list(text)
    except ImportError:
        return [c for c in text if c.strip()]


def _find_diffsinger_dictionary() -> Optional[str]:
    """Find the DiffSinger dictionary file."""
    candidates = [
        "DiffSinger/checkpoints/diffsinger/dictionary.txt",
        "DiffSinger/dictionaries/opencpop-extension.txt",
    ]
    for path in candidates:
        if Path(path).exists():
            return path
    return None


def _english_to_phonemes(text: str) -> list[str]:
    """Convert English text to phoneme sequence."""
    try:
        import g2p_en
        g2p = g2p_en.G2p()
        return g2p(text)
    except ImportError:
        pass
    return text.lower().split()


class Singer:
    """Synthesize singing voice using DiffSinger."""

    DIFFSINGER_SEARCH_PATHS = [
        "DiffSinger",
        "deps/DiffSinger",
        "../DiffSinger",
        os.path.expanduser("~/DiffSinger"),
    ]

    def __init__(
        self,
        model_path: str = "checkpoints/diffsinger",
        vocoder: str = "nsf_hifigan",
        device: str = "cuda",
        speed: float = 1.0,
    ):
        self.model_path = Path(model_path)
        self.vocoder = vocoder
        self.device = resolve_device(device)
        self.speed = speed
        self._diffsinger_dir = None
        self._loaded = False
        self._use_subprocess = False

    def _find_diffsinger(self) -> Optional[Path]:
        """Find DiffSinger installation directory."""
        if self._diffsinger_dir is not None:
            return self._diffsinger_dir

        for search_path in self.DIFFSINGER_SEARCH_PATHS:
            ds_dir = Path(search_path)
            if ds_dir.exists() and (ds_dir / "scripts" / "infer.py").exists():
                self._diffsinger_dir = ds_dir
                return ds_dir

        return None

    def _load_model(self):
        """Check if DiffSinger is available."""
        if self._loaded:
            return
        self._loaded = True

        ds_dir = self._find_diffsinger()
        if ds_dir is None:
            print("DiffSinger not found. Using fallback synthesis.")
            print("  Install: git clone https://github.com/openvpi/DiffSinger.git")
            return

        # Check for model checkpoints
        variance_ckpt = self._find_checkpoint("variance", "51000")
        acoustic_ckpt = self._find_checkpoint("acoustic", "49000")

        if not variance_ckpt and not acoustic_ckpt:
            print(f"DiffSinger checkpoints not found in {self.model_path}")
            print("  Expected: model_ckpt_steps_51000.ckpt and/or model_ckpt_steps_49000.ckpt")
            return

        self._use_subprocess = True
        print(f"DiffSinger found at {ds_dir}")
        if variance_ckpt:
            print(f"  Variance model: {variance_ckpt}")
        if acoustic_ckpt:
            print(f"  Acoustic model: {acoustic_ckpt}")

    def _find_checkpoint(self, model_type: str, default_step: str) -> Optional[Path]:
        """Find a DiffSinger checkpoint file."""
        for suffix in [f"model_ckpt_steps_{default_step}.ckpt", f"{model_type}.ckpt"]:
            path = self.model_path / suffix
            if path.exists():
                return path

        ckpts = list(self.model_path.glob("*.ckpt"))
        if ckpts:
            for ckpt in ckpts:
                if model_type in ckpt.name:
                    return ckpt
            return ckpts[0]
        return None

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

        if self._use_subprocess:
            return self._synthesize_diffsinger(words, language)
        else:
            return self._synthesize_fallback(words)

    def _synthesize_diffsinger(self, words: list[WordTiming], language: str) -> SingingResult:
        """Synthesize using DiffSinger via subprocess."""
        if not words:
            return SingingResult(audio=np.zeros(44100), sample_rate=44100, duration=1.0)

        try:
            # Determine which model to use - acoustic model for synthesis
            acoustic_ckpt = self._find_checkpoint("acoustic", "49000")

            # Find checkpoint step number for acoustic model
            ckpt_steps = None
            if acoustic_ckpt:
                import re
                match = re.search(r'steps_(\d+)', acoustic_ckpt.name)
                if match:
                    ckpt_steps = match.group(1)

            # Build command
            ds_dir = self._find_diffsinger().resolve()
            infer_script = ds_dir / "scripts" / "infer.py"

            # Use TemporaryDirectory for automatic cleanup
            with tempfile.TemporaryDirectory(prefix="voicecraft_ds_") as out_dir:
                # Create .ds file in temp dir
                ds_data = self._build_ds_file(words, language)
                ds_file = os.path.join(out_dir, "input.ds")
                with open(ds_file, 'w', encoding='utf-8') as f:
                    json.dump(ds_data, f, ensure_ascii=False, indent=2)

                # Use the same Python executable as the current process
                import sys
                cmd = [
                    sys.executable,
                    str(infer_script),
                    "acoustic",
                    str(Path(ds_file).resolve()),
                    "--exp", str(self.model_path.name),
                    "--out", str(Path(out_dir).resolve()),
                ]
                if ckpt_steps:
                    cmd.extend(["--ckpt", ckpt_steps])

                print(f"Running DiffSinger inference...")
                result = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=300,
                    cwd=str(ds_dir),
                )

                if result.returncode != 0:
                    print(f"DiffSinger failed: {result.stderr[:500]}")
                    return self._synthesize_fallback(words)

                # Find output audio file
                out_files = list(Path(out_dir).glob("*.wav"))
                if not out_files:
                    print("No output file generated by DiffSinger")
                    return self._synthesize_fallback(words)

                # Load output audio
                import soundfile as sf
                audio, sr = sf.read(str(out_files[0]))

            if audio.ndim > 1:
                audio = audio.mean(axis=1)  # Convert to mono

            return SingingResult(
                audio=audio,
                sample_rate=sr,
                duration=len(audio) / sr,
            )

        except subprocess.TimeoutExpired:
            print("DiffSinger inference timed out")
            return self._synthesize_fallback(words)
        except Exception as e:
            print(f"DiffSinger inference failed: {e}")
            return self._synthesize_fallback(words)

    def _build_ds_file(self, words: list[WordTiming], language: str) -> list[dict]:
        """Build a .ds JSON file from WordTiming data."""
        if not words:
            return [{}]

        # Build phoneme sequence
        ph_seq_parts = []
        ph_dur_parts = []
        ph_num_parts = []
        note_seq_parts = []
        note_dur_parts = []
        note_slur_parts = []

        # Add initial rest
        if words[0].start > 0:
            ph_seq_parts.append("AP")
            ph_dur_parts.append(str(round(words[0].start, 4)))
            ph_num_parts.append("1")
            note_seq_parts.append("rest")
            note_dur_parts.append(str(round(words[0].start, 4)))
            note_slur_parts.append("0")

        for i, word in enumerate(words):
            # Convert text to phonemes
            if language == "zh":
                phs = _chinese_to_phonemes(word.word)
            elif language == "en":
                phs = _english_to_phonemes(word.word)
            else:
                phs = _chinese_to_phonemes(word.word)

            if not phs:
                phs = [word.word]

            # Duration per phoneme
            dur_sec = (word.end - word.start) / self.speed
            dur_per_ph = dur_sec / len(phs)

            for ph in phs:
                ph_seq_parts.append(ph)
                ph_dur_parts.append(str(round(dur_per_ph, 4)))

            ph_num_parts.append(str(len(phs)))

            # Note
            if word.pitch > 0:
                note_name = midi_to_name(int(round(word.pitch)))
            else:
                note_name = "rest"

            note_seq_parts.append(note_name)
            note_dur_parts.append(str(round(dur_sec, 4)))
            note_slur_parts.append("0")

            # Add SP (separator) between words if there's a gap
            if i < len(words) - 1:
                gap = words[i + 1].start - word.end
                if gap > 0.05:
                    ph_seq_parts.append("SP")
                    ph_dur_parts.append(str(round(gap, 4)))
                    ph_num_parts.append("1")
                    note_seq_parts.append("rest")
                    note_dur_parts.append(str(round(gap, 4)))
                    note_slur_parts.append("0")

        # Generate F0 sequence from note pitches
        total_dur = words[-1].end - words[0].start + 0.1
        f0_timestep = 0.005
        n_frames = int(total_dur / f0_timestep)
        f0_seq = []

        for frame_idx in range(n_frames):
            t = frame_idx * f0_timestep + words[0].start
            # Find which word this frame belongs to
            f0_val = 0.0
            for word in words:
                if word.start <= t <= word.end and word.pitch > 0:
                    f0_val = 440.0 * (2.0 ** ((word.pitch - 69) / 12.0))
                    break
            f0_seq.append(str(round(f0_val, 1)))

        # Build the .ds segment
        segment = {
            "offset": round(words[0].start, 4),
            "text": " ".join([w.word for w in words]),
            "ph_seq": " ".join(ph_seq_parts),
            "ph_dur": " ".join(ph_dur_parts),
            "ph_num": " ".join(ph_num_parts),
            "note_seq": " ".join(note_seq_parts),
            "note_dur": " ".join(note_dur_parts),
            "note_slur": " ".join(note_slur_parts),
            "f0_seq": " ".join(f0_seq),
            "f0_timestep": str(f0_timestep),
        }

        return [segment]

    def _synthesize_fallback(self, words: list[WordTiming]) -> SingingResult:
        """Fallback synthesis with harmonics, formants, and vibrato."""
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

        vibrato_rate = 5.0
        vibrato_depth = 0.003
        vibrato = vibrato_depth * np.sin(2 * np.pi * vibrato_rate * t)

        signal = np.zeros(n_samples)
        harmonics = [
            (1.0, 1.0), (2.0, 0.6), (3.0, 0.35),
            (4.0, 0.2), (5.0, 0.12), (6.0, 0.08), (7.0, 0.05),
        ]
        for harmonic_num, amplitude in harmonics:
            h_freq = freq * harmonic_num * (1.0 + vibrato * harmonic_num)
            signal += amplitude * np.sin(2 * np.pi * h_freq * t)

        formants = [(800, 80), (1200, 100), (2500, 120)]
        signal = self._apply_formants(signal, formants, sr)

        envelope = self._adsr_envelope(
            n_samples, sr, attack=0.06, decay=0.08, sustain_level=0.75, release=0.08,
        )
        signal *= envelope

        max_val = np.abs(signal).max()
        if max_val > 0:
            signal = signal / max_val * 0.7

        return signal

    def _apply_formants(self, signal: np.ndarray, formants: list, sr: int) -> np.ndarray:
        """Apply formant filtering."""
        from scipy.signal import butter, filtfilt

        result = np.zeros_like(signal)
        for center_freq, bandwidth in formants:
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
        self, n_samples: int, sr: int,
        attack: float = 0.05, decay: float = 0.05,
        sustain_level: float = 0.7, release: float = 0.05,
    ) -> np.ndarray:
        """Generate ADSR envelope."""
        env = np.zeros(n_samples)
        a_samples = min(int(attack * sr), n_samples // 4)
        d_samples = min(int(decay * sr), n_samples // 4)
        r_samples = min(int(release * sr), n_samples // 4)
        s_samples = max(0, n_samples - a_samples - d_samples - r_samples)

        idx = 0
        env[idx:idx + a_samples] = np.linspace(0, 1, a_samples)
        idx += a_samples
        env[idx:idx + d_samples] = np.linspace(1, sustain_level, d_samples)
        idx += d_samples
        env[idx:idx + s_samples] = sustain_level
        idx += s_samples
        env[idx:idx + r_samples] = np.linspace(sustain_level, 0, r_samples)
        return env

    def _smooth_transitions(self, audio: np.ndarray, sr: int) -> np.ndarray:
        """Smooth clicks at word boundaries."""
        from scipy.signal import butter, filtfilt
        cutoff = 5000 / (sr / 2)
        cutoff = min(cutoff, 0.99)
        b, a = butter(3, cutoff, btype="low")
        smoothed = filtfilt(b, a, audio)
        return 0.7 * smoothed + 0.3 * audio
