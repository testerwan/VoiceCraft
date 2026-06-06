"""
Lyrics Aligner - Transcribe original lyrics and align with new lyrics.

Uses WhisperX for transcription + word-level alignment.
Maps new lyrics to original melody timing.
"""

import numpy as np
import torch
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class WordTiming:
    """Timing for a single word/character."""
    word: str
    start: float    # Start time in seconds
    end: float      # End time in seconds
    pitch: float    # MIDI note number (from melody)


@dataclass
class AlignedLyrics:
    """Lyrics aligned with melody timing."""
    original_words: list[WordTiming]   # Original lyrics with timing
    new_words: list[WordTiming]        # New lyrics mapped to timing
    duration: float                     # Total duration in seconds


class LyricsAligner:
    """Align lyrics with melody timing."""

    def __init__(
        self,
        whisper_model: str = "large-v2",
        language: str = "zh",
        device: str = "cuda",
    ):
        self.whisper_model = whisper_model
        self.language = language
        self.device = device if torch.cuda.is_available() else "cpu"

    def transcribe_and_align(
        self,
        audio_path: str,
        new_lyrics: str,
        melody_f0: np.ndarray,
        melody_times: np.ndarray,
    ) -> AlignedLyrics:
        """
        Transcribe original lyrics and align new lyrics to melody timing.

        Args:
            audio_path: Path to vocal audio
            new_lyrics: New lyrics text to replace
            melody_f0: F0 values from melody extraction
            melody_times: Time values for each F0 frame

        Returns:
            AlignedLyrics with timing for both original and new lyrics
        """
        import whisperx

        # Step 1: Transcribe original lyrics
        original_words = self._transcribe(audio_path)

        # Step 2: Map F0 to original word timings
        self._assign_pitch(original_words, melody_f0, melody_times)

        # Step 3: Align new lyrics to original timing
        new_words = self._align_new_lyrics(new_lyrics, original_words, melody_f0, melody_times)

        duration = melody_times[-1] if len(melody_times) > 0 else 0.0

        return AlignedLyrics(
            original_words=original_words,
            new_words=new_words,
            duration=duration,
        )

    def _transcribe(self, audio_path: str) -> list[WordTiming]:
        """Transcribe audio using WhisperX with word-level alignment."""
        try:
            import whisperx
        except ImportError:
            print("WhisperX not installed. Using fallback timing estimation.")
            print("  Install with: pip install whisperx")
            return self._transcribe_fallback(audio_path)

        # Load model
        model = whisperx.load_model(
            self.whisper_model,
            self.device,
            language=self.language,
        )

        # Transcribe
        audio = whisperx.load_audio(audio_path)
        result = model.transcribe(audio, batch_size=16, language=self.language)

        # Load alignment model
        model_a, metadata = whisperx.load_align_model(
            language_code=self.language,
            device=self.device,
        )

        # Align for word-level timestamps
        aligned = whisperx.align(
            result["segments"],
            model_a,
            metadata,
            audio,
            self.device,
        )

        # Extract word timings
        words = []
        for segment in aligned.get("segments", []):
            for word_info in segment.get("words", []):
                if "start" in word_info and "end" in word_info:
                    words.append(WordTiming(
                        word=word_info["word"].strip(),
                        start=word_info["start"],
                        end=word_info["end"],
                        pitch=0.0,  # Will be assigned later
                    ))

        return words

    def _transcribe_fallback(self, audio_path: str) -> list[WordTiming]:
        """
        Fallback transcription when WhisperX is not available.
        Uses simple audio duration estimation for timing.
        """
        import librosa

        # Get audio duration
        y, sr = librosa.load(audio_path, sr=None)
        duration = len(y) / sr

        # Try basic whisper for transcription
        try:
            import whisper
            model = whisper.load_model("base")
            result = model.transcribe(audio_path, language=self.language)
            text = result.get("text", "")
        except ImportError:
            print("  Neither WhisperX nor Whisper available. Using text-only mode.")
            return []

        # Split text into words/characters
        if self.language == "zh":
            chars = [c for c in text if c.strip() and c not in "，。！？、；：""''（）\n"]
        else:
            chars = text.strip().split()

        if not chars:
            return []

        # Distribute evenly across audio duration
        char_duration = duration / len(chars)
        words = []
        for i, char in enumerate(chars):
            start = i * char_duration
            end = (i + 1) * char_duration
            words.append(WordTiming(
                word=char,
                start=start,
                end=end,
                pitch=0.0,
            ))

        return words

    def _assign_pitch(
        self,
        words: list[WordTiming],
        f0: np.ndarray,
        times: np.ndarray,
    ):
        """Assign average pitch to each word based on timing."""
        for word in words:
            # Find F0 frames within this word's time range
            mask = (times >= word.start) & (times <= word.end)
            if mask.any():
                word_f0 = f0[mask]
                # Average of voiced frames only
                voiced = word_f0[word_f0 > 0]
                if len(voiced) > 0:
                    avg_hz = np.mean(voiced)
                    # Convert to MIDI note
                    word.pitch = 12 * np.log2(avg_hz / 440.0) + 69

    def _align_new_lyrics(
        self,
        new_lyrics: str,
        original_words: list[WordTiming],
        f0: np.ndarray,
        times: np.ndarray,
    ) -> list[WordTiming]:
        """
        Align new lyrics to original timing.

        Strategy: distribute new characters/words across the same time span,
        preserving the rhythm pattern of the original.
        """
        # Clean and split new lyrics
        new_chars = self._split_lyrics(new_lyrics)

        if not original_words or not new_chars:
            return []

        # Calculate total duration from original words
        total_start = original_words[0].start
        total_end = original_words[-1].end
        total_duration = total_end - total_start

        # Calculate character durations based on original rhythm
        # Each original word's duration proportion maps to new characters
        orig_durations = [w.end - w.start for w in original_words]
        total_orig_duration = sum(orig_durations)

        # Distribute new characters across the same time span
        # Simple approach: equal distribution with rhythm weighting
        n_new = len(new_chars)
        n_orig = len(original_words)

        # Calculate time per new character
        if n_new <= n_orig:
            # Fewer new chars: each gets more time
            char_duration = total_duration / n_new
            new_words = []
            for i, char in enumerate(new_chars):
                start = total_start + i * char_duration
                end = start + char_duration
                # Find pitch at this time
                pitch = self._get_pitch_at_time(f0, times, (start + end) / 2)
                new_words.append(WordTiming(
                    word=char,
                    start=start,
                    end=end,
                    pitch=pitch,
                ))
        else:
            # More new chars: compress to fit
            # Use original rhythm as template
            new_words = []
            time_cursor = total_start
            orig_idx = 0

            for i, char in enumerate(new_chars):
                # Map to original rhythm
                if orig_idx < n_orig:
                    orig_duration = orig_durations[orig_idx]
                    orig_idx += 1
                else:
                    orig_duration = total_orig_duration / n_orig

                # Scale duration based on character count ratio
                char_duration = orig_duration * n_orig / n_new
                start = time_cursor
                end = start + char_duration

                # Clamp to total duration
                if end > total_end:
                    end = total_end

                pitch = self._get_pitch_at_time(f0, times, (start + end) / 2)
                new_words.append(WordTiming(
                    word=char,
                    start=start,
                    end=end,
                    pitch=pitch,
                ))
                time_cursor = end

        return new_words

    def _split_lyrics(self, lyrics: str) -> list[str]:
        """Split lyrics into characters/words for synthesis."""
        # For Chinese: split by character
        # For English: split by word
        chars = []
        for char in lyrics.strip():
            if char.strip() and char not in "，。！？、；：""''（）\n":
                chars.append(char)
        return chars

    def _get_pitch_at_time(self, f0: np.ndarray, times: np.ndarray, t: float) -> float:
        """Get the F0 (as MIDI note) at a specific time."""
        if len(times) == 0 or len(f0) == 0:
            return 60.0  # Default to C4

        # Find nearest frame
        idx = np.argmin(np.abs(times - t))
        f0_val = f0[idx]

        if f0_val > 0:
            return 12 * np.log2(f0_val / 440.0) + 69
        return 60.0  # Default to C4 if unvoiced
