"""
Lyrics Replacer - End-to-end pipeline for replacing lyrics.

Orchestrates: separation → melody extraction → alignment → synthesis → conversion → mixing

Uses lazy loading: modules are only initialized when first needed.
This saves memory and startup time, especially when not all features are used.
"""

import os
import yaml
import numpy as np
from pathlib import Path
from dataclasses import dataclass
from typing import Optional, Callable

from .device import resolve_device


@dataclass
class ReplacerConfig:
    """Configuration for lyrics replacement."""
    # Separation
    separation_model: str = "htdemucs"
    device: str = "auto"

    # Melody
    melody_method: str = "rmvpe"

    # Alignment
    whisper_model: str = "large-v2"
    language: str = "zh"

    # Singer
    diffsinger_model: str = "checkpoints/diffsinger"
    vocoder: str = "nsf_hifigan"
    speed: float = 1.0

    # Voice conversion
    rvc_model: str = ""
    rvc_index: str = ""
    f0_up_key: int = 0
    index_rate: float = 0.5

    # Mixing
    vocal_volume: float = 1.0
    instrumental_volume: float = 1.0
    output_format: str = "wav"


@dataclass
class ReplacerResult:
    """Result of lyrics replacement."""
    output_path: str
    vocal_path: str
    instrumental_path: str
    duration: float
    steps_completed: list[str]


class LyricsReplacer:
    """
    End-to-end lyrics replacement pipeline.

    Uses lazy loading: modules are only created when first accessed.
    This avoids loading heavy ML models (Demucs, WhisperX, DiffSinger)
    until they're actually needed.
    """

    def __init__(self, config: Optional[ReplacerConfig] = None):
        if config is None:
            config = ReplacerConfig()
        self.config = config
        self._device = resolve_device(config.device)

        # Lazy-loaded modules (initialized on first use)
        self._separator = None
        self._melody_extractor = None
        self._lyrics_aligner = None
        self._singer = None
        self._voice_converter = None
        self._mixer = None

    @property
    def separator(self):
        if self._separator is None:
            from .vocal_separator import VocalSeparator
            self._separator = VocalSeparator(
                model_name=self.config.separation_model,
                device=self._device,
            )
        return self._separator

    @property
    def melody_extractor(self):
        if self._melody_extractor is None:
            from .melody_extractor import MelodyExtractor
            self._melody_extractor = MelodyExtractor(
                method=self.config.melody_method,
                device=self._device,
            )
        return self._melody_extractor

    @property
    def lyrics_aligner(self):
        if self._lyrics_aligner is None:
            from .lyrics_aligner import LyricsAligner
            self._lyrics_aligner = LyricsAligner(
                whisper_model=self.config.whisper_model,
                language=self.config.language,
                device=self._device,
            )
        return self._lyrics_aligner

    @property
    def singer(self):
        if self._singer is None:
            from .singer import Singer
            self._singer = Singer(
                model_path=self.config.diffsinger_model,
                vocoder=self.config.vocoder,
                device=self._device,
                speed=self.config.speed,
            )
        return self._singer

    @property
    def voice_converter(self):
        if self._voice_converter is None:
            from .voice_converter import VoiceConverter
            self._voice_converter = VoiceConverter(
                model_path=self.config.rvc_model,
                index_path=self.config.rvc_index,
                f0_up_key=self.config.f0_up_key,
                index_rate=self.config.index_rate,
                device=self._device,
            )
        return self._voice_converter

    @property
    def mixer(self):
        if self._mixer is None:
            from .mixer import Mixer
            self._mixer = Mixer(
                vocal_volume=self.config.vocal_volume,
                instrumental_volume=self.config.instrumental_volume,
                output_format=self.config.output_format,
            )
        return self._mixer

    @classmethod
    def from_config_file(cls, config_path: str) -> "LyricsReplacer":
        """Create LyricsReplacer from a YAML config file."""
        with open(config_path, "r") as f:
            data = yaml.safe_load(f)

        config = ReplacerConfig(
            separation_model=data.get("separation", {}).get("model", "htdemucs"),
            device=data.get("separation", {}).get("device", "auto"),
            melody_method=data.get("melody", {}).get("method", "rmvpe"),
            whisper_model=data.get("alignment", {}).get("whisper_model", "large-v2"),
            language=data.get("alignment", {}).get("language", "zh"),
            diffsinger_model=data.get("singer", {}).get("model_path", "checkpoints/diffsinger"),
            vocoder=data.get("singer", {}).get("vocoder", "nsf_hifigan"),
            speed=data.get("singer", {}).get("speed", 1.0),
            rvc_model=data.get("voice_conversion", {}).get("model_path", ""),
            rvc_index=data.get("voice_conversion", {}).get("index_path", ""),
            f0_up_key=data.get("voice_conversion", {}).get("f0_up_key", 0),
            index_rate=data.get("voice_conversion", {}).get("index_rate", 0.5),
            vocal_volume=data.get("mixing", {}).get("vocal_volume", 1.0),
            instrumental_volume=data.get("mixing", {}).get("instrumental_volume", 1.0),
            output_format=data.get("mixing", {}).get("output_format", "wav"),
        )
        return cls(config)

    def replace_lyrics(
        self,
        input_path: str,
        new_lyrics: str,
        output_dir: Optional[str] = None,
        progress_callback: Optional[Callable[[str, float], None]] = None,
    ) -> ReplacerResult:
        """
        Replace lyrics in a song.

        Args:
            input_path: Path to input audio file
            new_lyrics: New lyrics text
            output_dir: Output directory (default: ./output)
            progress_callback: Callback for progress updates (step_name, progress_0_to_1)

        Returns:
            ReplacerResult with output paths and metadata
        """
        steps = []

        if output_dir is None:
            output_dir = "output"
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        def report(step: str, progress: float):
            if progress_callback:
                progress_callback(step, progress)

        # Step 1: Vocal separation
        report("分离人声中...", 0.1)
        sep_result = self.separator.separate(input_path, str(output_dir))
        steps.append("separation")
        report("人声分离完成", 0.2)

        # Step 2: Melody extraction
        report("提取旋律中...", 0.3)
        melody = self.melody_extractor.extract(sep_result.vocal_path)
        steps.append("melody_extraction")
        report("旋律提取完成", 0.4)

        # Step 3: Lyrics alignment
        report("对齐歌词中...", 0.5)
        aligned = self.lyrics_aligner.transcribe_and_align(
            sep_result.vocal_path,
            new_lyrics,
            melody.f0,
            melody.times,
        )
        steps.append("lyrics_alignment")
        report("歌词对齐完成", 0.6)

        # Step 4: Singing synthesis
        report("合成新歌声中...", 0.7)
        singing = self.singer.synthesize(aligned.new_words, self.config.language)
        steps.append("singing_synthesis")
        report("歌声合成完成", 0.75)

        # Step 5: Voice conversion (optional, if RVC model provided)
        if self.config.rvc_model:
            report("音色转换中...", 0.8)
            converted = self.voice_converter.convert(singing.audio, singing.sample_rate)
            new_vocal = converted.audio
            new_vocal_sr = converted.sample_rate
            steps.append("voice_conversion")
            report("音色转换完成", 0.85)
        else:
            new_vocal = singing.audio
            new_vocal_sr = singing.sample_rate

        # Save new vocal
        import soundfile as sf
        vocal_out = output_dir / "new_vocal.wav"
        sf.write(str(vocal_out), new_vocal, new_vocal_sr)

        # Step 6: Mixing
        report("混音中...", 0.9)
        stem = Path(input_path).stem
        output_path = output_dir / f"{stem}_new_lyrics.{self.config.output_format}"

        mix_result = self.mixer.mix(
            vocal_audio=new_vocal,
            instrumental_path=sep_result.instrumental_path,
            output_path=str(output_path),
        )
        steps.append("mixing")
        report("完成!", 1.0)

        return ReplacerResult(
            output_path=mix_result.output_path,
            vocal_path=str(vocal_out),
            instrumental_path=sep_result.instrumental_path,
            duration=mix_result.duration,
            steps_completed=steps,
        )
