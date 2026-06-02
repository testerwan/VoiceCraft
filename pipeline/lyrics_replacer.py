"""
Lyrics Replacer - End-to-end pipeline for replacing lyrics.

Orchestrates: separation → melody extraction → alignment → synthesis → conversion → mixing
"""

import os
import yaml
import numpy as np
from pathlib import Path
from dataclasses import dataclass
from typing import Optional, Callable

from .vocal_separator import VocalSeparator
from .melody_extractor import MelodyExtractor
from .lyrics_aligner import LyricsAligner
from .singer import Singer
from .voice_converter import VoiceConverter
from .mixer import Mixer


@dataclass
class ReplacerConfig:
    """Configuration for lyrics replacement."""
    # Separation
    separation_model: str = "htdemucs"
    device: str = "cuda"

    # Melody
    melody_method: str = "rmvpe"

    # Alignment
    whisper_model: str = "large-v2"
    language: str = "zh"

    # Singer
    diffsinger_model: str = "checkpoints/diffsinger/model.pth"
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
    """End-to-end lyrics replacement pipeline."""

    def __init__(self, config: Optional[ReplacerConfig] = None):
        if config is None:
            config = ReplacerConfig()
        self.config = config

        # Initialize components
        self.separator = VocalSeparator(
            model_name=config.separation_model,
            device=config.device,
        )
        self.melody_extractor = MelodyExtractor(
            method=config.melody_method,
            device=config.device,
        )
        self.lyrics_aligner = LyricsAligner(
            whisper_model=config.whisper_model,
            language=config.language,
            device=config.device,
        )
        self.singer = Singer(
            model_path=config.diffsinger_model,
            vocoder=config.vocoder,
            device=config.device,
            speed=config.speed,
        )
        self.voice_converter = VoiceConverter(
            model_path=config.rvc_model,
            index_path=config.rvc_index,
            f0_up_key=config.f0_up_key,
            index_rate=config.index_rate,
            device=config.device,
        )
        self.mixer = Mixer(
            vocal_volume=config.vocal_volume,
            instrumental_volume=config.instrumental_volume,
            output_format=config.output_format,
        )

    @classmethod
    def from_config_file(cls, config_path: str) -> "LyricsReplacer":
        """Create LyricsReplacer from a YAML config file."""
        with open(config_path, "r") as f:
            data = yaml.safe_load(f)

        config = ReplacerConfig(
            separation_model=data.get("separation", {}).get("model", "htdemucs"),
            device=data.get("separation", {}).get("device", "cuda"),
            melody_method=data.get("melody", {}).get("method", "rmvpe"),
            whisper_model=data.get("alignment", {}).get("whisper_model", "large-v2"),
            language=data.get("alignment", {}).get("language", "zh"),
            diffsinger_model=data.get("singer", {}).get("model_path", "checkpoints/diffsinger/model.pth"),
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
        report("Separating vocals...", 0.1)
        sep_result = self.separator.separate(input_path, str(output_dir))
        steps.append("separation")
        report("Vocal separation complete", 0.2)

        # Step 2: Melody extraction
        report("Extracting melody...", 0.3)
        melody = self.melody_extractor.extract(sep_result.vocal_path)
        steps.append("melody_extraction")
        report("Melody extraction complete", 0.4)

        # Step 3: Lyrics alignment
        report("Aligning lyrics...", 0.5)
        aligned = self.lyrics_aligner.transcribe_and_align(
            sep_result.vocal_path,
            new_lyrics,
            melody.f0,
            melody.times,
        )
        steps.append("lyrics_alignment")
        report("Lyrics alignment complete", 0.6)

        # Step 4: Singing synthesis
        report("Synthesizing new vocals...", 0.7)
        singing = self.singer.synthesize(aligned.new_words, self.config.language)
        steps.append("singing_synthesis")
        report("Singing synthesis complete", 0.75)

        # Step 5: Voice conversion (optional, if RVC model provided)
        if self.config.rvc_model:
            report("Converting voice...", 0.8)
            converted = self.voice_converter.convert(singing.audio, singing.sample_rate)
            new_vocal = converted.audio
            new_vocal_sr = converted.sample_rate
            steps.append("voice_conversion")
            report("Voice conversion complete", 0.85)
        else:
            new_vocal = singing.audio
            new_vocal_sr = singing.sample_rate

        # Save new vocal
        import soundfile as sf
        vocal_out = output_dir / "new_vocal.wav"
        sf.write(str(vocal_out), new_vocal, new_vocal_sr)

        # Step 6: Mixing
        report("Mixing...", 0.9)
        stem = Path(input_path).stem
        output_path = output_dir / f"{stem}_new_lyrics.{self.config.output_format}"

        mix_result = self.mixer.mix(
            vocal_audio=new_vocal,
            instrumental_path=sep_result.instrumental_path,
            output_path=str(output_path),
        )
        steps.append("mixing")
        report("Complete!", 1.0)

        return ReplacerResult(
            output_path=mix_result.output_path,
            vocal_path=str(vocal_out),
            instrumental_path=sep_result.instrumental_path,
            duration=mix_result.duration,
            steps_completed=steps,
        )
