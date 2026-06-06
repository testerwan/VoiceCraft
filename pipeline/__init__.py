"""
VoiceCraft - Lyrics Replacer Pipeline

Modules:
- device: Unified device detection (CUDA/MPS/CPU)
- vocal_separator: Separate vocals from instrumental
- melody_extractor: Extract melody (F0) from vocals
- lyrics_aligner: Align lyrics with timing
- singer: Synthesize new singing (DiffSinger)
- voice_converter: Convert voice timbre (RVC)
- mixer: Mix vocals with instrumental
- lyrics_replacer: End-to-end pipeline
"""

from .device import get_device, resolve_device
from .vocal_separator import VocalSeparator
from .melody_extractor import MelodyExtractor
from .lyrics_aligner import LyricsAligner
from .singer import Singer
from .voice_converter import VoiceConverter
from .mixer import Mixer
from .lyrics_replacer import LyricsReplacer

__all__ = [
    "get_device",
    "resolve_device",
    "VocalSeparator",
    "MelodyExtractor",
    "LyricsAligner",
    "Singer",
    "VoiceConverter",
    "Mixer",
    "LyricsReplacer",
]
