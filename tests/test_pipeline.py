#!/usr/bin/env python3
"""
VoiceCraft - Pipeline Integration Tests

Tests the core pipeline modules individually and end-to-end.

Usage:
    python tests/test_pipeline.py
    python tests/test_pipeline.py --module separator
    python tests/test_pipeline.py --e2e --input song.mp3 --lyrics "新歌词"
"""

import os
import sys
import argparse
import numpy as np
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))


def generate_test_audio(duration: float = 5.0, sr: int = 44100) -> np.ndarray:
    """Generate a simple test audio with a sine wave."""
    t = np.linspace(0, duration, int(sr * duration), False)
    # C4 (261.63 Hz) with some harmonics
    audio = (
        0.3 * np.sin(2 * np.pi * 261.63 * t) +
        0.15 * np.sin(2 * np.pi * 523.25 * t) +
        0.08 * np.sin(2 * np.pi * 784.88 * t)
    )
    return audio.astype(np.float32)


def test_mixer():
    """Test the mixer module."""
    print("\n🔊 Testing Mixer...")

    from pipeline.mixer import Mixer
    import soundfile as sf

    # Generate test audio
    sr = 44100
    vocal = generate_test_audio(3.0, sr)
    instrumental = generate_test_audio(3.0, sr) * 0.5

    # Save temp files
    os.makedirs("tests/tmp", exist_ok=True)
    sf.write("tests/tmp/vocal.wav", vocal, sr)
    sf.write("tests/tmp/instrumental.wav", instrumental, sr)

    # Test mixing
    mixer = Mixer(vocal_volume=1.0, instrumental_volume=0.8)
    result = mixer.mix(
        vocal_path="tests/tmp/vocal.wav",
        instrumental_path="tests/tmp/instrumental.wav",
        output_path="tests/tmp/mixed.wav",
    )

    assert Path(result.output_path).exists(), "Output file not created"
    assert result.duration > 0, "Duration should be positive"
    assert result.sample_rate == sr, "Sample rate mismatch"

    print(f"  ✅ Mixer passed - output: {result.output_path} ({result.duration:.1f}s)")

    # Cleanup
    for f in Path("tests/tmp").glob("*.wav"):
        f.unlink()
    Path("tests/tmp").rmdir()


def test_melody_extractor():
    """Test melody extraction."""
    print("\n🎼 Testing Melody Extractor...")

    from pipeline.melody_extractor import MelodyExtractor
    import soundfile as sf

    # Generate test audio with known pitch
    sr = 44100
    t = np.linspace(0, 2.0, int(sr * 2.0), False)
    audio = 0.5 * np.sin(2 * np.pi * 440.0 * t)  # A4 = 440 Hz

    os.makedirs("tests/tmp", exist_ok=True)
    sf.write("tests/tmp/test_tone.wav", audio.astype(np.float32), sr)

    extractor = MelodyExtractor(method="crepe", device="cpu")
    melody = extractor.extract("tests/tmp/test_tone.wav")

    assert len(melody.f0) > 0, "F0 should not be empty"
    assert len(melody.times) > 0, "Times should not be empty"
    # Note: tempo may be 0 for simple sine waves without clear beats
    print(f"  📊 Detected tempo: {melody.tempo:.1f} BPM")

    # Check that detected pitch is close to 440 Hz
    voiced_f0 = melody.f0[melody.f0 > 0]
    if len(voiced_f0) > 0:
        avg_f0 = np.mean(voiced_f0)
        print(f"  📊 Average F0: {avg_f0:.1f} Hz (expected ~440 Hz)")
        assert abs(avg_f0 - 440.0) < 50, f"F0 too far from 440 Hz: {avg_f0}"

    print(f"  ✅ Melody Extractor passed - {len(melody.f0)} frames, tempo={melody.tempo:.1f} BPM")

    # Cleanup
    Path("tests/tmp/test_tone.wav").unlink()
    Path("tests/tmp").rmdir()


def test_singer_fallback():
    """Test singer fallback synthesis."""
    print("\n🎤 Testing Singer (fallback mode)...")

    from pipeline.singer import Singer
    from pipeline.lyrics_aligner import WordTiming

    singer = Singer(device="cpu")

    # Create test words
    words = [
        WordTiming(word="你", start=0.0, end=0.5, pitch=60.0),   # C4
        WordTiming(word="好", start=0.5, end=1.0, pitch=64.0),   # E4
        WordTiming(word="世", start=1.0, end=1.5, pitch=67.0),   # G4
        WordTiming(word="界", start=1.5, end=2.0, pitch=72.0),   # C5
    ]

    result = singer.synthesize(words, language="zh")

    assert len(result.audio) > 0, "Audio should not be empty"
    assert result.sample_rate == 44100, "Sample rate should be 44100"
    assert result.duration > 1.5, f"Duration should be > 1.5s, got {result.duration}"

    # Check audio is not all zeros
    assert np.abs(result.audio).max() > 0.01, "Audio should not be silent"

    print(f"  ✅ Singer fallback passed - {result.duration:.1f}s, max={np.abs(result.audio).max():.3f}")


def test_vocal_separator():
    """Test vocal separator (requires input file)."""
    print("\n🎙️ Testing Vocal Separator...")

    try:
        from pipeline.vocal_separator import VocalSeparator
        print("  ✅ VocalSeparator module imports successfully")
        print("  ℹ️  Full test requires an audio file. Run with --input to test.")
    except ImportError as e:
        print(f"  ⚠️  VocalSeparator import failed (expected if Demucs not installed): {e}")


def test_voice_converter():
    """Test voice converter (without model)."""
    print("\n🎭 Testing Voice Converter...")

    from pipeline.voice_converter import VoiceConverter

    converter = VoiceConverter(device="cpu")

    # Generate test audio
    audio = generate_test_audio(2.0)

    # Without model, should return original audio
    result = converter.convert(audio, sample_rate=44100)

    assert len(result.audio) > 0, "Audio should not be empty"
    assert result.sample_rate == 44100, "Sample rate should be 44100"

    print(f"  ✅ Voice Converter passed (no-op mode without model)")


def test_end_to_end(input_path: str, lyrics: str):
    """Test the full end-to-end pipeline."""
    print(f"\n🚀 Testing End-to-End Pipeline...")
    print(f"   Input: {input_path}")
    print(f"   Lyrics: {lyrics}")

    from pipeline import LyricsReplacer
    from pipeline.lyrics_replacer import ReplacerConfig

    config = ReplacerConfig(device="cpu")
    replacer = LyricsReplacer(config)

    def on_progress(step: str, progress: float):
        bar = "█" * int(progress * 20) + "░" * (20 - int(progress * 20))
        print(f"\r   [{bar}] {progress*100:5.1f}% - {step}", end="", flush=True)

    result = replacer.replace_lyrics(
        input_path=input_path,
        new_lyrics=lyrics,
        output_dir="tests/output",
        progress_callback=on_progress,
    )

    print()
    print(f"   ✅ Pipeline completed!")
    print(f"   📁 Output: {result.output_path}")
    print(f"   🎤 Vocal: {result.vocal_path}")
    print(f"   🎹 Instrumental: {result.instrumental_path}")
    print(f"   ⏱️  Duration: {result.duration:.1f}s")
    print(f"   📋 Steps: {', '.join(result.steps_completed)}")


def main():
    parser = argparse.ArgumentParser(description="VoiceCraft Pipeline Tests")
    parser.add_argument("--module", help="Test specific module (separator/melody/singer/converter/mixer)")
    parser.add_argument("--e2e", action="store_true", help="Run end-to-end test")
    parser.add_argument("--input", help="Input audio file for e2e test")
    parser.add_argument("--lyrics", default="测试歌词内容", help="New lyrics for e2e test")
    parser.add_argument("--all", action="store_true", help="Run all unit tests")

    args = parser.parse_args()

    print("=" * 50)
    print("🎵 VoiceCraft - Pipeline Tests")
    print("=" * 50)

    if args.e2e:
        if not args.input:
            print("❌ --input required for e2e test")
            sys.exit(1)
        test_end_to_end(args.input, args.lyrics)
        return

    if args.module:
        tests = {
            "separator": test_vocal_separator,
            "melody": test_melody_extractor,
            "singer": test_singer_fallback,
            "converter": test_voice_converter,
            "mixer": test_mixer,
        }
        if args.module in tests:
            tests[args.module]()
        else:
            print(f"❌ Unknown module: {args.module}")
            print(f"   Available: {', '.join(tests.keys())}")
        return

    # Run all unit tests by default
    test_mixer()
    test_melody_extractor()
    test_singer_fallback()
    test_voice_converter()
    test_vocal_separator()

    print("\n" + "=" * 50)
    print("✅ All unit tests passed!")
    print("=" * 50)


if __name__ == "__main__":
    main()
