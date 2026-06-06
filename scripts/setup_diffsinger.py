#!/usr/bin/env python3
"""
Setup script for DiffSinger integration.

Creates the necessary directory structure and config files so that
DiffSinger's inference script can find our models.

Usage:
    python scripts/setup_diffsinger.py
"""

import os
import sys
import shutil
from pathlib import Path

ROOT = Path(__file__).parent.parent
DS_DIR = ROOT / "DiffSinger"
CHECKPOINTS_DIR = ROOT / "checkpoints" / "diffsinger"


def main():
    print("=" * 50)
    print("🎵 VoiceCraft - DiffSinger Setup")
    print("=" * 50)

    # Check if DiffSinger is cloned
    if not DS_DIR.exists():
        print("\n❌ DiffSinger not found!")
        print("   Please clone it first:")
        print("   git clone https://github.com/openvpi/DiffSinger.git")
        return False

    # Check if models exist
    variance_ckpt = CHECKPOINTS_DIR / "model_ckpt_steps_51000.ckpt"
    acoustic_ckpt = CHECKPOINTS_DIR / "model_ckpt_steps_49000.ckpt"

    if not variance_ckpt.exists() and not acoustic_ckpt.exists():
        print(f"\n❌ No DiffSinger checkpoints found in {CHECKPOINTS_DIR}")
        print("   Run: python scripts/download_models.py --diffsinger")
        return False

    # Create DiffSinger checkpoints directory
    ds_ckpt_dir = DS_DIR / "checkpoints" / "diffsinger"
    ds_ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Create symlinks for model files
    for ckpt_file in CHECKPOINTS_DIR.glob("*.ckpt"):
        link_path = ds_ckpt_dir / ckpt_file.name
        if link_path.exists() or link_path.is_symlink():
            link_path.unlink()
        link_path.symlink_to(ckpt_file.resolve())
        print(f"  ✅ Linked: {ckpt_file.name}")

    # Create config.yaml by merging base and acoustic configs
    config_path = ds_ckpt_dir / "config.yaml"
    base_config = DS_DIR / "configs" / "base.yaml"
    acoustic_config = DS_DIR / "configs" / "acoustic.yaml"

    if acoustic_config.exists():
        # Read the acoustic config and create a proper config
        import yaml

        with open(acoustic_config, 'r') as f:
            ac_config = yaml.safe_load(f) or {}

        with open(base_config, 'r') as f:
            base_cfg = yaml.safe_load(f) or {}

        # Merge configs (acoustic overrides base)
        merged = {**base_cfg, **ac_config}

        # Remove the base_config reference
        merged.pop('base_config', None)

        # Update paths for our setup
        merged['vocoder'] = 'NsfHifiGAN'
        merged['vocoder_ckpt'] = 'checkpoints/vocoder/nsf_hifigan/model'

        # Use the extension dictionary
        dict_path = DS_DIR / "dictionaries" / "opencpop-extension.txt"
        if dict_path.exists():
            merged['dictionary'] = 'dictionaries/opencpop-extension.txt'
            merged['phoneme_dictionary'] = 'dictionaries/opencpop-extension.txt'

        # Write merged config
        with open(config_path, 'w') as f:
            yaml.dump(merged, f, default_flow_style=False, allow_unicode=True)

        print(f"  ✅ Created: config.yaml (merged from acoustic.yaml + base.yaml)")
    else:
        print(f"  ⚠️  acoustic.yaml not found, creating minimal config")
        config_content = """# DiffSinger config for VoiceCraft
audio_sample_rate: 44100
hop_size: 512
win_size: 2048
fft_size: 2048
hidden_size: 256
dropout: 0.1
use_pos_embed: true
enc_layers: 4
num_heads: 2
enc_ffn_kernel_size: 3
ffn_act: gelu
use_spk_id: false
use_key_shift_embed: true
dictionary: dictionaries/opencpop-extension.txt
phoneme_dictionary: dictionaries/opencpop-extension.txt
vocoder: NsfHifiGAN
vocoder_ckpt: checkpoints/vocoder/nsf_hifigan/model
timesteps: 1000
K_step: 100
K_step_infer: 100
diff_speedup: 10
use_shallow_diffusion: true
midi_smooth_width: 0.05
audio_num_mel_bins: 128
fmin: 40
fmax: 16000
pe: parselmouth
f0_min: 65
f0_max: 1100
diffusion_type: reflow
time_scale_factor: 1000
max_beta: 0.02
sampling_algorithm: euler
sampling_steps: 20
diff_accelerator: ddim
backbone_type: lynxnet
backbone_args:
  num_channels: 1024
  num_layers: 6
  kernel_size: 31
  dropout_rate: 0.0
  strong_cond: true
schedule_type: linear
T_start: 0.4
T_start_infer: 0.4
"""
        config_path.write_text(config_content, encoding='utf-8')
        print(f"  ✅ Created: config.yaml (minimal)")

    # Also link vocoder
    vocoder_dir = ROOT / "checkpoints" / "vocoder" / "nsf_hifigan"
    ds_vocoder_dir = DS_DIR / "checkpoints" / "vocoder" / "nsf_hifigan"
    if vocoder_dir.exists():
        ds_vocoder_dir.parent.mkdir(parents=True, exist_ok=True)
        if not ds_vocoder_dir.exists():
            ds_vocoder_dir.symlink_to(vocoder_dir.resolve())
            print(f"  ✅ Linked vocoder: nsf_hifigan")
        else:
            print(f"  ⏭️  Vocoder already linked")

    # Check for phoneme dictionary
    dict_dir = DS_DIR / "dictionaries"
    if dict_dir.exists():
        dicts = list(dict_dir.glob("*.txt"))
        if dicts:
            print(f"  ✅ Phoneme dictionaries found: {len(dicts)}")
        else:
            print(f"  ⚠️  No phoneme dictionaries in {dict_dir}")
    else:
        print(f"  ⚠️  No dictionaries directory found")

    # Check dependencies
    print("\n📦 Checking dependencies...")
    deps_ok = True
    for pkg in ['torch', 'librosa', 'scipy', 'click', 'lightning']:
        try:
            __import__(pkg)
            print(f"  ✅ {pkg}")
        except ImportError:
            print(f"  ❌ {pkg} - install with: pip install {pkg}")
            deps_ok = False

    print("\n" + "=" * 50)
    if deps_ok:
        print("✅ DiffSinger setup complete!")
        print("   You can now use DiffSinger for singing synthesis.")
    else:
        print("⚠️  Setup complete but some dependencies are missing.")
        print("   Install them with: pip install -r DiffSinger/requirements.txt")
    print("=" * 50)

    return deps_ok


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
