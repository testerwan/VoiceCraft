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

    # Create config.yaml matching the checkpoint architecture
    # Based on haru0l/diffsinger_models opencpop acoustic model
    config_path = ds_ckpt_dir / "config.yaml"
    config_content = """# DiffSinger config for VoiceCraft
# Based on haru0l/diffsinger_models opencpop acoustic model

# Task
task_cls: training.acoustic_task.AcousticTask

# Audio
audio_sample_rate: 44100
hop_size: 512
win_size: 2048
fft_size: 2048
audio_num_mel_bins: 128
fmin: 40
fmax: 16000

# Model architecture (matching checkpoint)
hidden_size: 256
dropout: 0.1
use_pos_embed: true
use_rope: true
rope_interleaved: false
rel_pos: true
enc_layers: 4
num_heads: 2
enc_ffn_kernel_size: 9
ffn_act: gelu
pitch_embed_type: embedding
n_pitch_bins: 300

# Speaker/Language
use_spk_id: false
num_spk: 1
use_lang_id: false
num_lang: 1
use_key_shift_embed: false
use_speed_embed: false
use_energy_embed: false
use_breathiness_embed: false
use_voicing_embed: false
use_tension_embed: false

# Phoneme dictionary - use the 70-token dictionary in checkpoint directory
dictionary: checkpoints/diffsinger/dictionary.txt
phoneme_dictionary: checkpoints/diffsinger/dictionary.txt
extra_phonemes: []
merged_phoneme_groups: []

# Vocoder
vocoder: NsfHifiGAN
vocoder_ckpt: checkpoints/vocoder/nsf_hifigan/model

# Diffusion
diffusion_type: ddpm
diff_decoder_type: wavenet
timesteps: 1000
K_step: 100
K_step_infer: 100
max_beta: 0.02
diff_speedup: 10
diff_accelerator: pndm
schedule_type: linear
residual_layers: 20
residual_channels: 512
dilation_cycle_length: 10

# Backbone (LynxNet)
backbone_type: lynxnet
backbone_args:
  num_channels: 1024
  num_layers: 6
  kernel_size: 31
  dropout_rate: 0.0
  strong_cond: true

# Shallow diffusion (disabled - checkpoint doesn't have aux_decoder)
use_shallow_diffusion: false
T_start: 0.4
T_start_infer: 0.4
K_step: 400
K_step_infer: 400

shallow_diffusion_args:
  train_aux_decoder: true
  train_diffusion: true
  val_gt_start: false
  aux_decoder_arch: convnext
  aux_decoder_args:
    num_channels: 512
    num_layers: 6
    kernel_size: 7
    dropout_rate: 0.1
  aux_decoder_grad: 0.1

# Loss
main_loss_type: l2
main_loss_log_norm: false
lambda_aux_mel_loss: 0.2

# Mel spectrogram
spec_min: [-12]
spec_max: [0]
mel_vmin: -14.0
mel_vmax: 4.0
mel_base: e

# Smoothing
energy_smooth_width: 0.12
breathiness_smooth_width: 0.12
voicing_smooth_width: 0.12
tension_smooth_width: 0.12

# Pitch extraction
pe: parselmouth
pe_ckpt: checkpoints/rmvpe/model.pt
hnsep: vr
hnsep_ckpt: checkpoints/vr/model.pt
f0_min: 65
f0_max: 1100
midi_smooth_width: 0.05

# Dataset
sort_by_len: true
datasets: []
binary_data_dir: data/opencpop/binary
binarizer_cls: preprocessing.acoustic_binarizer.AcousticBinarizer
binarization_args:
  shuffle: true
  num_workers: 0

# Training
optimizer_args:
  lr: 0.0006
lr_scheduler_args:
  step_size: 10000
  gamma: 0.75
max_batch_frames: 50000
max_batch_size: 64
dataset_size_key: lengths
val_with_vocoder: true
val_check_interval: 2000
num_valid_plots: 10
max_updates: 160000
num_ckpt_keep: 5
permanent_ckpt_start: 80000
permanent_ckpt_interval: 20000

# PyTorch Lightning
pl_trainer_accelerator: auto
pl_trainer_devices: auto
pl_trainer_precision: 16-mixed
pl_trainer_num_nodes: 1

# Finetune
finetune_enabled: false
finetune_ckpt_path: null
finetune_ignored_params:
  - model.fs2.encoder.embed_tokens
  - model.fs2.txt_embed
  - model.fs2.spk_embed
finetune_strict_shapes: true
freezing_enabled: false
frozen_params: []
"""
    config_path.write_text(config_content, encoding='utf-8')
    print(f"  ✅ Created: config.yaml")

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
