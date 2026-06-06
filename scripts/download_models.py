#!/usr/bin/env python3
"""
VoiceCraft - Model Download Script

Downloads required models:
- RMVPE (pitch extraction)
- DiffSinger (singing synthesis)
- RVC base models (voice conversion)

Usage:
    python scripts/download_models.py [--all] [--rmvpe] [--diffsinger] [--rvc]
"""

import os
import sys
import argparse
import hashlib
import urllib.request
from pathlib import Path
from tqdm import tqdm


# Project root
ROOT = Path(__file__).parent.parent
CHECKPOINTS = ROOT / "checkpoints"


# Model registry: name -> (url, dest_path, sha256_or_None, description)
MODELS = {
    # RMVPE pitch extraction model
    "rmvpe": {
        "url": "https://github.com/yxlllc/RMVPE/releases/download/v1.0.0/rmvpe.pt",
        "dest": "checkpoints/rmvpe.pt",
        "description": "RMVPE pitch extraction model (用于音高提取)",
        "size": "~150MB",
    },
    # DiffSinger variance model (Chinese)
    "diffsinger-variance": {
        "url": "https://github.com/haru0l/diffsinger_models/releases/download/variance/model_ckpt_steps_51000.ckpt",
        "dest": "checkpoints/diffsinger/model_ckpt_steps_51000.ckpt",
        "description": "DiffSinger variance model (音高/时长预测)",
        "size": "~400MB",
    },
    # DiffSinger acoustic model (Chinese)
    "diffsinger-acoustic": {
        "url": "https://github.com/haru0l/diffsinger_models/releases/download/acoustic/model_ckpt_steps_49000.ckpt",
        "dest": "checkpoints/diffsinger/model_ckpt_steps_49000.ckpt",
        "description": "DiffSinger acoustic model (声学特征生成)",
        "size": "~760MB",
    },
    # NSF-HiFiGAN vocoder for DiffSinger
    "nsf-hifigan": {
        "url": "https://github.com/openvpi/vocoders/releases/download/nsf-hifigan-v1/nsf_hifigan_20221211.zip",
        "dest": "checkpoints/vocoder/",
        "description": "NSF-HiFiGAN vocoder (DiffSinger 声码器)",
        "size": "~50MB",
    },
    # HuBERT model for RVC content features
    "hubert-base": {
        "url": "https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/main/hubert_base.pt",
        "dest": "checkpoints/hubert_base.pt",
        "description": "HuBERT base model (RVC 内容特征提取)",
        "size": "~200MB",
    },
}


class DownloadProgressBar:
    """Progress bar for urllib downloads."""

    def __init__(self, description: str):
        self.pbar = None
        self.description = description

    def __call__(self, block_num: int, block_size: int, total_size: int):
        if self.pbar is None:
            self.pbar = tqdm(
                total=total_size,
                unit="B",
                unit_scale=True,
                desc=self.description,
            )
        downloaded = block_num * block_size
        if downloaded < total_size:
            self.pbar.update(block_size)
        else:
            self.pbar.close()
            self.pbar = None


def download_file(url: str, dest: str, description: str) -> bool:
    """Download a file with progress bar."""
    dest_path = ROOT / dest
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    # Skip if already exists
    if dest_path.exists():
        print(f"  ⏭️  已存在，跳过: {dest_path}")
        return True

    print(f"  ⬇️  下载中: {url}")
    print(f"     目标: {dest_path}")

    try:
        urllib.request.urlretrieve(
            url,
            str(dest_path),
            reporthook=DownloadProgressBar(description),
        )
        print(f"  ✅ 下载完成: {dest_path}")
        return True
    except Exception as e:
        print(f"  ❌ 下载失败: {e}")
        # Clean up partial file
        if dest_path.exists():
            dest_path.unlink()
        return False


def download_and_extract_zip(url: str, dest_dir: str, description: str) -> bool:
    """Download a zip file and extract it."""
    import zipfile
    import tempfile

    dest_path = ROOT / dest_dir
    dest_path.mkdir(parents=True, exist_ok=True)

    # Check if already extracted
    if any(dest_path.iterdir()):
        print(f"  ⏭️  已存在，跳过: {dest_path}")
        return True

    print(f"  ⬇️  下载中: {url}")

    try:
        # Download to temp file
        with tempfile.NamedTemporaryFile(suffix=".zip", delete=False) as tmp:
            tmp_path = tmp.name
            urllib.request.urlretrieve(
                url,
                tmp_path,
                reporthook=DownloadProgressBar(description),
            )

        # Extract
        print(f"  📦 解压中...")
        with zipfile.ZipFile(tmp_path, "r") as zip_ref:
            zip_ref.extractall(str(dest_path))

        # Clean up temp file
        os.unlink(tmp_path)

        print(f"  ✅ 完成: {dest_path}")
        return True
    except Exception as e:
        print(f"  ❌ 失败: {e}")
        return False


def download_model(name: str) -> bool:
    """Download a specific model."""
    if name not in MODELS:
        print(f"❌ 未知模型: {name}")
        return False

    model = MODELS[name]
    print(f"\n📥 {model['description']} ({model['size']})")

    if model["dest"].endswith("/"):
        return download_and_extract_zip(
            model["url"], model["dest"], model["description"]
        )
    else:
        return download_file(model["url"], model["dest"], model["description"])


def main():
    parser = argparse.ArgumentParser(
        description="VoiceCraft 模型下载脚本",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python scripts/download_models.py --all          # 下载所有模型
  python scripts/download_models.py --rmvpe        # 只下载 RMVPE
  python scripts/download_models.py --diffsinger   # 只下载 DiffSinger
        """,
    )
    parser.add_argument("--all", action="store_true", help="下载所有模型")
    parser.add_argument("--rmvpe", action="store_true", help="下载 RMVPE 音高提取模型")
    parser.add_argument("--diffsinger", action="store_true", help="下载 DiffSinger 歌声合成模型")
    parser.add_argument("--rvc", action="store_true", help="下载 RVC 基础模型")

    args = parser.parse_args()

    # If no args, show help
    if not any([args.all, args.rmvpe, args.diffsinger, args.rvc]):
        parser.print_help()
        return

    print("=" * 50)
    print("🎵 VoiceCraft 模型下载")
    print("=" * 50)

    models_to_download = []

    if args.all:
        models_to_download = list(MODELS.keys())
    else:
        if args.rmvpe:
            models_to_download.append("rmvpe")
        if args.diffsinger:
            models_to_download.extend(["diffsinger-variance", "diffsinger-acoustic", "nsf-hifigan"])
        if args.rvc:
            models_to_download.append("hubert-base")

    success = 0
    failed = 0

    for name in models_to_download:
        if download_model(name):
            success += 1
        else:
            failed += 1

    print("\n" + "=" * 50)
    print(f"📊 下载完成: {success} 成功, {failed} 失败")
    print("=" * 50)

    if failed > 0:
        print("\n⚠️  部分模型下载失败，请检查网络后重试。")
        print("   也可以手动下载并放到 checkpoints/ 目录。")

    # Print directory structure
    print(f"\n📁 模型目录结构:")
    for item in sorted(CHECKPOINTS.rglob("*")):
        if item.is_file():
            size_mb = item.stat().st_size / (1024 * 1024)
            print(f"   {item.relative_to(ROOT)} ({size_mb:.1f}MB)")


if __name__ == "__main__":
    main()
