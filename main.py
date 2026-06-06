#!/usr/bin/env python3
"""
VoiceCraft - Lyrics Replacer

Main entry point for the application.
Supports both CLI and Web UI modes.
"""

import argparse
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))


def cli_mode(args):
    """Run in CLI mode."""
    from pipeline import LyricsReplacer
    from pipeline.lyrics_replacer import ReplacerConfig

    # Create config
    config = ReplacerConfig(
        device=args.device,
        language=args.language,
    )

    if args.rvc_model:
        config.rvc_model = args.rvc_model

    # Create replacer
    replacer = LyricsReplacer(config)

    # Progress callback
    def on_progress(step: str, progress: float):
        bar = "█" * int(progress * 20) + "░" * (20 - int(progress * 20))
        print(f"\r[{bar}] {progress*100:5.1f}% - {step}", end="", flush=True)

    print(f"🎵 歌词替换")
    print(f"   输入: {args.input}")
    print(f"   新歌词: {args.lyrics[:50]}...")
    print()

    # Run
    result = replacer.replace_lyrics(
        input_path=args.input,
        new_lyrics=args.lyrics,
        output_dir=args.output_dir,
        progress_callback=on_progress,
    )

    print()
    print()
    print(f"✅ 完成!")
    print(f"   输出: {result.output_path}")
    print(f"   人声: {result.vocal_path}")
    print(f"   伴奏: {result.instrumental_path}")
    print(f"   时长: {result.duration:.1f}秒")


def webui_mode(args):
    """Run in Web UI mode."""
    from webui.app import create_app

    app = create_app()
    app.launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        inbrowser=not args.no_browser,
    )


def main():
    parser = argparse.ArgumentParser(
        description="VoiceCraft - 歌词替换工具",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest="mode", help="运行模式")

    # CLI mode
    cli_parser = subparsers.add_parser("cli", help="命令行模式")
    cli_parser.add_argument("input", help="输入音频文件路径")
    cli_parser.add_argument("lyrics", help="新歌词文本")
    cli_parser.add_argument("-o", "--output-dir", default="output", help="输出目录")
    cli_parser.add_argument("-d", "--device", default="auto", choices=["auto", "cuda", "mps", "cpu"], help="设备 (auto/cuda/mps/cpu)")
    cli_parser.add_argument("-l", "--language", default="zh", help="语言 (zh/en/ja)")
    cli_parser.add_argument("--rvc-model", help="RVC 音色模型路径")

    # Web UI mode
    webui_parser = subparsers.add_parser("webui", help="Web 界面模式")
    webui_parser.add_argument("--host", default="0.0.0.0", help="服务器地址")
    webui_parser.add_argument("--port", type=int, default=7860, help="服务器端口")
    webui_parser.add_argument("--share", action="store_true", help="创建公共链接")
    webui_parser.add_argument("--no-browser", action="store_true", help="不自动打开浏览器")

    args = parser.parse_args()

    if args.mode == "cli":
        cli_mode(args)
    elif args.mode == "webui":
        webui_mode(args)
    else:
        # Default to webui
        print("启动 Web UI 模式...")
        print("使用 'python main.py cli' 进入命令行模式")
        print()
        webui_mode(argparse.Namespace(
            host="0.0.0.0",
            port=7860,
            share=False,
            no_browser=False,
        ))


if __name__ == "__main__":
    main()
