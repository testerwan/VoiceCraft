"""
Lyrics Replace Tab - Gradio UI for the lyrics replacement feature.
"""

import os
import gradio as gr
from pathlib import Path
from typing import Optional

from pipeline import LyricsReplacer
from pipeline.lyrics_replacer import ReplacerConfig


def create_lyrics_replace_tab() -> gr.Blocks:
    """Create the Lyrics Replace tab for Gradio UI."""

    with gr.TabItem("🎵 换歌词") as tab:
        gr.Markdown("## 歌词替换")
        gr.Markdown("上传原始歌曲，输入新歌词，保持原有旋律和音色替换歌词。")

        with gr.Row():
            with gr.Column(scale=1):
                # Input section
                gr.Markdown("### 输入")
                audio_input = gr.Audio(
                    label="上传原始歌曲",
                    type="filepath",
                    sources=["upload"],
                )
                new_lyrics = gr.Textbox(
                    label="新歌词",
                    placeholder="输入要替换的新歌词...",
                    lines=5,
                )
                language = gr.Dropdown(
                    label="语言",
                    choices=[("中文", "zh"), ("英文", "en"), ("日文", "ja")],
                    value="zh",
                )

                # Model settings
                gr.Markdown("### 模型设置")
                rvc_model = gr.File(
                    label="RVC 音色模型 (.pth)（可选）",
                    file_types=[".pth"],
                )
                diffsinger_model = gr.File(
                    label="DiffSinger 模型 (.pth)（可选）",
                    file_types=[".pth"],
                )

                # Advanced settings
                with gr.Accordion("高级设置", open=False):
                    f0_up_key = gr.Slider(
                        label="音高偏移（半音）",
                        minimum=-12,
                        maximum=12,
                        value=0,
                        step=1,
                    )
                    vocal_volume = gr.Slider(
                        label="人声音量",
                        minimum=0.0,
                        maximum=2.0,
                        value=1.0,
                        step=0.1,
                    )
                    instrumental_volume = gr.Slider(
                        label="伴奏音量",
                        minimum=0.0,
                        maximum=2.0,
                        value=1.0,
                        step=0.1,
                    )
                    speed = gr.Slider(
                        label="语速",
                        minimum=0.5,
                        maximum=2.0,
                        value=1.0,
                        step=0.1,
                    )
                    device = gr.Dropdown(
                        label="设备",
                        choices=["auto", "cuda", "mps", "cpu"],
                        value="auto",
                    )

                # Run button
                run_btn = gr.Button("🚀 开始替换", variant="primary", size="lg")

            with gr.Column(scale=1):
                # Output section
                gr.Markdown("### 输出")
                output_audio = gr.Audio(label="替换后的歌曲", type="filepath")
                vocal_audio = gr.Audio(label="新生成的人声", type="filepath")
                status_text = gr.Textbox(label="处理状态", interactive=False, lines=3)

        # Progress
        progress_bar = gr.Slider(
            label="进度",
            minimum=0,
            maximum=100,
            value=0,
            interactive=False,
        )

        # Event handlers
        def process_lyrics(
            audio_path,
            lyrics,
            lang,
            rvc_path,
            ds_path,
            f0_shift,
            vocal_vol,
            inst_vol,
            spd,
            dev,
        ):
            """Process the lyrics replacement."""
            if not audio_path:
                yield "❌ 请上传音频文件", 0, None, None
                return
            if not lyrics.strip():
                yield "❌ 请输入新歌词", 0, None, None
                return

            # Create config
            config = ReplacerConfig(
                device=dev,
                language=lang,
                f0_up_key=f0_shift,
                vocal_volume=vocal_vol,
                instrumental_volume=inst_vol,
                speed=spd,
            )

            # Set model paths if uploaded
            if rvc_path:
                config.rvc_model = rvc_path
            if ds_path:
                config.diffsinger_model = ds_path

            # Create replacer
            replacer = LyricsReplacer(config)

            # Progress tracking
            status_updates = []

            def progress_callback(step: str, progress: float):
                status_updates.append(f"[{progress*100:.0f}%] {step}")

            try:
                yield "⏳ 开始处理...", 5

                result = replacer.replace_lyrics(
                    input_path=audio_path,
                    new_lyrics=lyrics,
                    output_dir="output",
                    progress_callback=progress_callback,
                )

                status = f"✅ 处理完成!\n耗时: {result.duration:.1f}秒\n步骤: {', '.join(result.steps_completed)}"
                yield status, 100, result.output_path, result.vocal_path

            except Exception as e:
                yield f"❌ 处理失败: {str(e)}", 0, None, None

        run_btn.click(
            fn=process_lyrics,
            inputs=[
                audio_input,
                new_lyrics,
                language,
                rvc_model,
                diffsinger_model,
                f0_up_key,
                vocal_volume,
                instrumental_volume,
                speed,
                device,
            ],
            outputs=[status_text, progress_bar, output_audio, vocal_audio],
        )

    return tab
