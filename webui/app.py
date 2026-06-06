"""
VoiceCraft - Lyrics Replacer Web Application

Main Gradio application with multiple tabs:
- Lyrics Replace: Replace lyrics in existing songs
- Settings: Configure models and parameters
"""

import os
import sys
import gradio as gr
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from webui.tabs.lyrics_replace import create_lyrics_replace_tab


def create_app() -> gr.Blocks:
    """Create the main Gradio application."""

    with gr.Blocks(
        title="VoiceCraft - 歌词替换工具",
        theme=gr.themes.Soft(),
        css="""
        .main-header {
            text-align: center;
            margin-bottom: 20px;
        }
        """,
    ) as app:
        gr.Markdown(
            """
            # 🎵 VoiceCraft - 歌词替换工具
            上传原始歌曲，输入新歌词，保持原有旋律和音色替换歌词。
            """,
            elem_classes="main-header",
        )

        with gr.Tabs():
            # Main feature: Lyrics Replace
            create_lyrics_replace_tab()

            # Settings tab
            with gr.TabItem("⚙️ 设置"):
                gr.Markdown("### 全局设置")

                with gr.Row():
                    with gr.Column():
                        default_device = gr.Dropdown(
                            label="默认设备",
                            choices=["auto", "cuda", "mps", "cpu"],
                            value="auto",
                        )
                        default_language = gr.Dropdown(
                            label="默认语言",
                            choices=[("中文", "zh"), ("英文", "en"), ("日文", "ja")],
                            value="zh",
                        )

                    with gr.Column():
                        output_dir = gr.Textbox(
                            label="输出目录",
                            value="output",
                        )
                        default_format = gr.Dropdown(
                            label="输出格式",
                            choices=["wav", "mp3", "flac"],
                            value="wav",
                        )

                gr.Markdown("### 模型路径")
                default_diffsinger = gr.Textbox(
                    label="DiffSinger 模型路径",
                    placeholder="checkpoints/diffsinger/model.pth",
                )
                default_rvc = gr.Textbox(
                    label="RVC 模型路径（可选）",
                    placeholder="checkpoints/rvc/model.pth",
                )

                save_btn = gr.Button("💾 保存设置", variant="primary")

                def save_settings(device, language, out_dir, fmt, ds_path, rvc_path):
                    """Save settings to config file."""
                    import yaml

                    config = {
                        "separation": {"device": device},
                        "alignment": {"language": language},
                        "mixing": {"output_format": fmt},
                    }
                    if ds_path:
                        config["singer"] = {"model_path": ds_path}
                    if rvc_path:
                        config["voice_conversion"] = {"model_path": rvc_path}

                    config_path = Path("configs/user.yaml")
                    config_path.parent.mkdir(parents=True, exist_ok=True)
                    with open(config_path, "w") as f:
                        yaml.dump(config, f, default_flow_style=False)

                    return "✅ 设置已保存"

                save_btn.click(
                    fn=save_settings,
                    inputs=[
                        default_device,
                        default_language,
                        output_dir,
                        default_format,
                        default_diffsinger,
                        default_rvc,
                    ],
                    outputs=[gr.Textbox(visible=False)],
                )

            # About tab
            with gr.TabItem("ℹ️ 关于"):
                gr.Markdown(
                    """
                    ## 关于本工具

                    VoiceCraft 歌词替换工具，基于以下开源项目构建：

                    - **Demucs**: 人声分离（Meta）
                    - **DiffSinger**: 歌声合成（OpenVPI）
                    - **RVC**: 音色转换（RVC-Project）
                    - **WhisperX**: 歌词转录与对齐

                    ### 使用方法
                    1. 上传原始歌曲音频文件
                    2. 输入想要替换的新歌词
                    3. （可选）上传 RVC 音色模型以保留原唱音色
                    4. 点击"开始替换"等待处理完成

                    ### 技术原理
                    1. 用 Demucs 将歌曲分离为人声和伴奏
                    2. 从原唱人声中提取旋律（音高曲线）
                    3. 用 WhisperX 对齐歌词时间
                    4. 用 DiffSinger 根据新歌词和原旋律合成新歌声
                    5. （可选）用 RVC 将新歌声转换为原唱音色
                    6. 将新人声与原伴奏混合输出
                    """
                )

    return app


def main():
    """Launch the application."""
    app = create_app()
    app.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False,
        inbrowser=True,
    )


if __name__ == "__main__":
    main()
