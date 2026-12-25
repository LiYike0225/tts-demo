#!/usr/bin/env python3
"""中文语音生成 demo 的网页界面（Gradio）。

运行：
  pip install -r requirements-web.txt
  python app.py
然后在浏览器打开 http://127.0.0.1:7860
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

import gradio as gr

import tts_demo as tts

MAX_CHARS = 2000
BACKEND_LABELS = {
    "edge": "edge：微软在线语音（免费，无需 key）",
    "kokoro": "kokoro：本地开源模型（无需 key，可离线）",
    "cosyvoice": "cosyvoice：阿里云百炼（需要 key）",
}
EXAMPLES = [
    "大家好，你现在听到的这段声音，不是真人录制的，而是由一段代码生成的。",
    "今天北京晴，最高气温五度，最低气温零下四度，北风三到四级，出门请注意保暖。",
    "床前明月光，疑是地上霜。举头望明月，低头思故乡。",
]


def voice_choices(backend: str) -> list[tuple[str, str]]:
    """下拉框选项：(显示文字, 音色别名)。"""
    return [(f"{alias}：{desc}", alias) for alias, (_, desc) in tts.BACKENDS[backend]["voices"].items()]


def on_backend_change(backend: str):
    """切换后端时，把音色下拉框换成该后端的音色。"""
    return gr.Dropdown(choices=voice_choices(backend), value=tts.BACKENDS[backend]["default"])


def generate(text: str, backend: str, voice: str, speed: float):
    text = (text or "").strip()
    # 出错时不抛异常，而是把原因写进页面下方的信息框，保证用户一定看得到
    if len(text) > MAX_CHARS:
        return None, f"❌ 文本太长（{len(text)} 字），这个 demo 一次最多 {MAX_CHARS} 字。"
    # 每次请求写到独立的临时文件，多人同时使用时互不覆盖
    fd, tmp = tempfile.mkstemp(prefix="tts_", suffix=tts.BACKENDS[backend]["ext"])
    os.close(fd)
    try:
        result = tts.synthesize(text, backend, voice, speed, Path(tmp))
    except tts.TTSError as e:
        Path(tmp).unlink(missing_ok=True)
        return None, f"❌ {e}"
    return str(result["path"]), tts.describe(result)


def build() -> gr.Blocks:
    default_backend = os.getenv("TTS_BACKEND") or "edge"
    if default_backend not in tts.BACKENDS:
        default_backend = "edge"

    with gr.Blocks(title="中文语音生成 demo") as demo:
        gr.Markdown("# 中文语音生成 demo\n输入一段中文，选择音色和语速，点击生成。")
        with gr.Row():
            with gr.Column(scale=3):
                text = gr.Textbox(
                    label="文本",
                    lines=8,
                    max_length=MAX_CHARS,
                    value=(tts.ROOT / "sample_script.txt").read_text(encoding="utf-8").strip(),
                )
                gr.Examples(EXAMPLES, inputs=text, label="示例文本")
            with gr.Column(scale=2):
                backend = gr.Radio(
                    label="后端",
                    choices=[(label, key) for key, label in BACKEND_LABELS.items()],
                    value=default_backend,
                )
                voice = gr.Dropdown(
                    label="音色",
                    info="也可以直接输入该后端的完整音色名",
                    choices=voice_choices(default_backend),
                    value=tts.BACKENDS[default_backend]["default"],
                    allow_custom_value=True,
                )
                speed = gr.Slider(label="语速（倍率）", minimum=tts.SPEED_MIN, maximum=tts.SPEED_MAX, step=0.05, value=1.0)
                button = gr.Button("生成语音", variant="primary")
        audio = gr.Audio(label="生成结果", type="filepath", interactive=False)
        info = gr.Textbox(label="本次合成信息", lines=2, interactive=False)

        backend.change(on_backend_change, inputs=backend, outputs=voice)
        button.click(generate, inputs=[text, backend, voice, speed], outputs=[audio, info])
    return demo


if __name__ == "__main__":
    tts.load_env()
    build().launch()  # 端口可用环境变量 GRADIO_SERVER_PORT 修改，默认 7860
