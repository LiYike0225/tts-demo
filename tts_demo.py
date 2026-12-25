#!/usr/bin/env python3
"""中文语音生成（TTS）最小 demo：一条命令把中文文本变成语音文件，可调语速和音色。

后端：
  edge       默认。微软 Edge 在线神经语音，免费、不需要 API key。
  kokoro     本地开源模型 Kokoro-82M v1.1-zh（ONNX，CPU 即可），离线、不需要 key。
  cosyvoice  阿里云百炼 CosyVoice，需要 DASHSCOPE_API_KEY（可选后端）。

示例：
  python tts_demo.py --text "你好，世界" --out outputs/hello.mp3
  python tts_demo.py --file sample_script.txt --voice yunxi --speed 1.2
  python tts_demo.py --backend kokoro --voice zm_010 --speed 0.9 --text "你好"
  python tts_demo.py --list-voices --backend edge

网页界面见 app.py。
"""
from __future__ import annotations

import argparse
import asyncio
import functools
import os
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SPEED_MIN, SPEED_MAX = 0.5, 2.0  # 三个后端统一用「倍速」：1.0 为正常语速

# ----------------------------------------------------------------------------
# 音色表：短别名 -> (后端里的真实音色 ID, 说明)。--voice 也可以直接传真实 ID。
# ----------------------------------------------------------------------------
EDGE_VOICES = {
    "xiaoxiao": ("zh-CN-XiaoxiaoNeural", "女声，温暖自然，通用（默认）"),
    "xiaoyi": ("zh-CN-XiaoyiNeural", "女声，活泼"),
    "yunxi": ("zh-CN-YunxiNeural", "男声，年轻阳光"),
    "yunyang": ("zh-CN-YunyangNeural", "男声，新闻播报"),
    "yunjian": ("zh-CN-YunjianNeural", "男声，浑厚有激情"),
    "yunxia": ("zh-CN-YunxiaNeural", "男童声"),
    "xiaobei": ("zh-CN-liaoning-XiaobeiNeural", "女声，东北话"),
    "xiaoni": ("zh-CN-shaanxi-XiaoniNeural", "女声，陕西话"),
    "hsiaochen": ("zh-TW-HsiaoChenNeural", "女声，台湾普通话"),
    "hiugaai": ("zh-HK-HiuGaaiNeural", "女声，粤语"),
}
KOKORO_VOICES = {
    "zf_001": ("zf_001", "女声（默认）；zf_001 ~ zf_099 均为女声"),
    "zf_003": ("zf_003", "女声"),
    "zm_009": ("zm_009", "男声；zm_009 ~ zm_100 均为男声"),
    "zm_010": ("zm_010", "男声"),
}
COSYVOICE_VOICES = {
    "longanyang": ("longanyang", "男声，阳光大男孩（默认）"),
    "longanhuan": ("longanhuan_v3", "女声，欢脱元气，支持多种方言"),
    "longxiaochun": ("longxiaochun_v3", "女声，知性积极（仅北京地域）"),
    "longshuo": ("longshuo_v3", "男声，博才干练，新闻播报（仅北京地域）"),
    "longhuhu": ("longhuhu_v3", "女童声"),
}
BACKENDS = {
    "edge": {"voices": EDGE_VOICES, "default": "xiaoxiao", "ext": ".mp3"},
    "kokoro": {"voices": KOKORO_VOICES, "default": "zf_001", "ext": ".wav"},
    "cosyvoice": {"voices": COSYVOICE_VOICES, "default": "longanyang", "ext": ".mp3"},
}


class TTSError(Exception):
    """合成失败时抛出，消息是可以直接展示给用户的中文说明。"""


def resolve_voice(backend: str, voice: str | None) -> str:
    """别名 -> 真实音色 ID；不在别名表里的原样透传，交给后端校验。"""
    cfg = BACKENDS[backend]
    voice = voice or cfg["default"]
    return cfg["voices"].get(voice.lower(), (voice, ""))[0]


# ----------------------------------------------------------------------------
# 后端 1：edge-tts（默认，无需 key）
# ----------------------------------------------------------------------------
def synth_edge(text: str, voice: str, speed: float, out: Path) -> dict:
    import edge_tts

    rate = f"{round((speed - 1) * 100):+d}%"  # 1.2 倍速 -> "+20%"

    async def run() -> float | None:
        first = None
        start = time.perf_counter()
        with out.open("wb") as f:
            async for chunk in edge_tts.Communicate(text, voice, rate=rate).stream():
                if chunk["type"] == "audio":
                    if first is None:
                        first = time.perf_counter() - start
                    f.write(chunk["data"])
        return first

    return {"first_audio_s": asyncio.run(run())}


# ----------------------------------------------------------------------------
# 后端 2：Kokoro-82M v1.1-zh（本地开源模型，无需 key）
# ----------------------------------------------------------------------------
KOKORO_BASE = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/"
KOKORO_FILES = {"model": "kokoro-v1.1-zh.fp16.onnx", "voices": "voices-v1.1-zh.bin"}


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    print(f"首次使用，下载模型文件 {dest.name} ...", file=sys.stderr)

    def hook(blocks: int, block_size: int, total: int) -> None:
        if total > 0:
            done = min(blocks * block_size, total)
            print(f"\r  {done / 1e6:6.1f} / {total / 1e6:.1f} MB", end="", file=sys.stderr)

    urllib.request.urlretrieve(url, tmp, hook)
    print(file=sys.stderr)
    tmp.rename(dest)


@functools.lru_cache(maxsize=1)
def _load_kokoro():
    """加载模型和音素转换器；只加载一次，网页界面连续合成时不用重复等待。"""
    try:
        import contextlib
        import io
        import logging

        import jieba
        import onnxruntime
        from kokoro_onnx import Kokoro
        from misaki import zh
    except ImportError as e:
        raise TTSError(
            f"缺少 kokoro 后端的依赖（{e.name}）。请先运行：pip install -r requirements-kokoro.txt（需要 Python 3.10 ~ 3.12）"
        ) from e

    onnxruntime.set_default_logger_severity(3)  # 屏蔽加载模型时的无害警告
    model_dir = Path(os.getenv("KOKORO_MODEL_DIR") or ROOT / "models")
    paths = {k: model_dir / name for k, name in KOKORO_FILES.items()}
    for p in paths.values():
        if not p.exists():
            _download(KOKORO_BASE + p.name, p)

    kokoro = Kokoro(str(paths["model"]), str(paths["voices"]))
    jieba.setLogLevel(logging.WARNING)
    with contextlib.redirect_stdout(io.StringIO()):  # 屏蔽 misaki 初始化时的提示
        g2p = zh.ZHG2P(version="1.1")
    return kokoro, g2p


def synth_kokoro(text: str, voice: str, speed: float, out: Path) -> dict:
    kokoro, g2p = _load_kokoro()
    import soundfile as sf

    if voice not in kokoro.get_voices():
        raise TTSError(f"kokoro 没有音色 {voice!r}。用 --list-voices --backend kokoro 查看可用音色。")
    phonemes, _ = g2p(text)  # 中文文本 -> 音素（纯中文效果最好，夹杂的英文可能被跳过）
    samples, sample_rate = kokoro.create(phonemes, voice=voice, speed=speed, is_phonemes=True)
    sf.write(str(out), samples, sample_rate)
    return {"duration_s": len(samples) / sample_rate}


# ----------------------------------------------------------------------------
# 后端 3：阿里云百炼 CosyVoice（可选，需要 key；本项目未实际运行验证）
# ----------------------------------------------------------------------------
def synth_cosyvoice(text: str, voice: str, speed: float, out: Path) -> dict:
    api_key = os.getenv("DASHSCOPE_API_KEY")
    workspace = os.getenv("DASHSCOPE_WORKSPACE_ID")
    if not api_key or not workspace:
        raise TTSError(
            "cosyvoice 后端需要环境变量 DASHSCOPE_API_KEY 和 DASHSCOPE_WORKSPACE_ID。\n"
            "请复制 .env.example 为 .env 并填写，或改用无需 key 的后端：edge"
        )
    try:
        import dashscope
    except ImportError as e:
        raise TTSError("缺少 dashscope。请先运行：pip install -r requirements-cosyvoice.txt") from e

    client = dashscope.Client(
        api_key=api_key,
        workspace=workspace,
        region=os.getenv("DASHSCOPE_REGION", "cn-beijing"),
    )
    audio = client.audio.tts.synthesize(
        text,
        model=os.getenv("COSYVOICE_MODEL", "cosyvoice-v3-flash"),
        voice=voice,
        format=out.suffix.lstrip(".") or "mp3",
        rate=speed,  # 官方文档：取值 0.5 ~ 2.0，默认 1.0
    )
    out.write_bytes(audio)
    return {}


SYNTH = {"edge": synth_edge, "kokoro": synth_kokoro, "cosyvoice": synth_cosyvoice}


def load_env() -> None:
    """可选：自动读取项目目录下的 .env。"""
    try:
        from dotenv import load_dotenv

        load_dotenv(ROOT / ".env")
    except ImportError:
        pass


def synthesize(text: str, backend: str = "edge", voice: str | None = None, speed: float = 1.0, out: Path | None = None) -> dict:
    """把文本合成为语音文件。命令行和网页界面共用这一个入口。

    返回 {"path", "backend", "voice", "speed", "chars", "elapsed_s"}，
    另外按后端可能带 "first_audio_s"（首包延迟）或 "duration_s"（音频时长）。
    失败时抛出 TTSError。
    """
    text = (text or "").strip()
    if not text:
        raise TTSError("文本为空")
    if backend not in BACKENDS:
        raise TTSError(f"未知后端 {backend!r}，可选：{', '.join(BACKENDS)}")
    if not SPEED_MIN <= speed <= SPEED_MAX:
        raise TTSError(f"语速需在 {SPEED_MIN} ~ {SPEED_MAX} 之间")

    cfg = BACKENDS[backend]
    voice = resolve_voice(backend, voice)
    out = Path(out) if out else ROOT / "outputs" / f"{backend}_{voice}_{speed:g}x{cfg['ext']}"
    out.parent.mkdir(parents=True, exist_ok=True)

    start = time.perf_counter()
    try:
        info = SYNTH[backend](text, voice, speed, out)
    except TTSError:
        raise
    except Exception as e:  # 网络错误、音色不存在、鉴权失败等
        if out.exists() and out.stat().st_size == 0:
            out.unlink()
        raise TTSError(f"合成失败（{backend}）：{type(e).__name__}: {e}") from e
    if not out.exists() or out.stat().st_size == 0:
        raise TTSError("合成失败：没有收到音频数据。")
    return {
        "path": out,
        "backend": backend,
        "voice": voice,
        "speed": speed,
        "chars": len(text),
        "elapsed_s": time.perf_counter() - start,
        **info,
    }


def describe(result: dict) -> str:
    """把 synthesize() 的结果整理成一行说明。"""
    parts = [
        f"后端 {result['backend']}",
        f"音色 {result['voice']}",
        f"语速 {result['speed']:g}x",
        f"{result['chars']} 字",
        f"总耗时 {result['elapsed_s']:.2f}s",
    ]
    if result.get("first_audio_s") is not None:
        parts.append(f"首包 {result['first_audio_s']:.2f}s")
    if result.get("duration_s"):
        parts.append(f"音频时长 {result['duration_s']:.1f}s")
    return " | ".join(parts)


# ----------------------------------------------------------------------------
# 命令行
# ----------------------------------------------------------------------------
def list_voices(backend: str) -> None:
    cfg = BACKENDS[backend]
    print(f"[{backend}] 内置音色别名（默认 {cfg['default']}）：")
    for alias, (real, desc) in cfg["voices"].items():
        print(f"  {alias:<14}{real:<32}{desc}")
    if backend == "edge":
        print("完整列表（含其他语言）：edge-tts --list-voices，--voice 可直接传完整音色名。")
    elif backend == "kokoro":
        print("模型共 103 个音色（zf_* 女声 / zm_* 男声），--voice 可直接传任意一个。")
    else:
        print("更多系统音色见阿里云百炼文档的 CosyVoice 音色列表，--voice 可直接传音色 ID。")


def main() -> None:
    load_env()
    p = argparse.ArgumentParser(description="中文语音生成 demo：文本 -> 语音文件，可调语速和音色")
    src = p.add_mutually_exclusive_group()
    src.add_argument("--text", help="要合成的文本")
    src.add_argument("--file", type=Path, help="从 UTF-8 文本文件读取要合成的内容")
    p.add_argument("--backend", choices=list(BACKENDS), default=os.getenv("TTS_BACKEND") or "edge")
    p.add_argument("--voice", help="音色别名或后端的真实音色 ID（见 --list-voices）")
    p.add_argument("--speed", type=float, default=1.0, help=f"语速倍率 {SPEED_MIN}~{SPEED_MAX}，默认 1.0")
    p.add_argument("--out", type=Path, help="输出文件路径，默认 outputs/<后端>_<音色>_<语速>x.<扩展名>")
    p.add_argument("--list-voices", action="store_true", help="列出所选后端的音色后退出")
    args = p.parse_args()

    if args.list_voices:
        return list_voices(args.backend)
    if args.file:
        text = args.file.read_text(encoding="utf-8")
    elif args.text:
        text = args.text
    else:
        p.error("请用 --text 或 --file 提供要合成的文本")
    if not SPEED_MIN <= args.speed <= SPEED_MAX:
        p.error(f"--speed 需在 {SPEED_MIN} ~ {SPEED_MAX} 之间")
    if args.backend == "edge" and args.out and args.out.suffix.lower() != ".mp3":
        print("提示：edge 后端输出的是 MP3 数据，建议使用 .mp3 扩展名。", file=sys.stderr)

    try:
        result = synthesize(text, args.backend, args.voice, args.speed, args.out)
    except TTSError as e:
        sys.exit(str(e))
    print("✓ " + result["path"].as_posix())
    print("  " + describe(result))


if __name__ == "__main__":
    main()
