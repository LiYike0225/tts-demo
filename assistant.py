#!/usr/bin/env python3
"""能说话的助手：LLM 流式生成回答，按句切分，边生成边合成边播放。

  用户输入 -> LLM（流式，可调用工具）-> 分句 -> TTS 队列 -> 播放队列

LLM 后端：
  ollama   默认。本地模型（免费、可离线），需要先装 Ollama 并拉取模型。
  claude   Claude API（按量付费，需要登录或 API key）。本项目未实际运行验证。
  echo     不调用任何模型，原样复述输入，用来单独测试语音管线。

示例：
  python assistant.py                              # 进入对话
  python assistant.py --once "现在几点了？"        # 只问一句
  python assistant.py --tts kokoro --voice zm_010  # 换成本地语音模型
  python assistant.py --no-play --save-dir out     # 不出声，只把每句音频存下来

对话中可用的命令：/voice 音色、/speed 倍率、/reset 清空历史、/quit 退出。
说话过程中按 Ctrl+C 可以打断。
"""
from __future__ import annotations

import argparse
import ast
import datetime as dt
import json
import math
import operator
import os
import queue
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Callable, Iterator

import tts_demo as tts

MAX_TOOL_ROUNDS = 5  # 一轮回答里最多连续调用几次工具，防止模型陷入循环


class AssistantError(Exception):
    """可以直接展示给用户的错误。"""


# ----------------------------------------------------------------------------
# 语音设置：工具 set_voice 和命令 /voice、/speed 都改这里
# ----------------------------------------------------------------------------
class VoiceSettings:
    def __init__(self, backend: str, voice: str | None, speed: float):
        self.backend = backend
        self.voice = voice or tts.BACKENDS[backend]["default"]
        self.speed = speed

    def aliases(self) -> list[str]:
        return list(tts.BACKENDS[self.backend]["voices"])

    def describe_current(self) -> str:
        desc = tts.BACKENDS[self.backend]["voices"].get(self.voice.lower(), (None, ""))[1]
        return f"{self.voice}（{desc}）" if desc else self.voice

    def describe_voices(self) -> str:
        return "；".join(f"{a}（{d}）" for a, (_, d) in tts.BACKENDS[self.backend]["voices"].items())


# ----------------------------------------------------------------------------
# 工具：每个工具是 名称 + 说明 + JSON Schema 参数 + Python 函数，两个 LLM 后端共用
# ----------------------------------------------------------------------------
def tool_get_current_time() -> str:
    now = dt.datetime.now()
    weekday = "一二三四五六日"[now.weekday()]
    return f"{now.year}年{now.month}月{now.day}日 星期{weekday} {now.hour:02d}:{now.minute:02d}"


_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow,
    ast.USub: operator.neg, ast.UAdd: operator.pos,
}
_FUNCS = {"sqrt": math.sqrt, "abs": abs, "round": round}


def _eval(node: ast.AST) -> float:
    """只允许数字、四则运算、乘方和少数函数，不用 eval()，避免执行任意代码。"""
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and (abs(right) > 100 or abs(left) > 1e6):
            raise ValueError("乘方的数太大")
        return _OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS and not node.keywords:
        return _FUNCS[node.func.id](*[_eval(a) for a in node.args])
    raise ValueError("只支持数字、加减乘除、乘方、括号，以及 sqrt、abs、round")


def tool_calculate(expression: str) -> str:
    try:
        value = _eval(ast.parse(expression.replace("^", "**").replace("×", "*").replace("÷", "/"), mode="eval").body)
    except ZeroDivisionError:
        return "计算失败：除数不能为零"
    except (ValueError, SyntaxError, TypeError, OverflowError) as e:
        return f"计算失败：{e}"
    return f"{value:.10g}" if isinstance(value, float) else str(value)


_WEATHER_CODES = {
    0: "晴", 1: "大致晴朗", 2: "多云", 3: "阴", 45: "雾", 48: "雾凇", 51: "小毛毛雨", 53: "毛毛雨", 55: "大毛毛雨",
    61: "小雨", 63: "中雨", 65: "大雨", 66: "冻雨", 67: "冻雨", 71: "小雪", 73: "中雪", 75: "大雪", 77: "米雪",
    80: "阵雨", 81: "阵雨", 82: "强阵雨", 85: "阵雪", 86: "强阵雪", 95: "雷阵雨", 96: "雷阵雨伴冰雹", 99: "强雷阵雨伴冰雹",
}


def _get_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=8) as r:
        return json.load(r)


def tool_get_weather(city: str) -> str:
    """用 Open-Meteo 的公开接口查实时天气：免费、不需要 key。"""
    try:
        geo = _get_json(
            "https://geocoding-api.open-meteo.com/v1/search?count=1&language=zh&name=" + urllib.parse.quote(city)
        )
        if not geo.get("results"):
            return f"没有找到城市：{city}"
        place = geo["results"][0]
        data = _get_json(
            "https://api.open-meteo.com/v1/forecast?timezone=auto&forecast_days=1"
            "&current=temperature_2m,weather_code,wind_speed_10m,relative_humidity_2m"
            "&daily=temperature_2m_max,temperature_2m_min"
            f"&latitude={place['latitude']}&longitude={place['longitude']}"
        )
    except Exception as e:  # 网络不通、超时、接口变化
        return f"查询天气失败：{type(e).__name__}"
    cur, daily = data["current"], data["daily"]

    def deg(t: float) -> str:  # 负数写成「零下」，朗读时不会被念成「减」或被跳过
        return f"零下{abs(t):g}度" if t < 0 else f"{t:g}度"

    return (
        f"{place['name']}当前{_WEATHER_CODES.get(cur['weather_code'], '天气未知')}，气温{deg(cur['temperature_2m'])}，"
        f"湿度百分之{cur['relative_humidity_2m']}，风速每小时{cur['wind_speed_10m']:g}公里；"
        f"今天最高{deg(daily['temperature_2m_max'][0])}，最低{deg(daily['temperature_2m_min'][0])}。"
    )


def build_tools(settings: VoiceSettings) -> list[dict]:
    def set_voice(voice: str | None = None, speed: float | None = None) -> str:
        if voice is not None:
            settings.voice = voice
        if speed is not None:
            settings.speed = min(max(float(speed), tts.SPEED_MIN), tts.SPEED_MAX)
        return f"已切换：音色 {settings.voice}，语速 {settings.speed:g} 倍。从下一句话开始生效。"

    return [
        {
            "name": "get_current_time",
            "description": "获取当前的日期、星期和时间。用户问现在几点、今天几号、星期几时调用。",
            "parameters": {"type": "object", "properties": {}, "required": []},
            "fn": tool_get_current_time,
        },
        {
            "name": "calculate",
            "description": "计算一个数学表达式并返回结果。凡是需要算数的问题都调用它，不要心算。",
            "parameters": {
                "type": "object",
                "properties": {"expression": {"type": "string", "description": "数学表达式，例如 (128+72)*3/4 或 sqrt(2)"}},
                "required": ["expression"],
            },
            "fn": tool_calculate,
        },
        {
            "name": "get_weather",
            "description": "查询某个城市当前的天气和今天的最高、最低气温。",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string", "description": "城市名，例如 北京、上海、Tokyo"}},
                "required": ["city"],
            },
            "fn": tool_get_weather,
        },
        {
            "name": "set_voice",
            "description": "更换你自己说话的音色或语速。用户要求换个声音、换男声或女声、说快一点或慢一点时调用。"
            f"可选音色：{settings.describe_voices()}。",
            "parameters": {
                "type": "object",
                "properties": {
                    "voice": {"type": "string", "enum": settings.aliases(), "description": "音色别名"},
                    "speed": {"type": "number", "description": "语速倍率，0.5 到 2.0，1.0 为正常"},
                },
                "required": [],
            },
            "fn": set_voice,
        },
    ]


_JSON_TYPES = {"string": str, "number": (int, float), "integer": int, "boolean": bool}


def run_tool(tools: list[dict], name: str, args: object) -> str:
    """校验模型给的参数后再执行。模型的输出不可信：缺参数、类型不对都返回错误文字让它重试。"""
    tool = next((t for t in tools if t["name"] == name), None)
    if tool is None:
        return f"错误：没有名为 {name} 的工具"
    if not isinstance(args, dict):
        return "错误：参数必须是一个 JSON 对象"
    props = tool["parameters"]["properties"]
    args = {k: v for k, v in args.items() if v is not None}
    for key in tool["parameters"]["required"]:
        if key not in args:
            return f"错误：缺少参数 {key}"
    for key, value in args.items():
        if key not in props:
            return f"错误：未知参数 {key}"
        expected = _JSON_TYPES[props[key]["type"]]
        if isinstance(value, bool) and props[key]["type"] != "boolean" or not isinstance(value, expected):
            return f"错误：参数 {key} 的类型应为 {props[key]['type']}"
        if "enum" in props[key] and value not in props[key]["enum"]:
            return f"错误：参数 {key} 只能是 {'、'.join(props[key]['enum'])} 之一"
    try:
        return str(tool["fn"](**args))
    except Exception as e:
        return f"工具执行失败：{type(e).__name__}: {e}"


# ----------------------------------------------------------------------------
# LLM 后端：统一接口 reply(用户输入) -> 逐段产出回答文字；工具调用在内部完成
# ----------------------------------------------------------------------------
def system_prompt(settings: VoiceSettings) -> str:
    return (
        "你是一个中文语音助手，你的每句回答都会被语音合成后朗读给用户听。\n"
        "因为用户是用耳朵听的，请像面对面聊天那样说话：口语化、简短，一般两三句话说完，除非用户要求详细讲。\n"
        "只输出要朗读的文字：不要用 Markdown、列表、表情符号、括号里的补充说明或网址，"
        "因为这些读出来很奇怪。数字和单位写成适合朗读的形式。\n"
        "需要当前时间、算数、天气时直接调用相应的工具，不要凭印象回答，也不要先说“我帮你查一下”这类话再停下；"
        "要比较多个城市就分别查询。工具返回后，用自然的口语把结果告诉用户。\n"
        f"你现在的音色是 {settings.describe_current()}，语速是 {settings.speed:g} 倍；"
        "用户想换声音或语速时调用 set_voice。用户没问的话，不用主动介绍自己的音色。"
    )


class OllamaChat:
    """本地模型，通过 Ollama 调用。"""

    def __init__(self, model: str, tools: list[dict], system: str, on_tool: Callable[[str, dict, str], None]):
        try:
            import ollama
        except ImportError as e:
            raise AssistantError("缺少 ollama 包。请先运行：pip install -r requirements-assistant.txt") from e
        import httpx  # ollama 包自带的依赖，这里只用来识别「连不上」这类错误

        self._ollama = ollama
        self._httpx = httpx
        self.client = ollama.Client(host=os.getenv("OLLAMA_HOST") or None)
        self.model = model
        self.tools = tools
        self.on_tool = on_tool
        self.messages: list[dict] = [{"role": "system", "content": system}]
        self._specs = [
            {"type": "function", "function": {"name": t["name"], "description": t["description"], "parameters": t["parameters"]}}
            for t in tools
        ]

    def reset(self) -> None:
        del self.messages[1:]

    def reply(self, user_text: str) -> Iterator[str]:
        checkpoint = len(self.messages)
        self.messages.append({"role": "user", "content": user_text})
        try:
            for _ in range(MAX_TOOL_ROUNDS + 1):
                text, calls = "", []
                # 只取 content。带推理的模型会先把思考过程放在 thinking 字段里，这里不朗读；
                # 语音对话要尽快出第一句话，所以默认用不带推理的 instruct 模型
                for chunk in self.client.chat(model=self.model, messages=self.messages, tools=self._specs, stream=True):
                    if chunk.message.content:
                        text += chunk.message.content
                        yield chunk.message.content
                    if chunk.message.tool_calls:
                        calls.extend(chunk.message.tool_calls)
                message: dict = {"role": "assistant", "content": text}
                if calls:
                    message["tool_calls"] = [
                        {"function": {"name": c.function.name, "arguments": dict(c.function.arguments)}} for c in calls
                    ]
                self.messages.append(message)
                if not calls:
                    return
                for call in calls:
                    args = dict(call.function.arguments)
                    result = run_tool(self.tools, call.function.name, args)
                    self.on_tool(call.function.name, args, result)
                    self.messages.append({"role": "tool", "tool_name": call.function.name, "content": result})
            yield "抱歉，这个问题我处理不了。"
        except GeneratorExit:  # 被用户打断：这一轮不计入历史
            del self.messages[checkpoint:]
            raise
        except self._ollama.ResponseError as e:
            del self.messages[checkpoint:]
            if e.status_code == 404:
                raise AssistantError(f"本地没有模型 {self.model}。请先运行：ollama pull {self.model}") from e
            raise AssistantError(f"Ollama 返回错误：{e.error}") from e
        except (self._httpx.TransportError, ConnectionError, OSError) as e:
            del self.messages[checkpoint:]
            raise AssistantError("连不上 Ollama。请先在另一个终端运行：ollama serve") from e


class ClaudeChat:
    """Claude API。按量付费；本项目没有凭据，这个后端未实际运行验证。"""

    def __init__(self, model: str, tools: list[dict], system: str, on_tool: Callable[[str, dict, str], None]):
        try:
            import anthropic
        except ImportError as e:
            raise AssistantError("缺少 anthropic 包。请先运行：pip install -r requirements-assistant.txt") from e
        self._anthropic = anthropic
        # 不传 key：SDK 自己从环境里找凭据（ANTHROPIC_API_KEY，或 ant auth login 登录后的配置）
        self.client = anthropic.Anthropic()
        self.model = model
        self.tools = tools
        self.on_tool = on_tool
        self.system = system
        self.messages: list[dict] = []
        self._specs = [
            {
                "name": t["name"],
                "description": t["description"],
                "input_schema": t["parameters"],
                "eager_input_streaming": True,  # 工具参数边生成边下发；参数由 run_tool 自己校验
            }
            for t in tools
        ]

    def reset(self) -> None:
        self.messages.clear()

    def _request(self) -> dict:
        params: dict = {
            "model": self.model,
            "max_tokens": 16000,
            "system": self.system,
            "tools": self._specs,
            "messages": self.messages,
            # 语音对话优先低延迟：这些模型的思考关不掉，用 effort 控制思考深度
            "output_config": {"effort": "low"},
        }
        if "haiku" not in self.model:
            # 安全分类器拒答时，由服务端自动换一个模型重跑同一个请求（Haiku 不支持）
            params["betas"] = ["server-side-fallback-2026-07-01"]
            params["fallbacks"] = "default"
        return params

    def reply(self, user_text: str) -> Iterator[str]:
        anthropic = self._anthropic
        checkpoint = len(self.messages)
        self.messages.append({"role": "user", "content": user_text})
        json_retries = 0
        try:
            for _ in range(MAX_TOOL_ROUNDS + 1):
                try:
                    with self.client.beta.messages.stream(**self._request()) as stream:
                        for event in stream:
                            if event.type == "text":
                                yield event.text
                        response = stream.get_final_message()
                    json_retries = 0
                except TypeError as e:  # SDK 在发请求前就找不到任何凭据（此时还没有产生费用）
                    raise AssistantError(
                        "没有找到 Claude API 的凭据。请运行 ant auth login，或设置 ANTHROPIC_API_KEY。"
                    ) from e
                except ValueError:  # SDK 解析不了流式下发的工具参数：这一轮重发，最多两次
                    json_retries += 1
                    if json_retries > 2:
                        raise AssistantError("模型连续返回了无法解析的工具参数。")
                    continue

                self.messages.append({"role": "assistant", "content": response.content})
                if response.stop_reason == "pause_turn":
                    continue
                tool_uses = [b for b in response.content if b.type == "tool_use"]
                if response.stop_reason == "refusal":
                    yield "抱歉，这个问题我没办法回答。"
                    return
                if response.stop_reason == "end_turn" or not tool_uses:
                    return
                if response.stop_reason != "tool_use":  # 例如 max_tokens：工具参数可能被截断，不能执行
                    raise AssistantError(f"模型提前停止（{response.stop_reason}），这一轮已丢弃。")
                results = []
                for block in tool_uses:
                    result = run_tool(self.tools, block.name, block.input)
                    self.on_tool(block.name, block.input if isinstance(block.input, dict) else {}, result)
                    results.append({"type": "tool_result", "tool_use_id": block.id, "content": result})
                self.messages.append({"role": "user", "content": results})  # 所有结果放在同一条消息里
            yield "抱歉，这个问题我处理不了。"
        except GeneratorExit:
            del self.messages[checkpoint:]
            raise
        except AssistantError:
            del self.messages[checkpoint:]
            raise
        except anthropic.AuthenticationError as e:
            del self.messages[checkpoint:]
            raise AssistantError("Claude API 凭据无效或缺失。请运行 ant auth login，或设置 ANTHROPIC_API_KEY。") from e
        except anthropic.NotFoundError as e:
            del self.messages[checkpoint:]
            raise AssistantError(f"找不到模型 {self.model}，请检查 CLAUDE_MODEL。") from e
        except anthropic.RateLimitError as e:
            del self.messages[checkpoint:]
            raise AssistantError("Claude API 触发了限流，请稍后再试。") from e
        except anthropic.APIStatusError as e:
            del self.messages[checkpoint:]
            raise AssistantError(f"Claude API 返回错误（{e.status_code}）：{e.message}") from e
        except anthropic.APIConnectionError as e:
            del self.messages[checkpoint:]
            raise AssistantError("连不上 Claude API，请检查网络。") from e


class EchoChat:
    """不调用任何模型：把输入原样分段吐回来，用来单独测试分句、合成、播放这条管线。"""

    def __init__(self, *_, **__):
        pass

    def reset(self) -> None:
        pass

    def reply(self, user_text: str) -> Iterator[str]:
        for i in range(0, len(user_text), 3):
            time.sleep(0.02)
            yield user_text[i : i + 3]


LLM_BACKENDS = {"ollama": OllamaChat, "claude": ClaudeChat, "echo": EchoChat}
LLM_DEFAULT_MODELS = {
    "ollama": lambda: os.getenv("OLLAMA_MODEL") or "qwen3:4b-instruct",
    "claude": lambda: os.getenv("CLAUDE_MODEL") or "claude-opus-5-6",
    "echo": lambda: "",
}


# ----------------------------------------------------------------------------
# 分句：LLM 是一小段一小段吐字的，攒成完整的句子再送去合成
# ----------------------------------------------------------------------------
_SENTENCE_END = "。！？!?；;\n…"
_CLAUSE_END = "，,、：:"
_UNSPEAKABLE = re.compile(r"[*#`_~>|\[\]{}<>]|[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F]")


def clean_for_speech(text: str) -> str:
    """去掉 Markdown 符号和表情，避免被读出来或让 TTS 出错。"""
    text = re.sub(r"(?m)^\s*[-•·]\s+", "", text)  # 行首的列表符号
    return _UNSPEAKABLE.sub("", text).strip()


class SentenceSplitter:
    """喂进文字片段，吐出可以朗读的整句。

    句号、问号、感叹号处一定切；一句话太长（超过 soft_limit 个字）时在逗号处也切，
    这样第一段音频能更早出来。小数点（3.14）和英文句点不切。
    """

    def __init__(self, soft_limit: int = 28):
        self.soft_limit = soft_limit
        self.buffer = ""

    def feed(self, piece: str) -> list[str]:
        self.buffer += piece
        out = []
        while True:
            cut = self._find_cut()
            if cut is None:
                return out
            sentence, self.buffer = clean_for_speech(self.buffer[:cut]), self.buffer[cut:]
            if any(ch.isalnum() for ch in sentence):  # 只有标点的片段不送去合成
                out.append(sentence)

    def flush(self) -> list[str]:
        sentence, self.buffer = clean_for_speech(self.buffer), ""
        return [sentence] if any(ch.isalnum() for ch in sentence) else []

    def _find_cut(self) -> int | None:
        for i, ch in enumerate(self.buffer):
            if ch in _SENTENCE_END:
                j = i + 1  # 把紧跟着的收尾标点（如 ？” 或 。。。）一起带走
                while j < len(self.buffer) and self.buffer[j] in _SENTENCE_END + "”’）)」":
                    j += 1
                if j == len(self.buffer) and ch != "\n":
                    return None  # 后面可能还有收尾标点没到，等下一个片段
                return j
            if ch in _CLAUSE_END and i + 1 >= self.soft_limit:
                if ch == "," and self.buffer[i - 1 : i].isdigit() and self.buffer[i + 1 : i + 2].isdigit():
                    continue  # 1,000 这样的千分位
                return i + 1
        return None


# ----------------------------------------------------------------------------
# 播放器和语音管线
# ----------------------------------------------------------------------------
def find_player() -> list[str] | None:
    """找一个能在命令行播放音频文件的程序。"""
    candidates = [
        ["afplay"],  # macOS 自带
        ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet"],
        ["mpv", "--no-video", "--really-quiet"],
    ]
    return next((c for c in candidates if shutil.which(c[0])), None)


class Speaker:
    """两个后台线程：一个把句子合成为音频，一个按顺序播放。

    合成和播放分开排队，所以播第一句的时候，第二句已经在合成了。
    """

    def __init__(self, settings: VoiceSettings, play: bool = True, save_dir: Path | None = None):
        self.settings = settings
        self.player = find_player() if play else None
        self.dir = Path(save_dir) if save_dir else Path(tempfile.mkdtemp(prefix="assistant_"))
        self.dir.mkdir(parents=True, exist_ok=True)
        self._owns_dir = save_dir is None
        self._text_q: queue.Queue = queue.Queue()
        self._audio_q: queue.Queue = queue.Queue()
        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._epoch = 0  # 每次打断加一；旧 epoch 的句子和音频直接丢弃
        self._count = 0
        self.first_audio_at: float | None = None
        self.errors: list[str] = []
        threading.Thread(target=self._synth_loop, daemon=True).start()
        threading.Thread(target=self._play_loop, daemon=True).start()

    def begin_turn(self) -> None:
        self.first_audio_at = None
        self.errors.clear()

    def say(self, sentence: str) -> None:
        self._text_q.put((self._epoch, sentence))

    def wait(self) -> None:
        """等到已排队的句子全部合成并播完。"""
        self._text_q.join()
        self._audio_q.join()

    def stop(self) -> None:
        """打断：丢掉还没播的内容，并停掉正在播的那一句。"""
        with self._lock:
            self._epoch += 1
            proc = self._proc
        if proc and proc.poll() is None:
            proc.terminate()
        self.wait()

    def close(self) -> None:
        self.stop()
        if self._owns_dir:
            shutil.rmtree(self.dir, ignore_errors=True)

    def _synth_loop(self) -> None:
        while True:
            epoch, sentence = self._text_q.get()
            try:
                if epoch != self._epoch:
                    continue
                self._count += 1
                ext = tts.BACKENDS[self.settings.backend]["ext"]
                out = self.dir / f"{self._count:04d}{ext}"
                try:
                    tts.synthesize(sentence, self.settings.backend, self.settings.voice, self.settings.speed, out)
                except tts.TTSError as e:
                    self.errors.append(str(e))
                    continue
                if self.player is None and self.first_audio_at is None:
                    self.first_audio_at = time.perf_counter()  # 不播放时，以第一句合成完成为准
                self._audio_q.put((epoch, out))
            finally:
                self._text_q.task_done()

    def _play_loop(self) -> None:
        while True:
            epoch, path = self._audio_q.get()
            try:
                if self.player is None:
                    continue
                with self._lock:
                    if epoch != self._epoch:
                        continue
                    # 独立的进程组：Ctrl+C 只打断主程序，由 stop() 来负责停掉播放
                    self._proc = subprocess.Popen(
                        [*self.player, str(path)],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                        start_new_session=True,
                    )
                if self.first_audio_at is None:
                    self.first_audio_at = time.perf_counter()
                self._proc.wait()
            finally:
                self._audio_q.task_done()


# ----------------------------------------------------------------------------
# 一轮对话，以及命令行
# ----------------------------------------------------------------------------
def run_turn(chat, speaker: Speaker, user_text: str, show: Callable[[str], None] = lambda s: print(s, end="", flush=True)) -> dict:
    """问一句、答一句。返回这一轮的延迟数据（秒）。"""
    speaker.begin_turn()
    splitter = SentenceSplitter()
    start = time.perf_counter()
    first_text_at = None
    stream = chat.reply(user_text)
    try:
        for piece in stream:
            if first_text_at is None:
                first_text_at = time.perf_counter()
            show(piece)
            for sentence in splitter.feed(piece):
                speaker.say(sentence)
        for sentence in splitter.flush():
            speaker.say(sentence)
        text_done_at = time.perf_counter()
        speaker.wait()
    except KeyboardInterrupt:
        stream.close()  # 让后端把这一轮从历史里撤掉
        speaker.stop()
        raise
    return {
        "first_text_s": first_text_at - start if first_text_at else None,
        "first_audio_s": speaker.first_audio_at - start if speaker.first_audio_at else None,
        "text_done_s": text_done_at - start,
        "total_s": time.perf_counter() - start,
    }


def format_metrics(m: dict, playing: bool) -> str:
    parts = []
    if m["first_text_s"] is not None:
        parts.append(f"首字 {m['first_text_s']:.2f}s")
    if m["first_audio_s"] is not None:
        parts.append(f"{'首句出声' if playing else '首句合成完'} {m['first_audio_s']:.2f}s")
    parts.append(f"文字生成完 {m['text_done_s']:.2f}s")
    parts.append(f"{'全部播完' if playing else '全部合成完'} {m['total_s']:.2f}s")
    return " | ".join(parts)


def main() -> None:
    tts.load_env()
    p = argparse.ArgumentParser(description="能说话的助手：LLM 流式回答 + 分句语音合成 + 播放")
    p.add_argument("--llm", choices=list(LLM_BACKENDS), default=os.getenv("LLM_BACKEND") or "ollama", help="LLM 后端，默认 ollama")
    p.add_argument("--model", help="模型名，默认 ollama 用 qwen3:4b-instruct，claude 用 claude-opus-5-6")
    p.add_argument("--tts", choices=list(tts.BACKENDS), default=os.getenv("TTS_BACKEND") or "edge", help="语音后端，默认 edge")
    p.add_argument("--voice", help="音色别名或完整音色名")
    p.add_argument("--speed", type=float, default=1.0, help=f"语速倍率 {tts.SPEED_MIN}~{tts.SPEED_MAX}")
    p.add_argument("--once", metavar="文本", help="只问这一句，回答完就退出")
    p.add_argument("--no-play", action="store_true", help="不播放，只合成（配合 --save-dir 保存音频）")
    p.add_argument("--save-dir", type=Path, help="把每句话的音频保存到这个目录")
    args = p.parse_args()
    if not tts.SPEED_MIN <= args.speed <= tts.SPEED_MAX:
        p.error(f"--speed 需在 {tts.SPEED_MIN} ~ {tts.SPEED_MAX} 之间")

    settings = VoiceSettings(args.tts, args.voice, args.speed)
    tools = build_tools(settings)

    def on_tool(name: str, tool_args: dict, result: str) -> None:
        print(f"\n  [工具 {name}({json.dumps(tool_args, ensure_ascii=False)}) -> {result}]", flush=True)

    model = args.model or LLM_DEFAULT_MODELS[args.llm]()
    try:
        chat = LLM_BACKENDS[args.llm](model, tools, system_prompt(settings), on_tool)
    except AssistantError as e:
        sys.exit(str(e))
    speaker = Speaker(settings, play=not args.no_play, save_dir=args.save_dir)
    playing = speaker.player is not None
    if not args.no_play and not playing:
        print("提示：没有找到播放器（afplay / ffplay / mpv），只显示文字、不出声。", file=sys.stderr)

    def turn(user_text: str) -> bool:
        print("助手：", end="", flush=True)
        try:
            metrics = run_turn(chat, speaker, user_text)
        except KeyboardInterrupt:
            print("\n  [已打断]")
            return True
        except AssistantError as e:
            print(f"\n  [出错] {e}")
            return False
        print(f"\n  [{format_metrics(metrics, playing)}]")
        for err in speaker.errors:
            print(f"  [语音合成出错] {err}")
        return True

    try:
        if args.once:
            ok = turn(args.once)
            sys.exit(0 if ok else 1)
        print(f"语音助手已启动（LLM：{args.llm} {model}；语音：{settings.backend} {settings.voice}）。")
        print("输入内容后回车；/voice 音色、/speed 倍率、/reset 清空历史、/quit 退出；说话时按 Ctrl+C 打断。")
        while True:
            try:
                user_text = input("\n你：").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not user_text:
                continue
            if user_text in ("/quit", "/exit", "/q"):
                break
            if user_text == "/reset":
                chat.reset()
                print("  [已清空对话历史]")
            elif user_text.startswith("/voice"):
                name = user_text[6:].strip()
                if name:
                    settings.voice = name
                print(f"  [当前音色 {settings.voice}；可选：{'、'.join(settings.aliases())}]")
            elif user_text.startswith("/speed"):
                try:
                    settings.speed = min(max(float(user_text[6:]), tts.SPEED_MIN), tts.SPEED_MAX)
                except ValueError:
                    pass
                print(f"  [当前语速 {settings.speed:g} 倍]")
            else:
                turn(user_text)
    finally:
        speaker.close()


if __name__ == "__main__":
    main()
