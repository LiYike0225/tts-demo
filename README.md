# 中文语音生成（TTS）小 demo

输入一段中文文本，一条命令生成语音文件，可以调语速、换音色。有命令行和网页界面两种用法，还可以接上 LLM 做成[能说话的助手](#语音助手能说话的-agent)。语音部分有三个可切换的后端：

| 后端 | 是什么 | 需要 key | 本项目是否实际跑过 |
|---|---|---|---|
| `edge`（默认） | 微软 Edge 在线神经语音，通过开源库 edge-tts 调用 | 不需要 | 跑过，`outputs/` 里有 3 个示例 |
| `kokoro` | 本地开源模型 Kokoro-82M v1.1-zh（ONNX，CPU 即可） | 不需要 | 跑过，`outputs/` 里有 2 个示例 |
| `cosyvoice` | 阿里云百炼 CosyVoice（中文音质更好的付费 API） | 需要 | **未实际运行验证**（没有 key），只核对过 SDK 的函数签名 |

## 快速开始（默认后端，不需要任何 key）

需要 Python 3.10 及以上，联网。

```bash
cd tts-demo
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python tts_demo.py --text "你好，这是我的语音生成小项目。"
```

生成的文件在 `outputs/` 下，终端会打印路径、耗时和首包延迟。用示例文案生成一段 30 秒左右的语音：

```bash
python tts_demo.py --file sample_script.txt
```

## 网页界面

不想用命令行的话，可以起一个本地网页：文本框、后端选择、音色下拉框、语速滑块，生成后直接在页面里播放和下载。

```bash
pip install -r requirements-web.txt
python app.py
```

然后在浏览器打开 http://127.0.0.1:7860 。按 `Ctrl+C` 停止。想在网页里用 kokoro 或 cosyvoice 后端，需要先按下面对应小节装好它们的依赖；没装或没配 key 时，页面下方的信息框会给出原因。

## 语音助手：能说话的 agent

`assistant.py` 把语音合成接到了一个 LLM agent 上：你打字提问，它一边生成回答一边朗读出来。

```
你的输入 → LLM（流式输出，可调用工具）→ 按句切分 → 语音合成队列 → 播放队列
```

- **边生成边说**：不等整段回答写完，第一句话生成出来就送去合成；播第一句的时候，第二句已经在合成了。
- **会用工具**：查当前时间、算数、查天气（Open-Meteo 公开接口，不需要 key），还能换自己的音色和语速（对它说「换成男声，说快一点」）。
- **可以打断**：说话过程中按 `Ctrl+C`，立刻停止播放，回到输入。
- **每轮显示延迟**：首字、首句出声、全部播完各用了多久。

### 运行（默认用本地模型，免费）

默认的 LLM 是通过 [Ollama](https://ollama.com) 运行的本地模型 `qwen3:4b-instruct`（约 2.5 GB），不需要任何 key，不产生费用。

1. 安装 Ollama（macOS 用 Homebrew；其他系统见 Ollama 官网）并下载模型：

```bash
brew install ollama
```

```bash
ollama serve
```

另开一个终端：

```bash
ollama pull qwen3:4b-instruct
```

2. 安装依赖并启动：

```bash
pip install -r requirements-assistant.txt
python assistant.py
```

只问一句就退出：

```bash
python assistant.py --once "北京现在天气怎么样？"
```

常用参数：`--tts kokoro` 换成本地语音模型（配合本地 LLM 可以完全离线），`--voice`、`--speed` 设初始音色和语速，`--no-play --save-dir 目录` 不出声、只把每句音频存下来，`--model` 换别的 Ollama 模型。对话中可以输入 `/voice 音色`、`/speed 倍率`、`/reset`、`/quit`。

注意选不带推理（thinking）的模型。带推理的模型会先想十几秒才开口，例如 `qwen3:4b` 在本机实测要 34 秒才出第一个字，不适合语音对话。

### 本机实测（Apple M3 Pro，qwen3:4b-instruct + edge 语音）

| 问题 | 首字 | 首句出声 | 说明 |
|---|---|---|---|
| 「你好呀」 | 0.06 秒 | 约 1.5 秒 | 直接回答 |
| 「现在几点？」 | 0.6 秒 | 约 2.6 秒 | 调用 `get_current_time` |
| 「128 加 72 再乘以 3」 | 0.8 秒 | 约 2.3 秒 | 调用 `calculate` |
| 「今天上海和东京哪个更冷？」 | 约 7 秒 | 约 8 秒 | 调用两次 `get_weather`，时间主要花在天气接口上 |

模型刚加载时第一轮会多等几秒。首字到出声之间的 1.5 ~ 2 秒是 edge 在线合成一句话的时间。

4B 的小模型偶尔会答非所问或漏掉工具调用，这是模型能力的限制，换更大的本地模型或 Claude 会好很多。

### 可选：用 Claude 作为 LLM（按量付费，未实际运行验证）

```bash
python assistant.py --llm claude
```

- **会产生费用**：Claude API 按 token 计费，和 claude.ai 的订阅是分开的。默认模型 `claude-opus-5-6` 的价格是每百万 token 输入 4 美元、输出 20 美元，一轮简短对话大约 1 美分；用环境变量 `CLAUDE_MODEL=claude-haiku-5-5` 可以换成便宜约 40 倍的模型。
- **凭据**：`ant auth login`（浏览器登录 Claude Console，不用创建 key），或设置 `ANTHROPIC_API_KEY`。ant CLI 的安装见 https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
- `claude-opus-5-6` 要求账号保留 30 天数据，零数据保留（ZDR）的组织用不了。
- 这个后端按官方 Python SDK（anthropic 2.25）的流式工具调用写法实现，核对过参数名，也测过「没有凭据时给出提示」，但因为没有凭据，**没有真正调用过 Claude**。

用 `--llm echo` 可以不调用任何模型、只测试分句和语音管线。

## 调语速和音色

语速用 `--speed`，是倍率，范围 0.5 ~ 2.0，默认 1.0，三个后端通用。音色用 `--voice`，可以写短别名，也可以写后端的完整音色名。

```bash
# 男声 + 1.2 倍速
python tts_demo.py --file sample_script.txt --voice yunxi --speed 1.2

# 新闻播报男声 + 0.85 倍速，指定输出文件名
python tts_demo.py --file sample_script.txt --voice yunyang --speed 0.85 --out outputs/news.mp3

# 查看某个后端的音色
python tts_demo.py --list-voices
python tts_demo.py --list-voices --backend kokoro
```

`edge` 后端内置的中文音色别名：

| 别名 | 完整音色名 | 特点 |
|---|---|---|
| `xiaoxiao`（默认） | zh-CN-XiaoxiaoNeural | 女声，温暖自然 |
| `xiaoyi` | zh-CN-XiaoyiNeural | 女声，活泼 |
| `yunxi` | zh-CN-YunxiNeural | 男声，年轻阳光 |
| `yunyang` | zh-CN-YunyangNeural | 男声，新闻播报 |
| `yunjian` | zh-CN-YunjianNeural | 男声，浑厚 |
| `yunxia` | zh-CN-YunxiaNeural | 男童声 |
| `xiaobei` / `xiaoni` | 辽宁 / 陕西方言 | 女声，方言 |
| `hsiaochen` / `hiugaai` | zh-TW / zh-HK | 台湾普通话 / 粤语 |

## 可选后端一：本地开源模型 Kokoro（不需要 key，可离线）

这个后端需要 **Python 3.10 ~ 3.12**（依赖 misaki-fork 目前没有 3.13 的安装包，实测 3.13 装不上）。如果你默认的 `python3` 是 3.13，用 3.11 或 3.12 重建虚拟环境：

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt -r requirements-kokoro.txt
python tts_demo.py --backend kokoro --file sample_script.txt --voice zm_010 --speed 1.2
```

第一次运行会自动下载两个模型文件到 `models/`（共约 220 MB），之后可以断网使用。音色共 103 个，`zf_*` 是女声，`zm_*` 是男声。输出为 WAV。纯中文文本效果最好，夹杂的英文单词可能被跳过。

## 可选后端二：阿里云 CosyVoice（需要 key，未实际运行验证）

```bash
pip install -r requirements-cosyvoice.txt
cp .env.example .env
```

然后在 `.env` 里填 `DASHSCOPE_API_KEY` 和 `DASHSCOPE_WORKSPACE_ID`（都在阿里云百炼控制台获取），再运行：

```bash
python tts_demo.py --backend cosyvoice --file sample_script.txt --voice longanhuan --speed 1.1
```

key 只从环境变量或 `.env` 读取，代码里没有硬编码，`.env` 已写进 `.gitignore`。

这部分代码按 2026 年 12 月的官方文档（`dashscope.Client(...).audio.tts.synthesize(...)`）编写，并在本机用 dashscope 2.1.7 核对过参数名，但因为没有 key，**没有真正发起过请求**。第一次用时如果报错，先检查业务空间 ID、地域和音色名。

## 方案对比（2026 年 12 月核实）

价格和模型名来自各家官网或文档的搜索结果，核实日期 2026-12-25。标「未核实」的是没能在官方页面上确认的数字。音质一栏是公开评价加我的判断，不是盲测结果。

| 方案 | 成本 | 中文支持 | 音质 | 延迟 | 备注 |
|---|---|---|---|---|---|
| **edge-tts**（本项目默认） | 免费，无需 key | 好：普通话 6 个音色，另有东北话、陕西话、粤语、台湾普通话 | 神经语音，播报类很自然，情感表现一般 | 本机实测首包 1 ~ 3 秒，30 秒音频总耗时 3 ~ 10 秒 | 非官方接口（复用 Edge 浏览器的朗读服务），没有 SLA，微软可能随时调整，适合 demo 和个人项目，不适合商用 |
| **Kokoro-82M v1.1-zh**（本项目可选） | 免费，本地运行 | 可用：103 个中文音色，不支持声音克隆 | 清晰但略机械，明显不如大模型 | 本机（Apple Silicon，CPU）实测 26 秒音频约 8 秒，其中约 2 秒是加载模型 | 模型仅 82M 参数，可离线；Kokoro 标注为 Apache 2.0，zh 权重的许可证未核实 |
| **阿里云 CosyVoice**（本项目可选） | cosyvoice-v3-plus 2 元/万字符，v3.5-plus 1.5 元/万字符，v3.5-flash 0.8 元/万字符；v3-flash 价格未核实；新用户免费额度（一说 1 万字符、90 天）未核实 | 最强：普通话加十多种方言，可用自然语言指令控制语气 | 中文自然度和情感在几家里最好 | 支持流式；具体首包延迟未核实 | v3.5 系列没有系统音色，只能用克隆或设计的音色，所以 demo 默认用 v3-flash |
| MiniMax Speech 2.8 | speech-2.8-turbo 60 美元/百万字符，speech-2.8-hd 100 美元/百万字符；免费额度未核实 | 好 | 高，情感丰富 | 未核实 | 国际站价格；国内站价格未核实 |
| ElevenLabs | 免费档每月 10,000 credits（1 字符 = 1 credit，约 10 分钟音频），免费档不含商用授权；付费从每月约 5 ~ 6 美元起（具体数字未核实） | 支持（Flash v2.5 的语言列表含中文），中文音色和口音不如国内厂商 | 英文顶级，中文偏「外国人说中文」 | Flash v2.5 官方称约 75 ~ 100 毫秒 | 需要注册；免费额度够做 demo |
| Azure AI Speech | 免费档 F0 每月 50 万字符神经语音；付费单价未核实 | 好（edge-tts 用的就是同一批音色，官方接口还支持更多音色和 SSML 风格） | 同 edge，另有 HD 音色 | 未核实 | 想把 edge 后端换成有 SLA 的正式服务时的首选 |
| OpenAI TTS（gpt-4o-mini-tts、tts-1） | gpt-4o-mini-tts：文本输入 0.60 美元、音频输出 12 美元 / 百万 token | 支持，但音色针对英文优化 | 好 | 未核实 | **不建议新项目使用**：官方文档写明这三个模型已弃用，2027-01-06 关停，之后要迁移到 Realtime API |
| Google Gemini TTS | 预览版，不同页面的型号和价格互相矛盾，未核实 | 未核实 | 未核实 | 未核实 | 预览阶段，限流较严 |

### 为什么这样选

1. **默认用 edge-tts**：唯一同时满足「免费、不用注册、中文自然、一行 pip 就能装」的方案，看作品集的人克隆下来就能跑。
2. **加一个本地开源后端 Kokoro**：证明不依赖任何云服务也能跑，而且体积小到普通笔记本 CPU 就够。更大的开源模型（CosyVoice 3、IndexTTS2 等）中文效果更好，但基本需要 GPU，不适合「最小 demo」。
3. **付费后端选 CosyVoice 而不是 OpenAI**：中文是它的强项，按量计费便宜；而 OpenAI 的语音接口再过十几天就要关停。

如果之后想要更好的中文音质，申请一个百炼的 key 切到 `cosyvoice` 后端即可，命令行参数不用变。

## 文件说明

| 文件 | 作用 |
|---|---|
| `tts_demo.py` | 核心代码：命令行入口加三个后端 |
| `app.py` | 网页界面（Gradio），复用 `tts_demo.py` 里的合成函数 |
| `assistant.py` | 语音助手：LLM agent（工具调用）加流式分句朗读 |
| `requirements.txt` | 默认后端的依赖 |
| `requirements-web.txt` | 网页界面的依赖 |
| `requirements-assistant.txt` | 语音助手的依赖 |
| `requirements-kokoro.txt` / `requirements-cosyvoice.txt` | 两个可选后端的依赖 |
| `.env.example` | 环境变量模板 |
| `sample_script.txt` | 30 秒左右的中文示例文案 |
| `outputs/` | 已生成的示例音频 |
| `models/` | Kokoro 模型文件（自动下载，不进 git） |

## 示例音频

都是用 `sample_script.txt` 生成的：

| 文件 | 后端 | 音色 | 语速 | 时长 |
|---|---|---|---|---|
| `outputs/edge_zh-CN-XiaoxiaoNeural_1x.mp3` | edge | 晓晓（女） | 1.0x | 31.9 秒 |
| `outputs/edge_zh-CN-YunxiNeural_1.2x.mp3` | edge | 云希（男） | 1.2x | 25.6 秒 |
| `outputs/edge_zh-CN-YunyangNeural_0.85x.mp3` | edge | 云扬（男，播报） | 0.85x | 34.1 秒 |
| `outputs/kokoro_zf_001_1x.wav` | kokoro | zf_001（女） | 1.0x | 26.2 秒 |
| `outputs/kokoro_zm_010_1.2x.wav` | kokoro | zm_010（男） | 1.2x | 24.0 秒 |

## 录制展示的建议

1. 终端里先运行 `python tts_demo.py --list-voices`，让观众看到可选音色。
2. 用默认音色跑一遍 `sample_script.txt`，播放。
3. 换 `--voice yunxi --speed 1.2` 再跑一遍，对比播放。
4. 想突出「可离线」的话，再加一段 `--backend kokoro`。

macOS 上播放：`afplay outputs/edge_zh-CN-XiaoxiaoNeural_1x.mp3`
