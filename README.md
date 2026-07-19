# Music Assistant

面向 macOS 的本地中文音乐语音助手。项目已推进至阶段四：除文本聊天、搜索、播放控制与持久化偏好外，
还支持麦克风端点检测、FSMN-VAD、SenseVoiceSmall ASR、MiniMax 流式 TTS、音乐 ducking，以及带
AEC 与播报打断的连续语音模式。

核心链路：

```text
文本或麦克风输入 -> 本地规则路由 / Gemini 受限工具调用
-> 网易云 API -> MPV 播放 -> SQLite 记忆
```

## 阶段一目标

- 在终端用中文与助手对话。
- 搜索 → 播放 → 暂停 / 继续 / 上下首 → 设置音量 → 查看队列 → 显式偏好保存。
- 同一 session 内的短期多轮上下文。
- 跨 session 的长期偏好（基于 user_id）。
- 显式遗忘单项偏好（按精确 value 匹配）。
- HTTP API 和 CLI 两种方式验证业务闭环。

能力示例：

```text
用户> 我喜欢周杰伦
助手> 记住了，你喜欢周杰伦。
用户> 忘记我喜欢周杰伦
助手> 好的，已经忘记你关于周杰伦的偏好。
```

记忆管理范围说明：

- 阶段一只支持按精确偏好值删除，例如 `忘记我喜欢周杰伦` 会删除
  `value = "周杰伦"` 的全部记录（跨 `kind` 桶），不会误删相似名称
  （如"周杰伦现场版"或"最喜欢周杰伦"），也不会影响其他用户。
- 阶段一不支持一句话清空全部记忆，例如 `清空我的记忆` /
  `删除全部偏好` / `什么都别记了` 都会作为普通 CHAT 处理。
- 完整的记忆查询、批量删除和管理属于阶段三。

## 当前限制

- 用户登录 / Cookie 管理 / VIP 解锁。
- 唤醒词、流式 ASR 与浏览器端界面。
- 地瓜 X5 部署。
- 一句话清空所有偏好。
- Redis / PostgreSQL / Docker / LangChain / LlamaIndex。
- 中文数字（"百分之三十"）音量解析。

## 环境要求

- Python 3.11+（开发机为 macOS + Python 3.14）。
- mpv: `brew install mpv`。
- 可选：本机或局域网运行 `api-enhanced` 服务（默认 `MUSIC_API_BASE_URL=http://127.0.0.1:3000`）。

## 安装

```bash
cd music-agent
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
# 使用麦克风、ASR、AEC 或语音窗口时：
pip install -e ".[dev,voice]"
```

### 网易云 API 服务

本仓库的 music-agent 历史位于 `master`、`phase2-voice`、`phase-3-conversation-memory` 与
`phase-4-audio-engineering` 分支；网易云 API 服务的完整历史位于独立的 `api-enhanced` 分支。

```bash
git switch api-enhanced
npm install
npm start
```

服务默认监听 `http://127.0.0.1:3000`。切回音乐助手开发分支后，再按下方说明启动 Python 应用。

## 配置

```bash
cp .env.example .env
```

`.env` 中至少需要设置：

```text
LLM_PROVIDER=gemini
GEMINI_API_KEY=your-key
GEMINI_MODEL=gemini-3.5-flash     # 或其他 google-genai 支持的模型
```

- `GEMINI_MODEL` 完全由环境变量决定，业务代码不硬编码任何模型名。
- `MUSIC_PROVIDER=mock` 时不需要任何上游服务；`=api_enhanced` 时需要 `MUSIC_API_BASE_URL` 可达。

## 启动方式

### 1. CLI（直接对话）

```bash
python -m app.cli
```

CLI 内置命令：`/help`、`/state`、`/new`、`/quit`。`Ctrl+C` 优雅退出。

### 2. HTTP 服务

```bash
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

调用示例：

```bash
curl -s http://127.0.0.1:8000/health | python3 -m json.tool

curl -s -X POST http://127.0.0.1:8000/v1/chat \
  -H 'Content-Type: application/json' \
  -d '{"user_id":"u1","session_id":"s1","text":"搜索周杰伦"}'

curl -s http://127.0.0.1:8000/v1/sessions/s1/playback | python3 -m json.tool
```

## 测试与静态检查

```bash
pytest -q
ruff check .
```

端到端 smoke（Mock 模式，不需要 Gemini key）：

```bash
python scripts/smoke_test.py
```

输出 `PHASE 1 TEXT BUSINESS LOOP: PASS` 即代表业务闭环通过。

## 项目结构

```
app/
  main.py             FastAPI 入口 + lifespan
  cli.py              CLI 入口
  config.py           pydantic-settings
  schemas.py          Intent / TrackDTO / ChatRequest/Response
  orchestrator.py     单一业务入口
  intent_router.py    规则优先的意图路由
  conversation.py     （通过 ConversationRepository 提供）
  db.py               SQLite 初始化
  memory.py           仓库构建
  llm/                ChatLLM 接口 + FakeChatLLM + GeminiChatLLM
  music/
    provider.py       MusicProvider 抽象
    mock_provider.py  MockMusicProvider
    api_enhanced_provider.py  上游 adapter（含真实映射）
    player.py         MpvPlayer (JSON IPC) + FakePlayer
    service.py        MusicService（全局单播放器状态）
    music_provider_factory.py
  repositories/
    conversation_repository.py
    preference_repository.py
tests/                pytest 测试
docs/                 验收 + 上游映射
scripts/smoke_test.py
```

## 责任划分与 CHAT 安全护栏

- 本地规则优先处理暂停、继续、上一/下一首、音量、序号选择、历史查询等高置信控制；所有带音乐内容的播放请求由 Gemini 的受限 function calling 结构化解释。模型只能请求声明的工具，不能访问 MPV、URL、shell、用户 ID 或 session ID。
- 实际音乐动作始终由本地 Orchestrator 和 MusicService 执行。`play_artist` 只从 `artists` 精确匹配的候选中自动播放第一首；`play_song` 分别支持精确歌名和严格歌手+歌名；慢节奏、安静、适合睡觉等场景推荐使用最接近的 `browse_catalog` 分类，而“他的某首歌”使用本地曲库搜索。每次成功播放会保存该 Session 的结构化请求范围，因此“放首周杰伦的歌”后说“换首别的/再换一首”会在周杰伦的可播作品中排除当前曲目和本会话已播曲目；不会从合作曲目的多位歌手反推范围。模型只看到临时 `catalog-N` 引用、歌名、歌手和专辑，随后从这些引用中选择。语义推荐选 3～5 个引用，本地播放第一个 URL 已验证的候选；指代点歌必须声明并严格匹配歌手和歌名。两次曲库检索仍无候选时，本地直接返回未找到可播放歌曲，不再发起第三次模型调用。
- CHAT 回复包含虚假播放宣称（如「正在播放」「为你播放」「马上播放」等）时，系统会替换为未执行提示，不会让 LLM 的幻觉回复到达用户。
- 只有一个本地 MPV 播放器，因此当前曲目、队列、播放状态和音量为全局共享，最后一个操作生效；对话、偏好、播放历史和推荐指代仍按 user/session 隔离。
- 播放队列是实际成功启动歌曲的时间线，不是搜索列表：搜索仅支持“播放第 N 首”，每次成功点播才追加队列；回退后点播新歌会截断未来分支，上一首/下一首只在该时间线移动。
- Gemini 3.5 Flash 使用 `ThinkingLevel.MINIMAL` 并关闭 `include_thoughts`，避免隐藏思考消耗 `max_output_tokens` 预算并导致短回复截断。
- 语音 CLI 每轮编排结束会输出 `Turn completed: ... llm_invoked=<true/false> llm_calls=<n>`；模型调用另记录 `chat`、`music_tool`、`catalog_selection` 模式，不记录用户原文。
- 直接点歌不再播放上游搜索响应的原始首条：`play_song` 只允许规范化精确歌名或严格歌手+歌名，`play_artist` 才允许 `artists` 精确匹配的首个可播候选。因此“播放周杰伦的歌”不会因曲库存在《周杰伦的歌》而播放其他歌手。场景描述交给曲库工具链处理。
- “推荐一首慢节奏、安静点的歌”“播放适合睡觉的音乐”等场景表达不会落到热歌榜；语音转写的“放放一首他的 X”会保守归一为“放一首他的 X”，再进入严格指代播放。
- 用户明确说「播放某歌手的某首歌」时，系统严格校验 TrackDTO.artists 字段；只有歌手精确匹配（忽略大小写与首尾空白）才会播放，找不到时返回「没有找到X演唱的《Y》」并拒绝静默换歌。受版权限制时同样明确提示，而不是落给用户一首 Lucky小爱或钢琴版的同名翻唱。

## 故障排查

| 症状                                          | 原因 / 解决办法                                            |
|----------------------------------------------|------------------------------------------------------------|
| `未找到 mpv，请先执行 brew install mpv`         | 播放器二进制缺失；安装 `mpv` 或设置 `MPV_BINARY` 指向可执行文件 |
| `聊天服务暂时不可用`                            | `GEMINI_API_KEY` 为空或模型名错误；检查 `.env` 并查看启动日志 |
| `Gemini 调用失败: 404 NOT_FOUND`              | `GEMINI_MODEL` 不是 google-genai 支持的模型；改成 `gemini-3.5-flash` 等已验证模型 |
| `音乐服务暂时不可用`                            | `MUSIC_PROVIDER=api_enhanced` 但上游不可达；检查 `MUSIC_API_BASE_URL` 或暂时切回 `mock` |
| `「xxx」当前不可播放`                          | 歌曲没有可播放 URL（VIP / 无版权）；换一个搜索词即可 |
| CLI / API 输出 `Traceback...`                | 提交 bug；本项目在任何业务路径都应返回友好中文错误，不会泄露堆栈 |

## 当前局限

- Phase 1 不实现登录，所有音乐元数据来自上游公开接口，无登录权限的内容将拿不到 URL。
- mpv 通过 JSON IPC 控制；播放失败不会拖垮 API 进程，但当前播放的曲目状态仅在内存中，重启后丢失。
- 偏好只保存用户明确表达的内容（"我喜欢 X" / "我不喜欢 X"），不会自动推断。

## 阶段二语音诊断链路

阶段二第一批只实现麦克风 → 重采样 → VAD → SenseVoice 文字识别，不接 Orchestrator、不播放音乐、不调用 Gemini、不做 TTS。

### 安装

```bash
brew install portaudio ffmpeg
source ~/venvs/music-agent-phase2/bin/activate
pip install -e ".[dev,voice]"
```

### 配置示例

```env
VOICE_INPUT_DEVICE=1
VOICE_CAPTURE_SAMPLE_RATE=24000
VOICE_ASR_SAMPLE_RATE=16000
VOICE_ASR_DEVICE=cpu
VOICE_VAD_MODEL=fsmn-vad
VOICE_ASR_MODEL=iic/SenseVoiceSmall
VOICE_LANGUAGE=zh
VOICE_VAD_PADDING_MS=200
```

### 诊断命令

```bash
python -m app.voice_cli --once
python -m app.voice_cli --once --duration 4 --device 1
```

CLI 仅输出识别文字，**不执行任何音乐动作**。未检测到语音时退出码 2。

### 助手模式

```bash
python -m app.voice_cli --assistant
```

`--once`、`--assistant` 与 `--continuous` 三者互斥，必须选择其一；缺失或同时给多个都被 argparse 拒绝。

助手模式是 push-to-talk 循环：

- 按回车录制一次语音；
- `voice_cli` 把识别文字规范化（去首尾空白、剥离句末 `。！？.!?` 标点 run，保留 `A.I.` 这类内部缩写的 `.`）后送进 `ApplicationRuntime.orchestrator`；
- 播放指令的歌曲**不会**在当轮之后立刻关掉 —— `Runtime` 和 MPV 一直活到 `/quit` 或 `Ctrl+C`；
- 单轮 `NoSpeechDetected` / `VoiceASRFailure` / `VoiceError` / `Orchestrator` 异常只打印一行提示，循环继续；
- `Runtime` 启动失败（`build_application_runtime` 抛错）才返回 `EXIT_STARTUP_ERROR = 7`。

CLI 命令：

| 命令 | 行为 |
|------|------|
| 按回车 | 录制一次 |
| `/help` | 显示帮助 |
| `/state` | 调用 `orchestrator.playback` 并打印 |
| `/new` | 切换 session_id，长期偏好按 user_id 共享 |
| `/quit` | 退出，调用 `runtime.close()` |

### 持续语音模式（阶段四首版）

```bash
python -m app.voice_cli --continuous
```

### 原生语音窗口

macOS 可使用一个小型原生窗口启动现有的连续语音助手。窗口不单独占用音频设备：它启动
`app.voice_cli --continuous`，监听同一条麦克风输入与统一 mixer 扬声器输出，并将真实音量
渲染为声场动画。

启动前可在窗口内选择麦克风与扬声器；所选设备在下一次点击“启动连续语音”时传入连续模式。窗口会显示
最新识别文本，设备切换不会中断已在运行的 AEC/混音会话。

```bash
/usr/bin/python3 -m app.voice_gui
```

系统 Python 只作为原生 AppKit 窗口的启动器；窗口首次启动时用 macOS `clang` 编译到 `/tmp`，
不依赖 Tk。实际语音子进程优先使用项目 `.venv/bin/python`，其次使用
`~/venvs/music-agent-phase2/bin/python`。如有自定义环境，可设置
`MUSIC_AGENT_VOICE_PYTHON=/path/to/python` 后再启动窗口。

该模式不使用唤醒词。模型和运行时初始化完成后，按一次空回车，助手播放一次开始提示音，随后持续执行：

```text
监听一句 -> 自动端点结束 -> VAD / ASR -> Orchestrator -> TTS 播报（可打断）-> 自动重新监听
```

- 连续模式使用统一 48kHz mixer；MPV 音乐和 MiniMax TTS 的实际混音帧同时作为 WebRTC AEC reference；
- 声卡以 50ms 块稳定输出，内部仍保持 10ms AEC 帧；音乐和 TTS 起播前各预缓冲 100ms，降低欠载和流式重采样边界杂音；
- 播报首个 PCM 到达后并发监听；近讲门确认约 `150ms` 开口后清空 TTS 并关闭当前 MiniMax HTTP 流；
- 被打断回复直接丢弃，同一段录音继续采集到静音，经 VAD/ASR 后作为下一轮输入；
- 仅支持 `Ctrl+C` 退出；开始后不支持文本输入、`/new`、`/state` 或 `/quit`；
- 使用只针对连续模式的严格近讲门：起始与最小有效语音均为 `150ms`、绝对 RMS 阈值 `0.018`、自适应噪声门 `3.5x`，
  用于降低电视、旁人说话、系统通知、耳机线摩擦和键盘敲击造成的误触发；
- 未通过起始门时静默重试，不调用 ASR、Orchestrator 或 TTS，默认也不归档 WAV；校准时可临时设
  `VOICE_CONTINUOUS_SAVE_REJECTED_CAPTURE=true`，终端会显示拒绝原因与输入 WAV 路径，可回听被拒绝的原始/处理后音频；
- 已确认开口但 VAD/ASR 失败时输出一行错误后继续监听，保留该录音用于诊断；麦克风或语音依赖不可用时退出；
- 扬声器外放已接入 AEC 与播报打断，但仍需在真实设备上校准 `VOICE_AEC_DELAY_MS`；仅消除本应用的音乐和 TTS。

上述阈值由 `.env` 中的 `VOICE_CONTINUOUS_ENDPOINT_START_SPEECH_SECONDS`、
`VOICE_CONTINUOUS_ENDPOINT_ENERGY_THRESHOLD`、`VOICE_CONTINUOUS_ENDPOINT_NOISE_MULTIPLIER` 控制，默认值分别为
`0.15`、`0.018`、`3.5`，不会影响 `--assistant`。环境声仍误触发时，优先逐步提高连续模式专用的能量阈值或连续时长；
近讲语音被漏掉时再逐步降低。

扬声器打断验收：

```bash
source ~/venvs/music-agent-phase2/bin/activate
python -m app.voice_cli --continuous \
  --user-id barge-test --session-id speaker-barge-1
```

1. 让助手完整播报，自己不说话：TTS 不应被自身回声或音乐误打断。
2. 播报中近讲说“暂停”：确认开口后 TTS 应快速停止，同一句录音最终执行暂停。
3. 播报中说“换一首”：旧回复不得补播，新指令只执行一次并真实换歌。
4. 播报中轻咳、敲键盘或保持环境声：未通过严格近讲门时 TTS 应继续。
5. 播放确认语被打断：ducking 与临时暂停应恢复，新指令随后生效。

若扬声器回声仍触发近讲门，先以 `10ms` 为步长调整 `VOICE_AEC_DELAY_MS`；再逐步提高
`VOICE_CONTINUOUS_ENDPOINT_ENERGY_THRESHOLD` 或
`VOICE_CONTINUOUS_ENDPOINT_START_SPEECH_SECONDS`。输入或输出设备变化后应重新启动并校准。

“放首歌 / 放一首歌 / 给我放首歌”会直接播放本地已验证的泛播放候选；“放首轻快点的歌”等明确风格
条件会走本地验证的条件播放链路，不会把“歌”或“轻快点的歌”当作曲名搜索。

退出码：

- `0` 正常；
- `2` `--once` 无语音；
- `3` 配置错误；
- `4` 缺少依赖；
- `5` 设备错误；
- `6` 运行时错误；
- `7` `Runtime` 启动失败。

### 说明

- 蓝牙麦克风直接 16 kHz 质量差；当前固定 24 kHz 采集后软件重采样到 16 kHz。
- SenseVoiceSmall 在当前机器 CPU 推理约 0.4 秒/短句。
- MPS 虽可运行 FunASR 但实测更慢，默认 CPU。
- 用户录音通过 `tempfile.TemporaryDirectory` 暂存，完成后自动删除；不在仓库或 `data/` 下落地。
- 当前 `voice_cli` 尚未实现 KWS 或流式 ASR；`--continuous` 已支持 AEC 扬声器输出与播报打断。
