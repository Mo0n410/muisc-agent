# AGENTS.md — music-agent 项目记忆

> 本文件是 Codex 在进入本项目时应自动读取的项目级上下文。完整背景和较长说明见同目录的 `CLAUDE.md`；如果两者内容冲突，以用户最新要求和代码现状为准，并及时更新本文件。

## 项目定位

`music-agent` 是一个本地音乐语音助手，支持文本/语音输入，完成音乐搜索、播放控制、闲聊和记忆管理。

核心链路：

```text
用户输入 → 本地规则路由 / Gemini → 网易云搜索 → MPV 播放 → SQLite 记忆
```

语音链路：

```text
麦克风 → 重采样 → FSMN-VAD → SenseVoiceSmall ASR
→ Orchestrator → 音乐动作或聊天回复 → Sherpa-Onnx TTS → 音乐 ducking
```

## 阶段与当前状态

项目采用四阶段，不要恢复已取消的“阶段五：迁移地瓜 X5”。

- **阶段一：文本业务闭环** — 已完成并通过已知冒烟测试。包括搜索/播放、播放控制、Gemini 闲聊、短期上下文、长期偏好记忆、用户与 Session 隔离、CLI 和 FastAPI。
- **阶段二：接入语音** — 主体链路已接通：麦克风、重采样、VAD、ASR、Orchestrator、真实语音触发播放；TTS 已从 Qwen3TTSSynthesizer 替换为 Sherpa-Onnx。
- **阶段三：完善多轮记忆** — 已开始：已接入单首/列表式推荐确认播放、播放历史记录/查询和“换一首”直接换歌；待进行会话摘要、槽位、指代消解、偏好统计和更自然的换歌场景。
- **阶段四：音频工程化** — 后续进行：KWS、AEC、NS/AGC、打断、流式 Gemini/TTS，以及统一音频协调。

### 当前最高优先级

Sherpa-Onnx TTS 的核心链路修复已完成，仍需在实际音箱/蓝牙设备上人工听感验收。优先确认：

1. MeloTTS 使用 `lexicon.txt` 和模型自带 `dict/`，不能把模型根目录误传给 `data_dir`；
2. WAV 和播放均使用模型真实输出采样率；
3. `float32`（通常范围 `[-1, 1]`）与 `int16` 不能混用；
4. model、tokens、lexicon、dict、`speaker_id`、`speed` 匹配。

本轮已修复：TTS 配置的 `data_dir`/`dict_dir`、sounddevice 播放采样率、整数 PCM 归一化和 TTS 音频元数据诊断日志。

语音 CLI 的低风险响应优化已完成：按回车后默认立即开始录音（不再固定等待 2 秒），
默认 `VOICE_RECORD_SECONDS` 为 3 秒，并在每轮播报结束后输出采集/识别、业务处理、
TTS 合成、TTS 播放和总耗时。已有 `.env` 的值会覆盖该默认值；需要人工把
`VOICE_RECORD_SECONDS` 调至 3（短命令可尝试 2.5）。真正的“说完即响应”仍需实时
端点检测/流式链路，属于阶段四，不在本轮提前实现。

## 不可违反的业务约束

- Gemini 只负责闲聊和语言理解，不能虚构播放、暂停、记忆写入等动作；真实动作必须由本地 Orchestrator/工具链执行。
- 明确指定歌手和歌曲时必须严格匹配；找不到指定版本时提示未收录或版权受限。
- 不自动播放其他歌手的同名歌曲；暂不启用版权解锁。
- 泛推荐与“换一首”只使用预先确认可播放的曲目；模型候选不可用时，优先从其提到的歌手或当前歌手的其它可播放曲目回退。只有用户明确指定歌曲时，才反馈未收录、版权限制或不可播放。
- 单首推荐待确认期间，常见 ASR 短语“需要 / 需要播放 / 播放”等等同于确认；无待确认歌曲时仍按普通命令处理。
- 音频处理不得随意硬编码 sample rate；WAV 元数据必须写真实采样率。
- TTS 诊断应尽量输出 sample rate、dtype、shape、min/max、duration。
- 播报时降低音乐音量，结束后恢复；阶段四能力暂不提前扩张。

## 修改与协作规则

- 小步修改，聚焦当前任务，避免无关重构和不必要的大依赖。
- 不静默吞异常，不为过测试而削弱业务逻辑。
- 不删除用户未提交修改，不执行 `git commit`（除非用户明确要求）。
- 不修改历史 migrations（除非用户明确要求）。
- 不把密钥、token、cookie 或账号信息写入代码、文档或日志。
- 常规代码修复、测试和文档更新可批次化完成；只在阻断、高风险、需要人工听感判断、密钥决策或架构方向变化时同步。

## 常用命令

```bash
ruff check .
pytest -q
pytest tests/test_voice_tts.py tests/test_voice_ducking.py -q
python -m app.voice_cli --help
python -m app.voice_cli --once
python -m app.voice_cli --assistant
```

只改文档时通常不需要跑测试；改 TTS、ducking 或 `voice_cli` 时至少运行相关测试、全量测试和 `ruff check .`。真实 TTS 还需要人工听感验证。

## 启动时检查清单

1. 先读本文件，快速建立项目上下文。
2. 需要完整背景、阶段验收示例或详细约束时，再读 `CLAUDE.md`。
3. 查看 `git status --short`，保护已有未提交修改。
4. 根据任务范围检查相关代码和测试，不臆造不存在的命令或接口。
5. 完成任务后，如项目阶段、当前问题、测试状态或优先级发生变化，更新本文件和必要的 `CLAUDE.md`。
