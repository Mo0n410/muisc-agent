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
→ Orchestrator → 音乐动作或聊天回复 → MiniMax 流式 TTS → 音乐 ducking
```

## 阶段与当前状态

项目采用四阶段，不要恢复已取消的“阶段五：迁移地瓜 X5”。

- **阶段一：文本业务闭环** — 已完成并通过已知冒烟测试。包括搜索/播放、播放控制、Gemini 闲聊、短期上下文、长期偏好记忆、用户与 Session 隔离、CLI 和 FastAPI。
- **阶段二：接入语音** — 主体链路已接通：麦克风、重采样、VAD、ASR、Orchestrator、真实语音触发播放；生产播报使用 MiniMax 流式 TTS。
- **阶段三：完善多轮记忆** — 已推进：已接入单首/列表式推荐确认播放、播放历史记录/查询、会话内歌曲指代、条件换歌、真实播放偏好统计、持久化会话摘要及长期偏好查询/保守提取；后续仅补充更复杂槽位与人工场景验收。
- **阶段四：音频工程化** — 后续进行：KWS、AEC、更高级的 NS/AGC、打断、流式 Gemini，以及统一音频协调。

### 当前最高优先级

MiniMax 是唯一的生产播报引擎，使用 `https://api.minimaxi.com/v1/t2a_v2` 的 PCM 流。启动语音助手前，
本地 `.env` 必须设置 `MINIMAX_API_KEY`；默认 `MINIMAX_TTS_VOICE_ID=male-qn-qingse`，全程使用同一个支持
中英混读的音色。`MINIMAX_TTS_SAMPLE_RATE` 必须与声卡流输出采样率一致。
首个有效 PCM 分片到达后才 duck 音乐；接口失败时保留终端文字回复、跳过播报、不回退本地 TTS，并恢复本轮音乐状态。

语音 CLI 的 `--assistant` 使用按回车触发的自动端点采集：回车后播放短提示音，仅等待 `3` 秒内的有效开口；
起始要求约 `150ms` 连续高于自适应噪声门，避免单个杂音/远处人声触发。确认起始后保留
`400ms` 预录，结束静音约 `1.2` 秒后送入 FSMN-VAD 和 ASR。`VOICE_RECORD_SECONDS=12` 是最长
保护上限，不是固定录音窗口；相关参数均可通过 `VOICE_ENDPOINT_*` 配置校准。采集块会先经过
本地高通、保守噪声门；AGC 只在连续语音起始已确认后启用，不能把待判定的环境声抬高为语音。
该实时门只控制麦克风开关，最终语音段仍由 FSMN-VAD 验证和裁剪。当前 Apple Silicon/macOS +
Python 3.14 无法构建上游 `webrtc-audio-processing`（其发布包仅含旧 Linux 构建配置），不要把它
标记为已启用或加入依赖；待选择维护中的跨平台绑定后再替换 `app.voice.preprocessor` 的实现。
`voice_cli --assistant` 中，空回车触发一轮语音采集；默认会把每轮实际采集到的原始麦克风输入和
处理后输入分别保存为本地 WAV，路径由
`VOICE_RECORDINGS_DIR`（默认 `data/voice-recordings/`）指定；可用
`VOICE_SAVE_RECORDINGS=false` 关闭全部归档、`VOICE_SAVE_PROCESSED_RECORDINGS=false` 只关闭处理后
副本。归档发生在 VAD/ASR 前，因此即使识别失败也可回听排查，且保存失败不会中断本轮对话。
直接键入任意非命令文本则跳过麦克风/ASR，进入同一个 `Orchestrator.handle(user_id, session_id, text)`，
回复仍会 TTS 播报。两种输入方式在同一 `user_id/session_id` 下共享多轮上下文、待确认歌曲、偏好和播放历史；
只有语音额外受端点检测、VAD、ASR 和识别文本清洗影响。每轮播报结束后输出采集/识别、业务处理、TTS 合成、
TTS 播放和总耗时。终端保持完整回复，TTS 则播报单独生成的文本（默认最多 200 字）：列表只读选择提示，
播放/推荐提示优先只读歌名；普通聊天、故事和知识回答在该上限内完整播报，播报文本保留英文大小写与外语歌名，
由 MiniMax 的单一音色处理自然中英混读。
对成功启动、切换、上一/下一首或恢复播放的语音回合，歌曲会先被内部暂停，待整段 TTS 播报结束后才恢复，
避免“正在播放”与歌曲重叠；普通聊天播报仍采用 ducking。MiniMax 返回首段可播放音频后才 duck 音乐，避免网络等待期间降低音量；
Gemini 默认语音回复应控制在 50 字以内。

阶段四已开始实现无唤醒词的半双工持续监听：`voice_cli --continuous` 启动并完成模型预热后，
按一次空回车播放首轮提示音并进入“监听一句 -> 识别/处理 -> 完整播报 -> 自动重听”循环；仅 `Ctrl+C`
退出，不能键入文本或使用 `/new`、`/state`、`/quit`。首版使用耳机输入/播放，不引入 AEC、不在监听时
暂停音乐，也不支持播报打断；后续支持扬声器外放前必须先完成 AEC。它使用只作用于连续模式的严格近讲起始门：
`150ms` 起始和最小有效语音、绝对阈值 `0.018`、自适应噪声门 `3.5x`，分别由
`VOICE_CONTINUOUS_ENDPOINT_START_SPEECH_SECONDS`、`VOICE_CONTINUOUS_ENDPOINT_MIN_SPEECH_SECONDS`、
`VOICE_CONTINUOUS_ENDPOINT_ENERGY_THRESHOLD` 和
`VOICE_CONTINUOUS_ENDPOINT_NOISE_MULTIPLIER` 调整，不得修改 `VOICE_ENDPOINT_*` 以影响 `--assistant`。
未通过这道门的候选会在 VAD/ASR 前静默丢弃，默认不保存 WAV；仅在校准时可设
`VOICE_CONTINUOUS_SAVE_REJECTED_CAPTURE=true` 保存被拒绝的输入/处理后 WAV，并输出其输入 WAV 路径与拒绝原因。端点已确认开口后 VAD/ASR
失败的录音仍保留作诊断。首轮提示音后，
成功或可恢复失败的回合才在终端重新显示一次“正在监听...”，静默重试不刷屏。
“放首歌 / 放一首歌 / 给我放首歌”是本地泛播放，直接从已验证可播候选启动；“放首轻快点的歌”
等明确风格词会进入条件播放链路，不得将“歌”或“轻快点的歌”作为曲名搜索。

## 不可违反的业务约束

- Gemini 只负责闲聊和语言理解，不能虚构播放、暂停、记忆写入等动作；真实动作必须由本地 Orchestrator/工具链执行。
- 助手是以音乐为主要能力的语音助手，不是只能推荐或播放音乐的播放器。介绍歌手、城市、知识问答和日常聊天必须优先直接回答；只有用户明确提出推荐、搜索、播放、换歌或歌曲选择时，才进入音乐推荐/播放链。
- 明确指定歌手和歌曲时必须严格匹配；找不到指定版本时提示未收录或版权受限。
- 不自动播放其他歌手的同名歌曲；暂不启用版权解锁。
- 泛推荐优先使用 api-enhanced 的本地策展候选：无风格条件时从官方“热歌榜”获取；用户明确说华语、民谣、摇滚等，或已保存相应长期偏好时，从该标签的热门歌单获取。榜单/歌单候选仍必须逐首验证播放 URL，并避开本 Session 最近推荐和已播放的同一曲目；来源不可用时才回退到 Gemini 候选及本地搜索。泛推荐与“换一首”只使用预先确认可播放的曲目；只有用户明确指定歌曲时，才反馈未收录、版权限制或不可播放。
- “推荐一首歌”只给一首并等待确认；“推荐几首歌 / 推荐多首歌”必须给可选择的编号列表（默认至少 3 首，资源不足时展示所有不同的已验证可播歌曲）。模型少给候选时，本地从其候选歌手的搜索结果补足，不得退化为单首确认。单首推荐待确认期间，常见 ASR 短语“需要 / 需要播放 / 播放”等等同于确认；无待确认歌曲时仍按普通命令处理。“不要这个歌手 / 作者的”只重推荐一首其他歌手的可播歌曲并等待确认；仅“换一首”类请求直接换歌。
- 最近推荐列表和最近实际播放歌曲均按 Session 保存：推荐列表在首次选择后仍支持“播放第一/二/三首”以及“播放刚才第三首”等自然口语，且必须优先于普通搜索结果序号；只有用户明确执行新的音乐搜索时，后续裸序号才改为选择该搜索结果。“播放刚才那首”只回到当前曲目之前最近的一首不同歌曲，只有当前一首时必须明确提示，不得重复播放。带条件的“换一首更轻快的”（含“换首更轻快的”）及“来一首类似刚才那首的”仍必须由本地服务验证并实际播放。
- “不要这个歌手 / 换个歌手”及口语“不要这个作者的”仅能排除当前 Session 正在播放歌曲的 `artists`；没有当前曲目时不得猜测。LLM 候选仍须经本地歌手过滤和 URL 可播放性验证，不能换成同一歌手。
- “播放历史 / 播放记录查询”等历史查询必须优先路由到只读历史，绝不能按“播放 + 查询词”执行音乐动作；`song/url/v1` 返回的 URL 必须与请求歌曲 ID 精确对应，避免曲名与实际音频错配。
- api-enhanced 对 POST 请求的缓存键不包含 JSON body；`/song/url/v1`、`/toplist`、`/top/playlist` 和 `/playlist/track/all` 必须携带 `x-apicache-bypass: 1`，否则不同歌曲或歌单可能返回错误的缓存响应。
- 播放统计只聚合播放器实际成功启动后写入的 `playback_history`，按用户隔离；它只描述“最常听”的行为，绝不自动写入或覆盖显式长期偏好。
- 会话摘要是本地、可审计的旧对话压缩：仅在旧消息超过最近上下文窗口后保存，并在后续 LLM 调用前附加；最近消息保留原文，摘要按 `(user_id, session_id)` 隔离，且不会写入用户偏好或虚构音乐动作。
- “你记得我喜欢什么吗 / 我的偏好是什么 / 查询喜好”等明确查询只读取本地显式保存的偏好，按用户隔离；不得用播放统计、会话摘要或 LLM 推断冒充长期记忆。
- 长期偏好提取仅接受“我一直/平时/通常喜欢（听）或不爱听 X”这类持续性自述，和既有的显式“记住我喜欢 X”；持续性自述可与明确推荐请求同句出现，必须先本地写入再推荐。一次性点歌、搜索、推荐和播放统计不得自动写入偏好。
- 音频处理不得随意硬编码 sample rate；MiniMax PCM 使用 `MINIMAX_TTS_SAMPLE_RATE`、单声道、`int16` little-endian。
- TTS 诊断应尽量输出首包、播放和总时长；不得记录 API key 或完整鉴权头。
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
source ~/venvs/music-agent-phase2/bin/activate
ruff check .
pytest -q
pytest tests/test_voice_tts.py tests/test_voice_ducking.py -q
python -m app.voice_cli --help
python -m app.voice_cli --once
python -m app.voice_cli --assistant
python -m app.voice_cli --continuous
# 固定 user_id + session_id，持续验证长期记忆、会话上下文和播放指代
.venv/bin/python -m app.cli --user-id memory-test --session-id memory-session-1
.venv/bin/python -m app.voice_cli --assistant --user-id memory-test --session-id memory-session-1
.venv/bin/python -m app.voice_cli --continuous --user-id memory-test --session-id memory-session-1
# 网易云接口api服务启动命令
cd /Users/beyondpower/Desktop/api-enhanced
npm install
npm start
```

只改文档时通常不需要跑测试；改 TTS、ducking、`voice_cli` 或录音端点逻辑时至少运行相关测试、全量测试和 `ruff check .`。真实 TTS 还需要人工听感验证；端点逻辑还需在真实麦克风环境确认起止阈值。

## 启动时检查清单

1. 先读本文件，快速建立项目上下文。
2. 需要完整背景、阶段验收示例或详细约束时，再读 `CLAUDE.md`。
3. 查看 `git status --short`，保护已有未提交修改。
4. 根据任务范围检查相关代码和测试，不臆造不存在的命令或接口。
5. 完成任务后，如项目阶段、当前问题、测试状态或优先级发生变化，更新本文件和必要的 `CLAUDE.md`。
