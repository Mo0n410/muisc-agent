# CLAUDE.md

本文件用于 Claude / Claude Code 在每次启动时快速了解 music-agent 项目的上下文、当前进度、开发约束和常用命令。

## 项目简介

music-agent 是一个本地音乐语音助手项目，目标是通过文本或语音完成音乐搜索、播放控制、闲聊和记忆管理。

核心链路：

```text
用户输入
→ 本地规则路由 / Gemini
→ 网易云搜索
→ MPV 播放
→ SQLite 记忆
```

语音阶段链路：

```text
麦克风
→ 音频重采样
→ VAD
→ SenseVoiceSmall ASR
→ Orchestrator
→ 音乐动作或聊天回复
→ 本地 TTS
→ 音乐 ducking
```

## 当前阶段划分

项目当前已调整为四个阶段，原“阶段五：迁移地瓜 X5”已取消。

### 阶段一：文本业务闭环

目标：

```text
终端文字输入
→ 本地规则路由 / Gemini
→ 网易云搜索
→ MPV 播放
→ SQLite 记忆
```

能力范围：

- 明确歌曲搜索和播放；
- 模糊但动作明确的播放，例如“放首摇滚乐”；
- 暂停、继续、上一首、下一首；
- 按搜索结果序号播放；
- 音量、当前歌曲和播放队列；
- Gemini 闲聊；
- 短期多轮上下文；
- 长期偏好记住、查询和精确忘记；
- 用户及 Session 隔离；
- 禁止 Gemini 虚构播放动作；
- CLI 与 FastAPI；
- 播放结束后的状态同步和资源清理。

验收示例：

```text
播放周杰伦的晴天
搜索陈奕迅的歌
播放第二首
暂停
继续
下一首
我喜欢丁世光
忘记我喜欢丁世光
普通闲聊
```

当前补充原则：

- 明确指定歌手和歌曲时严格匹配；
- 找不到指定版本就提示未收录或版权受限；
- 不自动播放其他歌手的同名歌曲；
- 暂不启用版权解锁。

当前状态：阶段一文本闭环已通过冒烟测试。

### 阶段二：接入语音

目标：

```text
麦克风
→ 音频重采样
→ VAD
→ SenseVoiceSmall
→ 阶段一 Orchestrator
→ 音乐动作或聊天回复
→ VITS / Sherpa-Onnx TTS
→ 音乐 ducking
```

已完成：

- 麦克风采集；
- 重采样；
- FSMN-VAD；
- SenseVoiceSmall CPU 转写；
- `--once` 诊断模式；
- `--assistant` 按回车录音模式；
- 识别文字接入 Orchestrator；
- 通过语音真实触发音乐播放。

当前重点：

- Sherpa-Onnx TTS 已替换原 Qwen3TTSSynthesizer；
- 需要排查 TTS 听不清、变形、不可读问题；
- 优先检查：
  - 播放采样率 sample rate 是否使用模型真实输出；
  - 音频 dtype 是否正确，尤其 float32 / int16 是否混用；
  - 模型、tokens、lexicon、speaker_id、speed 是否匹配；
- 后续完成音乐 ducking 和最终语音闭环验收。

### 阶段三：完善多轮记忆

目标：

- 会话摘要；
- 待补充槽位；
- 指代消解；
- 长期记忆自动提取；
- 播放历史与偏好统计；
- 记忆查询和删除。

需要支持的场景：

```text
用户：给我推荐一首摇滚乐
助手：我推荐《海阔天空》，需要播放吗？
用户：好
```

系统需要理解“好”是在确认播放推荐曲目。

其他目标场景：

```text
换一首
来一首类似刚才那首的
不要这个歌手
播放刚才第二首
换一首更轻快的
你记得我喜欢什么吗
忘掉我的某项偏好
```

### 阶段四：音频工程化

目标：

- KWS 唤醒词；
- AEC 声学回声消除；
- NS/AGC；
- 打断；
- 流式 Gemini；
- 流式分句 TTS；
- 播放器与 TTS 音频协调。

具体方向：

```text
你好，小助手
```

唤醒后不再需要按回车录音。

音频协调需要统一管理：

- 音乐；
- TTS；
- 提示音；
- 麦克风监听；
- ducking；
- 暂停、恢复和打断。

## 当前最新进展

### TTS 替换状态

`app/voice_cli.py` 中已将 `Qwen3TTSSynthesizer` 替换为 `SherpaOnnxTTSSynthesizer`。

已完成的相关调整：

- 移除了对 `voice_asr_device` 的依赖；
- 引入了 `voice_tts_speaker_id`；
- 引入了 `voice_tts_speed`；
- 让 TTS 初始化参数更贴合 Sherpa-Onnx。

### 测试状态

最近一次已知状态：

- `tests/test_voice_tts.py` 通过；
- `tests/test_voice_ducking.py` 通过；
- 全量 532 个测试通过；
- `ruff check .` 零警告零错误；
- Phase 1 文本闭环冒烟测试正常。

注意：上述状态是最近一次已知状态，开始新任务前仍应根据修改范围决定是否重新运行相关测试。

### 当前核心问题

Sherpa-Onnx TTS 可以运行，但人工听感存在：

- 听不清读的是什么；
- 声音变形；
- 不可读；
- 可能类似小黄人、怪兽、噪声或金属电音。

优先排查顺序：

1. **sample rate 错误**

   例如模型输出 16000Hz 或 22050Hz，但播放时用了 44100Hz / 48000Hz。

2. **dtype 错误**

   Sherpa-Onnx 通常输出 float32，范围应该在 `[-1.0, 1.0]`。不要把 float32 bytes 当 int16 播放或保存。

3. **模型配置 / speaker_id 错误**

   检查 model、tokens、lexicon、dict、speaker_id、speed 是否匹配。

## TTS 问题修复记录（2026-07-13）

针对语音播报“听不清、变形、不可读”完成了以下修复：

- MeloTTS 不再把模型根目录传给 `data_dir`；该配置会导致 lexicon/tokens 处理路径错误。现在显式使用空 `data_dir`，并在支持的 sherpa-onnx 版本中传入模型自带的 `dict/`；
- `VoiceAudioPlayer` 读取 WAV 后把真实 sample rate 传给 `sounddevice.play`，不再让设备默认采样率改变语音速度和音调；
- TTS 输出对整数 PCM 做归一化，并拒绝无效采样率或超范围幅度；
- 增加 sample rate、dtype、shape、幅度和 duration 的 TTS 诊断日志；
- 增加 WAV 播放采样率回归测试。

完成代码测试后仍需人工运行 assistant，在实际扬声器/蓝牙设备上确认中文可读性。

## 技术栈和主要组件

本项目主要是 Python 本地应用，包含 CLI、FastAPI、本地音频处理和播放器控制。

主要组件包括：

- Python；
- FastAPI；
- SQLite；
- MPV；
- 网易云音乐搜索；
- Gemini；
- SenseVoiceSmall；
- FSMN-VAD；
- Sherpa-Onnx TTS；
- 本地麦克风采集；
- 本地音频播放；
- pytest；
- ruff。

## 开发原则

### 总体原则

- 优先小步修改，避免大范围重构；
- 每轮任务聚焦一个明确目标；
- 不要无关修改；
- 不要为了通过测试而弱化业务逻辑；
- 不要静默吞异常；
- 不要引入不必要的大型依赖；
- 不要执行 `git commit`，除非用户明确要求；
- 不要修改阶段划分；
- 不要重新加入已取消的“阶段五：迁移地瓜 X5”。

### 协作原则

用户希望减少频繁同步和逐条确认，提高推进效率。

默认协作方式：

- 批次化执行；
- 明确授权边界；
- 只在阻断、高风险、需要人工听感判断、密钥决策、架构方向变化时同步；
- 常规代码修复、测试补充、文档更新可在授权范围内直接完成。

### Gemini 相关约束

- Gemini 可以用于闲聊和语言理解；
- Gemini 不允许虚构播放动作；
- 真正的播放、暂停、继续、下一首、搜索、记忆写入等动作必须由本地 Orchestrator 和工具链执行；
- 对明确指定歌手和歌曲的请求必须严格匹配；
- 找不到指定版本时提示未收录或版权受限；
- 不自动播放其他歌手的同名歌曲；
- 暂不启用版权解锁。

### 音频相关约束

处理 TTS / ASR / 播放相关代码时必须特别注意：

- sample rate 不能随意硬编码；
- 播放时必须使用音频真实 sample rate；
- float32 / int16 不能混用；
- 保存 wav 时必须写入正确 sample rate；
- TTS 诊断应能打印 sample rate、dtype、shape、min/max、duration；
- 播报时 ducking 应降低音乐音量，结束后恢复；
- 阶段四之前不强求 KWS、AEC、NS/AGC、打断、流式 TTS。

## 常用命令

### 代码规范

```bash
ruff check .
```

### 重点测试

```bash
pytest tests/test_voice_tts.py tests/test_voice_ducking.py -q
```

### 全量测试

```bash
pytest -q
```

### 语音相关诊断

根据当前代码支持情况使用，例如：

```bash
python -m app.voice_cli --once
python -m app.voice_cli --assistant
```

如果已经实现 TTS 诊断入口，优先使用类似命令：

```bash
python -m app.voice_cli --tts-diagnose "你好，我是音乐助手。现在正在测试语音合成。"
```

如参数名称不同，请以实际 `--help` 输出为准：

```bash
python -m app.voice_cli --help
```

## 修改代码后的测试建议

根据修改范围选择测试。

### 只改文档

例如只改 `CLAUDE.md`：

```bash
ls -l CLAUDE.md
sed -n '1,240p' CLAUDE.md
```

无需运行 pytest 和 ruff。

### 改了 TTS / ducking / voice_cli

至少运行：

```bash
ruff check .
pytest tests/test_voice_tts.py tests/test_voice_ducking.py -q
pytest -q
```

如涉及真实 TTS，还需要输出人工听感验证步骤。

### 改了文本 Orchestrator / 播放 / 记忆

至少运行相关单测和 Phase 1 冒烟测试。

如果不确定冒烟测试命令，先搜索：

```bash
ls
find . -maxdepth 3 -iname '*smoke*' -o -iname '*phase*'
grep -R "smoke" -n README* Makefile pyproject.toml tests app || true
```

不要臆造不存在的命令。

## 禁止事项

- 不要修改 migrations 之类历史迁移目录，除非用户明确要求；
- 不要提交 git commit，除非用户明确要求；
- 不要删除用户本地未提交修改；
- 不要将密钥、token、cookie、账号信息写入代码或文档；
- 不要在日志中打印密钥；
- 不要引入版权解锁；
- 不要自动播放非用户指定歌手的同名歌曲；
- 不要让 Gemini 伪造已经播放、已经暂停、已经记住等动作结果；
- 不要重新规划回五阶段；
- 不要启动大规模重构来解决局部问题。

## 当前优先级

当前最高优先级是完成阶段二的 TTS 和 ducking 闭环。

近期任务顺序建议：

1. 修复 Sherpa-Onnx TTS 听不清 / 变形问题；
2. 增加或完善 TTS 诊断入口；
3. 确认 wav 保存和实时播放均清晰；
4. 接入 assistant 回复播报；
5. 完成音乐 ducking 验收；
6. 做阶段二最终语音闭环测试；
7. 再进入阶段三多轮记忆增强。
