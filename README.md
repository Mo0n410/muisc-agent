# Music Assistant (Phase 1)

A Mac mini terminal Chinese music assistant. Phase 1 is text-only: users type
natural-language Chinese to chat, search, play, control playback, and persist
music preferences.

## 阶段一目标

- 在终端用中文与助手对话。
- 搜索 → 播放 → 暂停 / 继续 / 上下首 → 设置音量 → 查看队列 → 显式偏好保存。
- 同一 session 内的短期多轮上下文。
- 跨 session 的长期偏好（基于 user_id）。
- HTTP API 和 CLI 两种方式验证业务闭环。

## 阶段一范围之外

- 用户登录 / Cookie 管理 / VIP 解锁。
- ASR / TTS / GUI / 唤醒词。
- 地瓜 X5 部署。
- Redis / PostgreSQL / Docker / LangChain / LlamaIndex。
- 中文数字（"百分之三十"）音量解析。

## 环境要求

- Python 3.11+（开发机为 macOS + Python 3.14）。
- mpv: `brew install mpv`。
- 可选：本机或局域网跑一个 `neteasecloudmusicapienhanced/api-enhanced` 实例（默认 `MUSIC_API_BASE_URL=http://127.0.0.1:3000`）。

## 安装

```bash
cd music-agent
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

## 配置

```bash
cp .env.example .env
```

`.env` 中至少需要设置：

```text
LLM_PROVIDER=gemini
GEMINI_API_KEY=your-key
GEMINI_MODEL=gemini-2.0-flash     # 或其他 google-genai 支持的模型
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
    service.py        MusicService（每 session 状态）
    music_provider_factory.py
  repositories/
    conversation_repository.py
    preference_repository.py
tests/                pytest 测试
docs/                 验收 + 上游映射
scripts/smoke_test.py
```

## 故障排查

| 症状                                          | 原因 / 解决办法                                            |
|----------------------------------------------|------------------------------------------------------------|
| `未找到 mpv，请先执行 brew install mpv`         | 播放器二进制缺失；安装 `mpv` 或设置 `MPV_BINARY` 指向可执行文件 |
| `聊天服务暂时不可用`                            | `GEMINI_API_KEY` 为空或模型名错误；检查 `.env` 并查看启动日志 |
| `Gemini 调用失败: 404 NOT_FOUND`              | `GEMINI_MODEL` 不是 google-genai 支持的模型；改成 `gemini-2.0-flash` 等已验证模型 |
| `音乐服务暂时不可用`                            | `MUSIC_PROVIDER=api_enhanced` 但上游不可达；检查 `MUSIC_API_BASE_URL` 或暂时切回 `mock` |
| `「xxx」当前不可播放`                          | 歌曲没有可播放 URL（VIP / 无版权）；换一个搜索词即可 |
| CLI / API 输出 `Traceback...`                | 提交 bug；本项目在任何业务路径都应返回友好中文错误，不会泄露堆栈 |

## 当前局限

- Phase 1 不实现登录，所有音乐元数据来自上游公开接口，无登录权限的内容将拿不到 URL。
- mpv 通过 JSON IPC 控制；播放失败不会拖垮 API 进程，但当前播放的曲目状态仅在内存中，重启后丢失。
- 偏好只保存用户明确表达的内容（"我喜欢 X" / "我不喜欢 X"），不会自动推断。
