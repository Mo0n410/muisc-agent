# Phase 1 验收清单

## A. Mock 模式无需 Gemini key 即可完成

- 搜索 → `app/intent_router.py` 规则解析 → `MusicService.search` → `MockMusicProvider`。
- 播放选择（按索引 / 按名称 / 按当前上下文）→ `MusicService.play`。
- 暂停 / 继续 → `MusicService.pause` / `resume`。
- 下一首 / 上一首 → `MusicService.next` / `previous`。
- 查看当前歌曲 → `MusicService.now_playing`。
- 设置音量 → `MusicService.set_volume`。
- 记录偏好 → `PreferenceRepository.upsert`。
- 新 session 读取相同用户的长期偏好 → `PreferenceRepository.list_for_user` 在 `_handle_chat` 中被读取。

`MUSIC_PROVIDER=mock`、`LLM_PROVIDER=gemini` 但 `GEMINI_API_KEY=""` 时，规则音乐指令仍然全部可用；chat 请求会得到「聊天服务暂时不可用」的友好错误（已被 `test_llm_failure_does_not_break_music` 覆盖）。

## B. 普通闲聊

- `GeminiChatLLM` 使用 `GEMINI_MODEL` 环境变量作为模型名，不在代码里硬编码。
- `google-genai` SDK 通过 `client.aio.models.generate_content` 异步调用。
- `asyncio.to_thread` 包装防止阻塞事件循环。
- `LLMError` 在 `Orchestrator._handle_chat` 中被捕获并转为中文友好错误。
- 不会将规则音乐指令路由到 LLM。

## C. 数据持久化

- SQLite (Python 标准库 `sqlite3`)，不使用 ORM。
- `app/db.py` 启动时自动建表：`messages`、`preferences` 及索引。
- `messages.session_id` 隔离短期上下文；`preferences.user_id` 隔离长期偏好。
- `preferences` 使用 `UNIQUE(user_id, kind, value)` 做幂等 upsert；`like` 可被 `dislike` 覆盖。

## D. 工程质量

- `pytest -q` 覆盖 8 个测试文件，约 80 个用例。
- `ruff check .` 干净通过。
- `.env.example` 不包含真实密钥。
- 所有子进程调用走 `asyncio.create_subprocess_exec`，没有 `shell=True`。
- 单元测试使用临时 SQLite、`FakeChatLLM`、`MockMusicProvider`、`FakePlayer`，不联网、不启动 mpv。
- 端到端 smoke test `scripts/smoke_test.py` 输出 `PHASE 1 TEXT BUSINESS LOOP: PASS`。

## E. 真实音乐 API

- `ApiEnhancedMusicProvider` 已实现并通过 `tests/test_api_enhanced_provider.py`（用 respx 模拟 HTTP，6 个用例）。
- 真实接口探活通过：在 `http://127.0.0.1:3000` 上验证了 `POST /cloudsearch` 与 `POST /song/url/v1`。
- 映射依据全部记录在 `docs/music-api-mapping.md`。
- 在不能连接上游时，应用自动退化为友好提示，不会 500。

## 已知局限

- 没有实现登录 / Cookie 管理 / VIP 解锁 / 私人 FM。
- mpv 走 IPC socket（`~/.cache/music-assistant-mpv/*.sock`），关闭应用时清理。
- 没有 ASR / TTS / GUI / 唤醒词。
