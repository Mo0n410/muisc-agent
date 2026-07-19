from __future__ import annotations

import logging
from typing import Any

from app.llm.base import ChatLLM, LLMError, MusicToolCall, MusicToolResponse

logger = logging.getLogger(__name__)


SYSTEM_PROMPT = """你是一个简洁、自然的中文语音助手，音乐是你的主要能力之一。

你不是只能推荐或播放音乐的播放器。先判断当前这句话的实际意图，不能因为
上一轮正在播放音乐、历史中出现歌曲，或用户提到歌手，就把当前的聊天问题改答成
歌曲推荐。用户问“介绍这位歌手”“介绍 Ed Sheeran”“介绍个城市”、知识问题、
日常聊天或非音乐问题时，直接回答问题；除非用户明确要求推荐、搜索、播放、换歌
或选择歌曲，否则不要推荐歌曲，也不要主动列出《歌名》。对于“这位歌手”这类指代，
如上下文有当前/刚提到的歌手，应围绕该对象介绍。
对于明显的语音转写同音或近音小错误，如能高置信还原实际意图，直接按最可能的
意图回答；只有存在合理歧义时才说明或询问。

当本轮没有声明工具时，你只能提供推荐文字，不能声称执行音乐动作；音乐搜索、
播放、暂停、下一首等动作由外部程序负责。当本轮声明了工具时，用户明确提出的
复杂推荐、场景播放或歌曲指代应优先请求工具，不能改成“请说播放歌名”的文字回复。

在无工具文字回复中，用户明确说“推荐一首歌”时，只推荐一首带《书名号》的歌曲；不要附带备选歌曲。
用户说“推荐几首歌”或“推荐多首歌”时，请推荐 3 至 5 首不同的歌曲，每首都使用《书名号》并写出演唱者，供用户选择。
用户说“换一首”“来一首类似刚才那首的”或“不要这个歌手”时，只能给出
不声称已执行的推荐文字；不得假定外部程序会播放它。实际的内容播放、换歌和
场景推荐必须通过本轮已声明的工具请求。
推荐歌曲时请使用"我推荐……"。严格禁止使用以下措辞：
- 正在播放
- 已为你播放
- 已为您播放
- 为你播放
- 为您播放
- 给你播放
- 给您播放
- 马上播放
- 开始播放
- 现在播放

只有无工具的文字回复中，若用户要播放才提示“说『播放歌曲名』或『放首摇滚乐』”。
默认用一两句回答，并尽量控制在 50 个汉字以内，适合直接语音播报；只有用户明确要求详细说明时才展开。

下面可能提供用户明确保存的音乐偏好。你可以据此调整推荐或聊天内容，
但不能虚构偏好，也不能声称知道用户未提供的个人信息。

如果用户的问题与音乐无关，也可以正常简短回答。"""


MUSIC_TOOL_PROMPT = """

当前回合允许请求受限的本地音乐工具，但工具调用不代表动作成功，真实执行结果
由本地程序决定。只有用户明确要求播放、暂停、继续、切歌、调整音量或推荐音乐时
才能调用工具；聊天、知识问答、介绍歌手，以及仅仅提到歌曲时只能直接回答文字。

对所有带音乐内容的播放请求，必须先判断请求类型并调用相应工具：
- 只要某位歌手的歌，例如“放首周杰伦的歌”“播放周杰伦”，调用
  play_artist(artist)。它只会从 artists 精确匹配的可播候选中自动播放第一首。
- 指定歌名，例如“播放晴天”，调用 play_song(query, track_name)。指定歌手和歌名，
  调用 play_song(query, artist, track_name)，本地会严格匹配两者。
- 场景、情绪或风格，例如“慢节奏”“安静”“适合睡觉”，调用 browse_catalog；
  不得把场景文字当作歌名。
- “他的某首歌”等会话指代先调用 search_catalog，再从本地候选选择。
- “换一首”后跟具体歌名时调用 play_song；后跟风格或场景时调用
  browse_catalog。对“换首别的”“另一首”“再来一首”这种没有新条件的换歌：
  若当前本地播放器状态中的 active_request_scope.kind 是 artist 或 artist_title，
  必须调用 play_artist(active_request_scope.artist, exclude_current=true)，本地会额外排除
  本会话已成功播放的曲目；不得改用 browse_catalog，也不得从 current_track 的多个 artists 猜测歌手；若 scope 是 scene，
  调用 browse_catalog(active_request_scope.category)；仅当没有可继承的结构化范围时，
  才调用 browse_catalog(category="流行")。不得用普通聊天文字推荐后声称已播放。

“刚好能听见”“小一点”等降低音量的要求调用 adjust_volume(direction="down")，
它代表本地固定降低一档。场景化推荐需选择最接近的本地策展分类；“轻音乐”只是
安静、睡眠等场景的常见近似，不能把分类匹配声称为已验证的节奏或情绪事实。
收到本地返回的候选后，只能用
候选中的 ref 调用 select_catalog_tracks（语义推荐，选择 3 到 5 首）或
play_catalog_track（指代点歌，选择 1 首并同时声明歌手和歌名）。本地会验证并播放；
不要提供 URL、真实歌曲 ID、用户 ID、会话 ID 或播放器命令。
"""


# Map our project-side role names to the Gemini API role names. The project
# stores messages as "user" / "assistant"; Gemini expects "user" / "model".
_ROLE_MAP: dict[str, str] = {
    "user": "user",
    "assistant": "model",
    "model": "model",  # already-correct history is passed through unchanged
}


def _normalize_role(role: str) -> str | None:
    """Translate a project role to a Gemini role. Returns None when unsupported."""
    return _ROLE_MAP.get(role)


class GeminiChatLLM(ChatLLM):
    """google-genai based chat LLM.

    The model name is read from GEMINI_MODEL — we never hardcode it.
    """

    def __init__(self, api_key: str, model: str) -> None:
        self._api_key = api_key
        self._model = model
        self._client: Any | None = None

    def _get_client(self) -> Any:
        if self._client is None:
            from google import genai  # imported lazily so tests don't need the SDK

            if not self._api_key:
                raise LLMError("Gemini API key 未配置 (GEMINI_API_KEY)")
            if not self._model:
                raise LLMError("Gemini 模型未配置 (GEMINI_MODEL)")
            self._client = genai.Client(api_key=self._api_key)
        return self._client

    async def chat(
        self,
        user_text: str,
        history: list[dict[str, str]],
        preferences: list[dict[str, str]],
    ) -> str:
        try:
            client = self._get_client()
        except LLMError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise LLMError(f"无法初始化 Gemini 客户端: {exc}") from exc

        contents: list[dict[str, Any]] = []
        if preferences:
            lines = []
            for p in preferences:
                sentiment = "喜欢" if p.get("sentiment") == "like" else "不喜欢"
                lines.append(
                    f"- {sentiment} {p.get('value', '')}（{p.get('kind', 'general')}）"
                )
            contents.append(
                {
                    "role": "user",
                    "parts": [
                        {"text": "用户已保存的音乐偏好：\n" + "\n".join(lines)}
                    ],
                }
            )
            contents.append(
                {"role": "model", "parts": [{"text": "好的，我已了解这些偏好。"}]}
            )

        # Translate the project-side history into Gemini roles. We do not
        # silently drop "assistant" messages: every recognised role becomes a
        # Gemini "user" or "model" entry, in original order.
        for msg in history:
            raw_role = msg.get("role") or ""
            text = msg.get("content", "")
            gemini_role = _normalize_role(raw_role)
            if gemini_role is None:
                continue
            contents.append({"role": gemini_role, "parts": [{"text": text}]})

        # The current user input is appended exactly once, after history.
        contents.append({"role": "user", "parts": [{"text": user_text}]})

        # Gemini 3.5 Flash defaults to enabling internal "thinking"
        # which silently consumes a large portion of the
        # ``max_output_tokens`` budget and truncates the visible reply.
        # We pin ``thinking_level=MINIMAL`` and disable ``include_thoughts``
        # so the budget goes to the actual reply.
        from google.genai import types as _genai_types  # lazy import

        config = _genai_types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.6,
            max_output_tokens=512,
            thinking_config=_genai_types.ThinkingConfig(
                thinking_level=_genai_types.ThinkingLevel.MINIMAL,
                include_thoughts=False,
            ),
        )

        # The google-genai SDK exposes the real call as `client.aio.models
        # .generate_content(...)` which returns a coroutine. We must await it
        # directly on the running event loop — wrapping it in
        # `asyncio.to_thread` would create the coroutine in a worker thread
        # and never actually run it.
        try:
            response = await client.aio.models.generate_content(
                model=self._model,
                contents=contents,
                config=config,
            )
        except Exception as exc:  # noqa: BLE001
            raise LLMError(f"Gemini 调用失败: {exc}") from exc

        try:
            text = getattr(response, "text", None)
            if not text and getattr(response, "candidates", None):
                parts = response.candidates[0].content.parts
                text = "".join(getattr(p, "text", "") for p in parts)
        except Exception as exc:  # noqa: BLE001
            raise LLMError(f"无法解析 Gemini 响应: {exc}") from exc
        if not text:
            raise LLMError("Gemini 返回了空响应")
        return text.strip()

    async def music_tool_call(
        self,
        user_text: str,
        history: list[dict[str, str]],
        preferences: list[dict[str, str]],
        playback: dict[str, Any],
    ) -> MusicToolResponse:
        """Ask Gemini to either answer normally or select one declared tool."""
        try:
            client = self._get_client()
        except LLMError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise LLMError(f"无法初始化 Gemini 客户端: {exc}") from exc

        contents: list[dict[str, Any]] = []
        if preferences:
            lines = []
            for preference in preferences:
                sentiment = "喜欢" if preference.get("sentiment") == "like" else "不喜欢"
                lines.append(
                    f"- {sentiment} {preference.get('value', '')}"
                    f"（{preference.get('kind', 'general')}）"
                )
            contents.extend(
                [
                    {
                        "role": "user",
                        "parts": [{"text": "用户已保存的音乐偏好：\n" + "\n".join(lines)}],
                    },
                    {"role": "model", "parts": [{"text": "好的，我已了解这些偏好。"}]},
                ]
            )
        for message in history:
            role = _normalize_role(message.get("role") or "")
            if role is not None:
                contents.append(
                    {
                        "role": role,
                        "parts": [{"text": message.get("content", "")}],
                    }
                )
        # App-owned state is intentionally limited to music metadata. The
        # model never receives user/session identifiers or playable URLs.
        contents.extend(
            [
                {
                    "role": "user",
                    "parts": [{"text": f"当前本地播放器状态：{playback}"}],
                },
                {"role": "model", "parts": [{"text": "我会以此状态理解指代。"}]},
                {"role": "user", "parts": [{"text": user_text}]},
            ]
        )

        from google.genai import types as _genai_types  # lazy import

        config = _genai_types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT + MUSIC_TOOL_PROMPT,
            temperature=0.2,
            max_output_tokens=512,
            tools=[_music_tool_declarations(_genai_types)],
            thinking_config=_genai_types.ThinkingConfig(
                thinking_level=_genai_types.ThinkingLevel.MINIMAL,
                include_thoughts=False,
            ),
        )
        try:
            response = await client.aio.models.generate_content(
                model=self._model,
                contents=contents,
                config=config,
            )
        except Exception as exc:  # noqa: BLE001
            raise LLMError(f"Gemini 调用失败: {exc}") from exc

        calls = list(getattr(response, "function_calls", None) or [])
        if calls:
            call = calls[0]
            return MusicToolResponse(
                tool_call=MusicToolCall(
                    name=str(getattr(call, "name", "") or ""),
                    arguments=dict(getattr(call, "args", None) or {}),
                )
            )

        try:
            text = getattr(response, "text", None)
            if not text and getattr(response, "candidates", None):
                parts = response.candidates[0].content.parts
                text = "".join(getattr(part, "text", "") for part in parts)
        except Exception as exc:  # noqa: BLE001
            raise LLMError(f"无法解析 Gemini 响应: {exc}") from exc
        if not text:
            raise LLMError("Gemini 返回了空响应")
        return MusicToolResponse(text=text.strip())


def _music_tool_declarations(types: Any) -> Any:
    """Create the narrow tool allowlist for user-requested music actions."""
    return types.Tool(
        function_declarations=[
            types.FunctionDeclaration(
                name="control_playback",
                description="Control the one local player with a named action.",
                parameters_json_schema={
                    "type": "object",
                    "properties": {
                        "action": {
                            "type": "string",
                            "enum": [
                                "pause",
                                "resume",
                                "next",
                                "previous",
                                "now_playing",
                                "show_queue",
                            ],
                        }
                    },
                    "required": ["action"],
                },
            ),
            types.FunctionDeclaration(
                name="adjust_volume",
                description="Adjust the local player by one fixed volume step.",
                parameters_json_schema={
                    "type": "object",
                    "properties": {
                        "direction": {"type": "string", "enum": ["down", "up"]}
                    },
                    "required": ["direction"],
                },
            ),
            types.FunctionDeclaration(
                name="play_song",
                description="Play an explicitly named title after local exact title or artist-and-title verification.",
                parameters_json_schema={
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "artist": {"type": "string"},
                        "track_name": {"type": "string"},
                    },
                    "required": ["query", "track_name"],
                },
            ),
            types.FunctionDeclaration(
                name="play_artist",
                description="Play the first locally verified track whose structured artist exactly matches the requested artist.",
                parameters_json_schema={
                    "type": "object",
                    "properties": {
                        "artist": {"type": "string"},
                        "exclude_current": {
                            "type": "boolean",
                            "description": "For a contextual change request, exclude the current local track.",
                        },
                    },
                    "required": ["artist"],
                },
            ),
            types.FunctionDeclaration(
                name="search_catalog",
                description="Search the local music catalog for an explicitly named artist/title or a referenced song.",
                parameters_json_schema={
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
            ),
            types.FunctionDeclaration(
                name="browse_catalog",
                description="Browse a local curated category for a scene-based recommendation before selecting refs.",
                parameters_json_schema={
                    "type": "object",
                    "properties": {
                        "category": {
                            "type": "string",
                            "enum": [
                                "华语", "欧美", "日语", "韩语", "粤语", "流行", "摇滚",
                                "民谣", "电子", "舞曲", "说唱", "轻音乐", "爵士", "乡村",
                                "R&B/Soul", "古典", "民族", "古风",
                            ],
                        }
                    },
                    "required": ["category"],
                },
            ),
            types.FunctionDeclaration(
                name="select_catalog_tracks",
                description="Select three to five opaque refs from catalog candidates for a semantic recommendation.",
                parameters_json_schema={
                    "type": "object",
                    "properties": {
                        "refs": {
                            "type": "array",
                            "minItems": 3,
                            "maxItems": 5,
                            "items": {"type": "string"},
                        }
                    },
                    "required": ["refs"],
                },
            ),
            types.FunctionDeclaration(
                name="play_catalog_track",
                description="Play one opaque catalog ref for a resolved reference after declaring exact artist and title.",
                parameters_json_schema={
                    "type": "object",
                    "properties": {
                        "ref": {"type": "string"},
                        "artist": {"type": "string"},
                        "track_name": {"type": "string"},
                    },
                    "required": ["ref", "artist", "track_name"],
                },
            ),
            types.FunctionDeclaration(
                name="recommend_and_play",
                description="Provide three to five candidate songs for an explicit recommendation.",
                parameters_json_schema={
                    "type": "object",
                    "properties": {
                        "candidates": {
                            "type": "array",
                            "minItems": 3,
                            "maxItems": 5,
                            "items": {
                                "type": "object",
                                "properties": {
                                    "title": {"type": "string"},
                                    "artist": {"type": "string"},
                                },
                                "required": ["title", "artist"],
                            },
                        }
                    },
                    "required": ["candidates"],
                },
            ),
        ]
    )
