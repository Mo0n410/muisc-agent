from __future__ import annotations

import logging
from typing import Any

from app.llm.base import ChatLLM, LLMError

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

你只能提供推荐文字，不能执行音乐动作。如果当前请求由你回答，
说明外部程序没有执行播放。音乐搜索、播放、暂停、下一首等动作
由外部程序负责。

用户明确说“推荐一首歌”时，只推荐一首带《书名号》的歌曲；不要附带备选歌曲。
用户说“推荐几首歌”或“推荐多首歌”时，请推荐 3 至 5 首不同的歌曲，每首都使用《书名号》并写出演唱者，供用户选择。
用户说“换一首”或“换一首更轻快的”时，推荐一首不同的歌曲，并尽量遵守其附加条件；外部程序会直接播放它。
用户说“来一首类似刚才那首的”时，基于对话中的上一首歌推荐一首不同但风格相近的歌曲；外部程序会直接播放它。
用户说“不要这个歌手”“不要这个作者的”或“换个歌手”时，推荐一首其他歌手的歌曲；外部程序会验证后询问用户是否播放。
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

如果要播放，请告诉用户"说『播放歌曲名』或『放首摇滚乐』"。
默认用一两句回答，并尽量控制在 50 个汉字以内，适合直接语音播报；只有用户明确要求详细说明时才展开。

下面可能提供用户明确保存的音乐偏好。你可以据此调整推荐或聊天内容，
但不能虚构偏好，也不能声称知道用户未提供的个人信息。

如果用户的问题与音乐无关，也可以正常简短回答。"""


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
