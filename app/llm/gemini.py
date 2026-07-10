from __future__ import annotations

import asyncio
import logging
from typing import Any

from app.llm.base import ChatLLM, LLMError

logger = logging.getLogger(__name__)


SYSTEM_PROMPT = """你是一个简洁、自然的中文音乐助手。

你可以陪用户闲聊，但不要声称自己已经执行未执行的音乐操作。
音乐搜索、播放、暂停、下一首等动作由外部程序负责。
回答尽量控制在 120 个汉字以内，除非用户明确要求详细说明。

下面可能提供用户明确保存的音乐偏好。你可以据此调整推荐或聊天内容，
但不能虚构偏好，也不能声称知道用户未提供的个人信息。

如果用户的问题与音乐无关，也可以正常简短回答。"""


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
                lines.append(f"- {sentiment} {p.get('value', '')}（{p.get('kind', 'general')}）")
            contents.append(
                {
                    "role": "user",
                    "parts": [{"text": "用户已保存的音乐偏好：\n" + "\n".join(lines)}],
                }
            )
            contents.append({"role": "model", "parts": [{"text": "好的，我已了解这些偏好。"}]})
        for msg in history:
            role = msg.get("role")
            text = msg.get("content", "")
            if role not in ("user", "model"):
                continue
            contents.append({"role": role, "parts": [{"text": text}]})
        contents.append({"role": "user", "parts": [{"text": user_text}]})

        config = {
            "system_instruction": SYSTEM_PROMPT,
            "temperature": 0.6,
            "max_output_tokens": 512,
        }

        def _call() -> Any:
            return client.aio.models.generate_content(
                model=self._model,
                contents=contents,
                config=config,
            )

        try:
            response = await asyncio.to_thread(lambda: _call())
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
