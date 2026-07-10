from __future__ import annotations

from app.llm.base import ChatLLM


class FakeChatLLM(ChatLLM):
    """Deterministic LLM used by tests and the default mock LLM provider.

    Echoes a structured answer that uses preferences if they are present.
    """

    def __init__(self, canned_reply: str | None = None) -> None:
        self._canned_reply = canned_reply
        self.calls: list[dict[str, object]] = []

    async def chat(
        self,
        user_text: str,
        history: list[dict[str, str]],
        preferences: list[dict[str, str]],
    ) -> str:
        self.calls.append(
            {
                "user_text": user_text,
                "history": list(history),
                "preferences": list(preferences),
            }
        )
        if self._canned_reply is not None:
            return self._canned_reply
        likes = [p for p in preferences if p.get("sentiment") == "like"]
        if likes:
            joined = "、".join(p["value"] for p in likes[:3])
            return f"好的，了解到你喜欢{joined}。"
        return "我在这里陪着你，想听点什么？"
