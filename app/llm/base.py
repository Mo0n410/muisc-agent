from __future__ import annotations

from abc import ABC, abstractmethod


class LLMError(RuntimeError):
    """Raised when an upstream LLM call fails. Should be converted to a
    friendly user-facing message by the orchestrator."""


class ChatLLM(ABC):
    @abstractmethod
    async def chat(
        self,
        user_text: str,
        history: list[dict[str, str]],
        preferences: list[dict[str, str]],
    ) -> str:
        raise NotImplementedError
