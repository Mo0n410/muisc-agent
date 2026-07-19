from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


class LLMError(RuntimeError):
    """Raised when an upstream LLM call fails. Should be converted to a
    friendly user-facing message by the orchestrator."""


@dataclass(frozen=True)
class MusicToolCall:
    """A model-requested music action before local execution."""

    name: str
    arguments: dict[str, Any]


@dataclass(frozen=True)
class MusicToolResponse:
    """Either ordinary text or one constrained music tool request."""

    text: str | None = None
    tool_call: MusicToolCall | None = None


class ChatLLM(ABC):
    @abstractmethod
    async def chat(
        self,
        user_text: str,
        history: list[dict[str, str]],
        preferences: list[dict[str, str]],
    ) -> str:
        raise NotImplementedError

    @abstractmethod
    async def music_tool_call(
        self,
        user_text: str,
        history: list[dict[str, str]],
        preferences: list[dict[str, str]],
        playback: dict[str, Any],
    ) -> MusicToolResponse:
        """Return text or a declared music tool call without executing it."""
        raise NotImplementedError
