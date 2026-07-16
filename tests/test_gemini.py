"""Unit tests for the Gemini adapter.

We never reach a real network here: ``client.aio.models.generate_content`` is
patched with ``AsyncMock`` so we can assert that it is *awaited* exactly once
and that the response is properly returned. These tests run without an API
key and without ``asyncio.to_thread`` leaving a coroutine dangling.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.llm.base import LLMError
from app.llm.gemini import MUSIC_TOOL_PROMPT, SYSTEM_PROMPT, GeminiChatLLM


def _make_response(text: str | None = None) -> MagicMock:
    response = MagicMock()
    response.text = text
    if text is None:
        # Force the fallback path that walks response.candidates[0].content.parts
        part = MagicMock()
        part.text = ""
        response.candidates = [MagicMock()]
        response.candidates[0].content.parts = [part]
    else:
        response.candidates = None
    return response


def _wire_client(llm: GeminiChatLLM, *, response: Any = None, side_effect: Any = None) -> AsyncMock:
    """Install a fake client whose ``aio.models.generate_content`` is an AsyncMock.

    Returns the AsyncMock so callers can assert on call_count / call_args.
    """
    generate = AsyncMock(return_value=response, side_effect=side_effect)
    aio = MagicMock()
    aio.models.generate_content = generate
    client = MagicMock()
    client.aio = aio
    llm._client = client  # noqa: SLF001 — direct injection for test isolation
    return generate


# --------------------------------------------------------------------- happy path


def test_system_prompt_keeps_general_assistant_questions_out_of_recommendations() -> None:
    """Music context must not turn singer/city introductions into song lists."""
    assert "不是只能推荐或播放音乐的播放器" in SYSTEM_PROMPT
    assert "介绍这位歌手" in SYSTEM_PROMPT
    assert "介绍个城市" in SYSTEM_PROMPT
    assert "高置信还原实际意图" in SYSTEM_PROMPT
    assert "不要推荐歌曲" in SYSTEM_PROMPT
    assert "50 个汉字以内" in SYSTEM_PROMPT
    assert "当本轮没有声明工具时" in SYSTEM_PROMPT
    assert "复杂推荐、场景播放或歌曲指代应优先请求工具" in SYSTEM_PROMPT
    assert "active_request_scope.kind 是 artist 或 artist_title" in MUSIC_TOOL_PROMPT
    assert "exclude_current=true" in MUSIC_TOOL_PROMPT
    assert "外部程序会直接播放它" not in SYSTEM_PROMPT


@pytest.mark.asyncio
async def test_generate_content_is_awaited_exactly_once() -> None:
    llm = GeminiChatLLM(api_key="test-key", model="gemini-test")
    generate = _wire_client(llm, response=_make_response("hello"))

    text = await llm.chat(
        user_text="hi",
        history=[],
        preferences=[],
    )

    assert text == "hello"
    assert generate.await_count == 1
    assert generate.call_count == 1


@pytest.mark.asyncio
async def test_response_text_is_returned() -> None:
    llm = GeminiChatLLM(api_key="k", model="m")
    _wire_client(llm, response=_make_response("ok"))

    text = await llm.chat(user_text="hi", history=[], preferences=[])
    assert text == "ok"


# ---------------------------------------------------------------- role mapping


@pytest.mark.asyncio
async def test_assistant_history_is_mapped_to_model() -> None:
    llm = GeminiChatLLM(api_key="k", model="m")
    generate = _wire_client(llm, response=_make_response("ok"))

    await llm.chat(
        user_text="how are you?",
        history=[
            {"role": "user", "content": "first user msg"},
            {"role": "assistant", "content": "first assistant reply"},
        ],
        preferences=[],
    )

    assert generate.await_count == 1
    kwargs = generate.call_args.kwargs
    contents = kwargs["contents"]
    roles = [c["role"] for c in contents]
    assert "assistant" not in roles, roles
    assert "model" in roles
    assert roles.count("user") == 2  # one historical user + the current input
    # The current user_text must appear once, as the last entry.
    assert contents[-1]["role"] == "user"
    assert contents[-1]["parts"][0]["text"] == "how are you?"
    # The historical assistant reply must survive the mapping.
    model_entries = [c for c in contents if c["role"] == "model"]
    assert any(
        entry["parts"][0]["text"] == "first assistant reply" for entry in model_entries
    ), contents


@pytest.mark.asyncio
async def test_user_history_stays_user() -> None:
    llm = GeminiChatLLM(api_key="k", model="m")
    generate = _wire_client(llm, response=_make_response("ok"))

    await llm.chat(
        user_text="now",
        history=[{"role": "user", "content": "earlier"}],
        preferences=[],
    )

    contents = generate.call_args.kwargs["contents"]
    user_texts = [c["parts"][0]["text"] for c in contents if c["role"] == "user"]
    # The historical user message and the current input must both be present.
    assert "earlier" in user_texts
    assert "now" in user_texts


@pytest.mark.asyncio
async def test_model_role_history_is_passthrough() -> None:
    llm = GeminiChatLLM(api_key="k", model="m")
    generate = _wire_client(llm, response=_make_response("ok"))

    await llm.chat(
        user_text="now",
        history=[
            {"role": "user", "content": "earlier"},
            {"role": "model", "content": "earlier reply"},  # already-correct role
        ],
        preferences=[],
    )

    contents = generate.call_args.kwargs["contents"]
    assert any(
        c["role"] == "model" and c["parts"][0]["text"] == "earlier reply"
        for c in contents
    ), contents


# ---------------------------------------------------------------- current input


@pytest.mark.asyncio
async def test_current_user_text_appears_exactly_once() -> None:
    llm = GeminiChatLLM(api_key="k", model="m")
    generate = _wire_client(llm, response=_make_response("ok"))

    history = [
        {"role": "user", "content": "earlier-1"},
        {"role": "assistant", "content": "earlier-1 reply"},
        {"role": "user", "content": "earlier-2"},
    ]
    await llm.chat(user_text="CURRENT_INPUT", history=history, preferences=[])

    contents = generate.call_args.kwargs["contents"]
    occurrences = sum(
        1 for c in contents if c["parts"][0]["text"] == "CURRENT_INPUT"
    )
    assert occurrences == 1, contents


# ---------------------------------------------------------------- preferences


@pytest.mark.asyncio
async def test_preferences_are_added_to_contents() -> None:
    llm = GeminiChatLLM(api_key="k", model="m")
    generate = _wire_client(llm, response=_make_response("ok"))

    await llm.chat(
        user_text="hi",
        history=[],
        preferences=[
            {"kind": "artist", "value": "周杰伦", "sentiment": "like"},
            {"kind": "genre", "value": "摇滚", "sentiment": "dislike"},
        ],
    )

    contents = generate.call_args.kwargs["contents"]
    assert contents[0]["role"] == "user"
    assert "周杰伦" in contents[0]["parts"][0]["text"]
    assert "摇滚" in contents[0]["parts"][0]["text"]
    assert contents[1]["role"] == "model"


# ---------------------------------------------------------------- error handling


@pytest.mark.asyncio
async def test_sdk_exception_is_converted_to_llm_error() -> None:
    llm = GeminiChatLLM(api_key="k", model="m")
    _wire_client(llm, side_effect=RuntimeError("boom"))

    with pytest.raises(LLMError) as exc_info:
        await llm.chat(user_text="hi", history=[], preferences=[])
    assert "Gemini 调用失败" in str(exc_info.value)
    assert "boom" in str(exc_info.value)


@pytest.mark.asyncio
async def test_empty_response_is_converted_to_llm_error() -> None:
    llm = GeminiChatLLM(api_key="k", model="m")
    _wire_client(llm, response=_make_response(text=None))

    with pytest.raises(LLMError) as exc_info:
        await llm.chat(user_text="hi", history=[], preferences=[])
    assert "空响应" in str(exc_info.value)


@pytest.mark.asyncio
async def test_empty_string_response_is_converted_to_llm_error() -> None:
    llm = GeminiChatLLM(api_key="k", model="m")
    _wire_client(llm, response=_make_response(text=""))

    with pytest.raises(LLMError) as exc_info:
        await llm.chat(user_text="hi", history=[], preferences=[])
    assert "空响应" in str(exc_info.value)


@pytest.mark.asyncio
async def test_missing_api_key_raises_llm_error() -> None:
    llm = GeminiChatLLM(api_key="", model="gemini-test")
    with pytest.raises(LLMError) as exc_info:
        await llm.chat(user_text="hi", history=[], preferences=[])
    assert "GEMINI_API_KEY" in str(exc_info.value)


@pytest.mark.asyncio
async def test_missing_model_raises_llm_error() -> None:
    llm = GeminiChatLLM(api_key="k", model="")
    with pytest.raises(LLMError) as exc_info:
        await llm.chat(user_text="hi", history=[], preferences=[])
    assert "GEMINI_MODEL" in str(exc_info.value)


# ---------------------------------------------------------------- async hygiene


@pytest.mark.asyncio
async def test_no_runtime_warning_no_dangling_coroutine(
    recwarn: pytest.WarningsRecorder,
) -> None:
    """Calling chat() must not leave a coroutine unawaited.

    The previous implementation wrapped the async SDK in
    ``asyncio.to_thread(lambda: client.aio.models.generate_content(...))``,
    which built a coroutine in a worker thread and never awaited it. We
    assert here that no RuntimeWarning (e.g. "coroutine was never awaited")
    is emitted.
    """
    llm = GeminiChatLLM(api_key="k", model="m")
    _wire_client(llm, response=_make_response("ok"))
    await llm.chat(user_text="hi", history=[], preferences=[])
    # recwarn is the WarningsRecorder exposed by pytest; pytest will fail
    # the test if any error-level warning leaked.
    offending = [w for w in recwarn.list if "never awaited" in str(w.message)]
    assert not offending, offending


# --------------------------------------------------- GenerateContentConfig wiring


@pytest.mark.asyncio
async def test_generate_content_config_is_proper_sdk_object() -> None:
    """The google-genai SDK accepts GenerateContentConfig, not a plain
    dict, for ``thinking_config``. We assert that we pass a real
    ``GenerateContentConfig`` instance.
    """
    from google.genai import types as genai_types

    llm = GeminiChatLLM(api_key="k", model="m")
    generate = _wire_client(llm, response=_make_response("ok"))

    await llm.chat(user_text="hi", history=[], preferences=[])

    cfg = generate.call_args.kwargs["config"]
    assert isinstance(cfg, genai_types.GenerateContentConfig)


@pytest.mark.asyncio
async def test_generate_content_config_token_and_temperature() -> None:
    llm = GeminiChatLLM(api_key="k", model="m")
    generate = _wire_client(llm, response=_make_response("ok"))

    await llm.chat(user_text="hi", history=[], preferences=[])

    cfg = generate.call_args.kwargs["config"]
    assert cfg.max_output_tokens == 512
    assert cfg.temperature == 0.6


@pytest.mark.asyncio
async def test_thinking_config_minimal_and_no_include() -> None:
    """Gemini 3.5 Flash defaults to consuming part of the output budget
    on internal "thinking". We must explicitly switch to MINIMAL and
    disable ``include_thoughts`` so the budget goes to the reply.
    """
    llm = GeminiChatLLM(api_key="k", model="m")
    generate = _wire_client(llm, response=_make_response("ok"))

    await llm.chat(user_text="hi", history=[], preferences=[])

    cfg = generate.call_args.kwargs["config"]
    assert cfg.thinking_config is not None
    assert cfg.thinking_config.thinking_level.value == "MINIMAL"
    assert cfg.thinking_config.include_thoughts is False


@pytest.mark.asyncio
async def test_generate_content_awaited_exactly_once_with_config() -> None:
    llm = GeminiChatLLM(api_key="k", model="m")
    generate = _wire_client(llm, response=_make_response("ok"))

    text = await llm.chat(user_text="hi", history=[], preferences=[])
    assert text == "ok"
    assert generate.await_count == 1
    assert generate.call_count == 1


@pytest.mark.asyncio
async def test_music_tool_call_uses_declared_tools_and_returns_structured_request() -> None:
    llm = GeminiChatLLM(api_key="k", model="gemini-3.5-flash")
    response = _make_response()
    call = MagicMock()
    call.name = "adjust_volume"
    call.args = {"direction": "down"}
    response.function_calls = [call]
    generate = _wire_client(llm, response=response)

    result = await llm.music_tool_call(
        user_text="把声音调到刚好能听见",
        history=[],
        preferences=[],
        playback={"status": "playing", "volume": 60, "current_track": None},
    )

    assert result.text is None
    assert result.tool_call is not None
    assert result.tool_call.name == "adjust_volume"
    assert result.tool_call.arguments == {"direction": "down"}
    cfg = generate.call_args.kwargs["config"]
    assert cfg.temperature == 0.2
    assert cfg.tools is not None
    tool_names = [declaration.name for declaration in cfg.tools[0].function_declarations]
    assert tool_names == [
        "control_playback",
        "adjust_volume",
        "play_song",
        "play_artist",
        "search_catalog",
        "browse_catalog",
        "select_catalog_tracks",
        "play_catalog_track",
        "recommend_and_play",
    ]
    artist_declaration = next(
        declaration
        for declaration in cfg.tools[0].function_declarations
        if declaration.name == "play_artist"
    )
    assert "exclude_current" in artist_declaration.parameters_json_schema["properties"]
