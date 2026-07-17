"""Integration tests for the api-enhanced adapter using respx.

These tests do NOT make real network calls — respx intercepts httpx.AsyncClient
requests and returns canned payloads that mirror what the upstream service
actually returns.
"""

from __future__ import annotations

import pytest
import respx
from httpx import AsyncClient, Response

from app.music.api_enhanced_provider import ApiEnhancedMusicProvider

CLOUDSEARCH_PAYLOAD = {
    "code": 200,
    "result": {
        "songCount": 2,
        "songs": [
            {
                "id": 210049,
                "name": "晴天",
                "ar": [{"id": 6452, "name": "周杰伦"}],
                "al": {"id": 1, "name": "叶惠美"},
                "dt": 269000,
                "fee": 1,
                "mark": 17179877376,
            },
            {
                "id": 210050,
                "name": "稻香",
                "ar": [{"id": 6452, "name": "周杰伦"}],
                "al": {"id": 2, "name": "魔杰座"},
                "dt": 223000,
                "fee": 0,
                "mark": 0,
            },
        ],
    },
}

SONG_URL_PAYLOAD = {
    "code": 200,
    "data": [
        {
            "id": 210049,
            "url": "http://m802.music.126.net/example/sample.mp3",
            "br": 320000,
            "size": 9000000,
            "type": "mp3",
            "level": "standard",
            "code": 200,
            "fee": 1,
        }
    ],
}

TOPLIST_PAYLOAD = {
    "code": 200,
    "list": [
        {"id": 3778678, "name": "热歌榜"},
        {"id": 3779629, "name": "新歌榜"},
    ],
}

PLAYLIST_TRACKS_PAYLOAD = {
    "code": 200,
    "songs": CLOUDSEARCH_PAYLOAD["result"]["songs"],
}


@pytest.fixture
async def provider():
    # Use a shared AsyncClient so respx can intercept everything deterministically.
    client = AsyncClient(base_url="http://api.test", timeout=5.0)
    p = ApiEnhancedMusicProvider(
        base_url="http://api.test", timeout=5.0, client=client
    )
    try:
        yield p
    finally:
        await client.aclose()


@pytest.mark.asyncio
async def test_search_returns_normalized_tracks(provider: ApiEnhancedMusicProvider) -> None:
    with respx.mock(base_url="http://api.test") as router:
        route = router.post("/cloudsearch").mock(
            return_value=Response(200, json=CLOUDSEARCH_PAYLOAD)
        )
        tracks = await provider.search("周杰伦", limit=10)

    assert route.called
    assert len(tracks) == 2
    first = tracks[0]
    assert first.id == "210049"
    assert first.name == "晴天"
    assert first.artists == ["周杰伦"]
    assert first.album == "叶惠美"
    assert first.duration_ms == 269000
    assert first.source == "api_enhanced"
    assert first.playable_url is None
    assert first.extra.get("fee") == 1
    assert route.calls[0].request.headers["x-apicache-bypass"] == "1"


@pytest.mark.asyncio
async def test_search_handles_missing_fields_gracefully(
    provider: ApiEnhancedMusicProvider,
) -> None:
    payload = {
        "code": 200,
        "result": {
            "songs": [
                {"id": 1, "name": "孤曲"},  # no artists, no album, no dt
            ]
        },
    }
    with respx.mock(base_url="http://api.test") as router:
        router.post("/cloudsearch").mock(return_value=Response(200, json=payload))
        tracks = await provider.search("孤曲")
    assert len(tracks) == 1
    assert tracks[0].artists == []
    assert tracks[0].album is None
    assert tracks[0].duration_ms is None


@pytest.mark.asyncio
async def test_search_non_200_returns_empty_list(
    provider: ApiEnhancedMusicProvider,
) -> None:
    payload = {"code": 301, "msg": "需要登录"}
    with respx.mock(base_url="http://api.test") as router:
        router.post("/cloudsearch").mock(return_value=Response(200, json=payload))
        tracks = await provider.search("周杰伦")
    assert tracks == []


@pytest.mark.asyncio
async def test_get_playable_url_returns_url(provider: ApiEnhancedMusicProvider) -> None:
    with respx.mock(base_url="http://api.test") as router:
        route = router.get("/song/url/v1").mock(
            return_value=Response(200, json=SONG_URL_PAYLOAD)
        )
        url = await provider.get_playable_url("210049")
    assert route.called
    assert route.calls[0].request.headers["x-apicache-bypass"] == "1"
    assert dict(route.calls[0].request.url.params) == {
        "id": "210049",
        "level": "standard",
    }
    assert url == "http://m802.music.126.net/example/sample.mp3"


@pytest.mark.asyncio
async def test_recommendation_candidates_use_hot_chart_and_bypass_post_cache(
    provider: ApiEnhancedMusicProvider,
) -> None:
    with respx.mock(base_url="http://api.test") as router:
        toplist = router.post("/toplist").mock(
            return_value=Response(200, json=TOPLIST_PAYLOAD)
        )
        tracks = router.post("/playlist/track/all").mock(
            return_value=Response(200, json=PLAYLIST_TRACKS_PAYLOAD)
        )
        result = await provider.recommendation_candidates(None, limit=2)

    assert [track.name for track in result] == ["晴天", "稻香"]
    assert toplist.calls[0].request.headers["x-apicache-bypass"] == "1"
    assert tracks.calls[0].request.headers["x-apicache-bypass"] == "1"
    assert tracks.calls[0].request.content == b'{"id":"3778678","limit":2,"offset":0}'


@pytest.mark.asyncio
async def test_recommendation_candidates_use_tagged_playlist(
    provider: ApiEnhancedMusicProvider,
) -> None:
    playlist_payload = {"code": 200, "playlists": [{"id": 12345, "name": "华语精选"}]}
    with respx.mock(base_url="http://api.test") as router:
        playlists = router.post("/top/playlist").mock(
            return_value=Response(200, json=playlist_payload)
        )
        tracks = router.post("/playlist/track/all").mock(
            return_value=Response(200, json=PLAYLIST_TRACKS_PAYLOAD)
        )
        result = await provider.recommendation_candidates("华语", limit=2)

    assert [track.id for track in result] == ["210049", "210050"]
    assert playlists.calls[0].request.headers["x-apicache-bypass"] == "1"
    assert b'"cat":"\xe5\x8d\x8e\xe8\xaf\xad"' in playlists.calls[0].request.content
    assert b'"id":"12345"' in tracks.calls[0].request.content


@pytest.mark.asyncio
async def test_get_playable_url_rejects_a_response_for_another_track(
    provider: ApiEnhancedMusicProvider,
) -> None:
    payload = {
        "code": 200,
        "data": [{**SONG_URL_PAYLOAD["data"][0], "id": 210050}],
    }
    with respx.mock(base_url="http://api.test") as router:
        router.get("/song/url/v1").mock(return_value=Response(200, json=payload))
        url = await provider.get_playable_url("210049")
    assert url is None


@pytest.mark.asyncio
async def test_get_playable_url_returns_none_when_missing(
    provider: ApiEnhancedMusicProvider,
) -> None:
    payload = {"code": 200, "data": [{"id": 1, "code": 200, "url": None}]}
    with respx.mock(base_url="http://api.test") as router:
        router.get("/song/url/v1").mock(return_value=Response(200, json=payload))
        url = await provider.get_playable_url("1")
    assert url is None


@pytest.mark.asyncio
async def test_http_error_wrapped(provider: ApiEnhancedMusicProvider) -> None:
    from app.music.api_enhanced_provider import MusicProviderError

    with respx.mock(base_url="http://api.test") as router:
        router.post("/cloudsearch").mock(return_value=Response(500, json={}))
        with pytest.raises(MusicProviderError):
            await provider.search("周杰伦")
