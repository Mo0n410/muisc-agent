from __future__ import annotations

import logging
import time
from typing import Any

import httpx

from app.music.provider import MusicProvider
from app.schemas import TrackDTO

logger = logging.getLogger(__name__)


class MusicProviderError(RuntimeError):
    """Raised when the upstream music API is unreachable or misbehaves."""


class ApiEnhancedMusicProvider(MusicProvider):
    """Adapter for https://github.com/neteasecloudmusicapienhanced/api-enhanced.

    See docs/music-api-mapping.md for the mapping we rely on. Tested against a
    live local instance during development, but the provider never logs any
    cookies, tokens or API keys.
    """

    name = "api_enhanced"

    SEARCH_PATH = "/cloudsearch"
    SONG_URL_PATH = "/song/url/v1"
    TOPLIST_PATH = "/toplist"
    TOP_PLAYLIST_PATH = "/top/playlist"
    PLAYLIST_TRACKS_PATH = "/playlist/track/all"
    HOT_SONG_LIST_NAME = "热歌榜"
    _TOPLIST_CACHE_SECONDS = 15 * 60
    DEFAULT_LEVEL = "standard"
    # api-enhanced caches every successful route by URL and cookies, but does
    # not include a POST JSON body in that cache key. Playback URL requests
    # differ precisely in their body ``id``, so they must bypass that cache.
    _CACHE_BYPASS_HEADERS = {"x-apicache-bypass": "1"}

    def __init__(
        self,
        base_url: str,
        timeout: float,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout
        self._client = client
        self._owns_client = client is None
        self._toplist_ids: dict[str, str] = {}
        self._toplist_cached_at = 0.0

    async def _ensure_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                base_url=self._base_url,
                timeout=self._timeout,
                headers={"Content-Type": "application/json"},
            )
        return self._client

    async def aclose(self) -> None:
        if self._client is not None and self._owns_client:
            await self._client.aclose()
            self._client = None

    async def _post(
        self,
        path: str,
        payload: dict[str, Any],
        *,
        headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        return await self._request("POST", path, payload, headers=headers)

    async def _get(
        self,
        path: str,
        params: dict[str, Any],
        *,
        headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        return await self._request("GET", path, params, headers=headers)

    async def _request(
        self,
        method: str,
        path: str,
        payload: dict[str, Any],
        *,
        headers: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        client = await self._ensure_client()
        try:
            response = await client.request(
                method,
                path,
                headers=headers,
                json=payload if method == "POST" else None,
                params=payload if method == "GET" else None,
            )
        except httpx.HTTPError as exc:
            raise MusicProviderError(f"music api unreachable: {exc}") from exc
        if response.status_code < 200 or response.status_code >= 300:
            raise MusicProviderError(
                f"music api returned HTTP {response.status_code} for {path}"
            )
        try:
            return response.json()
        except ValueError as exc:
            raise MusicProviderError(f"music api returned invalid JSON: {exc}") from exc

    async def search(self, query: str, limit: int = 10) -> list[TrackDTO]:
        if not query.strip():
            return []
        data = await self._post(
            self.SEARCH_PATH,
            {"keywords": query, "type": 1, "limit": limit, "offset": 0},
            # api-enhanced caches POST routes without including the request
            # body in its cache key. A stale cloudsearch response can make a
            # completely unrelated track look like the current query result.
            headers=self._CACHE_BYPASS_HEADERS,
        )
        if data.get("code") != 200:
            logger.info("cloudsearch non-200 code=%s", data.get("code"))
            return []
        result = data.get("result") or {}
        songs = result.get("songs") or []
        tracks: list[TrackDTO] = []
        for raw in songs:
            track = _coerce_search_result(raw)
            if track is not None:
                tracks.append(track)
            if len(tracks) >= limit:
                break
        return tracks

    async def get_playable_url(self, track_id: str) -> str | None:
        if not track_id:
            return None
        # api-enhanced accepts this endpoint over both methods, but its xeapi
        # handler currently returns a business 404 for JSON POST payloads.
        data = await self._get(
            self.SONG_URL_PATH,
            {"id": str(track_id), "level": self.DEFAULT_LEVEL},
            headers=self._CACHE_BYPASS_HEADERS,
        )
        if data.get("code") != 200:
            logger.info("song/url/v1 non-200 code=%s", data.get("code"))
            return None
        items = data.get("data") or []
        if not items:
            return None
        # ``song/url/v1`` is requested for one ID. Never silently send mpv
        # the first URL from a malformed/stale multi-item response: that can
        # make the UI name one song while the audio is another one.
        requested_id = str(track_id)
        item = next(
            (
                candidate
                for candidate in items
                if isinstance(candidate, dict)
                and str(candidate.get("id")) == requested_id
            ),
            None,
        )
        if item is None:
            logger.warning("song/url/v1 response did not contain requested track id")
            return None
        if item.get("code") != 200:
            return None
        url = item.get("url")
        if not url:
            return None
        return str(url)

    async def recommendation_candidates(
        self, category: str | None, limit: int = 20
    ) -> list[TrackDTO]:
        """Load chart or tag-playlist tracks without trusting POST cache data."""
        requested_limit = max(1, min(limit, 50))
        if category:
            playlist_data = await self._post(
                self.TOP_PLAYLIST_PATH,
                {"cat": category, "order": "hot", "limit": 5, "offset": 0},
                headers=self._CACHE_BYPASS_HEADERS,
            )
            if playlist_data.get("code") != 200:
                logger.info("top/playlist non-200 code=%s", playlist_data.get("code"))
                return []
            playlists = playlist_data.get("playlists") or []
            playlist_id = next(
                (
                    str(item.get("id"))
                    for item in playlists
                    if isinstance(item, dict) and item.get("id") is not None
                ),
                None,
            )
            if playlist_id is None:
                return []
            return await self._playlist_tracks(playlist_id, requested_limit)

        hot_list_id = await self._toplist_id(self.HOT_SONG_LIST_NAME)
        if hot_list_id is None:
            return []
        return await self._playlist_tracks(hot_list_id, requested_limit)

    async def _toplist_id(self, name: str) -> str | None:
        now = time.monotonic()
        if now - self._toplist_cached_at >= self._TOPLIST_CACHE_SECONDS:
            data = await self._post(
                self.TOPLIST_PATH, {}, headers=self._CACHE_BYPASS_HEADERS
            )
            if data.get("code") != 200:
                logger.info("toplist non-200 code=%s", data.get("code"))
                return None
            self._toplist_ids = {
                str(item.get("name")): str(item.get("id"))
                for item in (data.get("list") or [])
                if isinstance(item, dict)
                and item.get("name")
                and item.get("id") is not None
            }
            self._toplist_cached_at = now
        return self._toplist_ids.get(name)

    async def _playlist_tracks(self, playlist_id: str, limit: int) -> list[TrackDTO]:
        data = await self._post(
            self.PLAYLIST_TRACKS_PATH,
            {"id": playlist_id, "limit": limit, "offset": 0},
            headers=self._CACHE_BYPASS_HEADERS,
        )
        if data.get("code") != 200:
            logger.info("playlist/track/all non-200 code=%s", data.get("code"))
            return []
        tracks: list[TrackDTO] = []
        for raw in data.get("songs") or []:
            track = _coerce_search_result(raw)
            if track is not None:
                tracks.append(track)
            if len(tracks) >= limit:
                break
        return tracks


def _coerce_search_result(raw: dict[str, Any]) -> TrackDTO | None:
    if not isinstance(raw, dict):
        return None
    song_id = raw.get("id")
    if song_id is None:
        return None
    name = str(raw.get("name") or "").strip()
    if not name:
        return None
    artists_raw = raw.get("ar") or raw.get("artists") or []
    artists: list[str] = []
    for artist in artists_raw:
        if not isinstance(artist, dict):
            continue
        artist_name = str(artist.get("name") or "").strip()
        if artist_name:
            artists.append(artist_name)
    album_raw = raw.get("al") or raw.get("album") or {}
    album = None
    if isinstance(album_raw, dict):
        album = album_raw.get("name")
    duration_ms = raw.get("dt")
    try:
        duration_value: int | None = int(duration_ms) if duration_ms is not None else None
    except (TypeError, ValueError):
        duration_value = None
    extra: dict[str, Any] = {}
    for key in ("fee", "mark", "pop", "mv"):
        if key in raw:
            extra[key] = raw[key]
    return TrackDTO(
        id=str(song_id),
        name=name,
        artists=artists,
        album=album,
        duration_ms=duration_value,
        playable_url=None,
        source="api_enhanced",
        extra=extra,
    )
