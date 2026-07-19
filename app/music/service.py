from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass, field
from enum import Enum

from app.music.player import AudioPlayer, PlayerError
from app.music.provider import MusicProvider
from app.schemas import MusicRequestKind, PlaybackStateDTO, TrackDTO


class _ArtistValidation(Enum):
    """Result of validating a Router-supplied artist candidate.

    The three states exist because *unknown* and *known-bad* are not
    the same thing: if the catalogue search fails for any reason we
    MUST NOT fall back to a first-hit play, because we cannot tell
    whether the first hit is a real version of the requested song or
    a cover by a different artist.
    """

    VALID = "valid"          # Provider reachable AND artist matches an entry.
    INVALID = "invalid"      # Provider reachable AND artist is NOT a real artist.
    UNAVAILABLE = "unavailable"  # Provider unreachable; we cannot decide.

logger = logging.getLogger(__name__)


STATUS_IDLE = "idle"
STATUS_PLAYING = "playing"
STATUS_PAUSED = "paused"


@dataclass
class SessionMusicState:
    search_results: list[TrackDTO] = field(default_factory=list)
    queue: list[TrackDTO] = field(default_factory=list)
    queue_index: int | None = None
    status: str = STATUS_IDLE
    volume: int = 60
    last_error: str | None = None


@dataclass
class PlayResult:
    reply: str
    playback: PlaybackStateDTO
    tracks: list[TrackDTO] = field(default_factory=list)
    played_track: TrackDTO | None = None


class MusicService:
    """Global single-player state + orchestration over provider/player.

    The application owns one mpv process, so playback state must have the
    same scope. ``session_id`` remains on public methods for the caller API
    and for session-scoped context maintained by the orchestrator, but it
    must not create a second, stale view of the physical player.
    """

    def __init__(
        self,
        provider: MusicProvider,
        player: AudioPlayer,
        default_volume: int = 60,
    ) -> None:
        self._provider = provider
        self._player = player
        self._default_volume = max(0, min(100, default_volume))
        self._state = SessionMusicState(volume=self._default_volume)
        self._state_lock = asyncio.Lock()
        # Tracks temporarily paused by voice_cli while it announces a newly
        # started song. This is separate from a user-visible pause: it is
        # never persisted or returned as a PlayResult.
        self._voice_reply_pause_track_id: str | None = None

    @property
    def provider_name(self) -> str:
        return self._provider.name

    async def _state_for(self, session_id: str) -> tuple[SessionMusicState, asyncio.Lock]:
        # There is one local audio output and one MpvPlayer instance. Do not
        # keep session-local state that could claim a different track is
        # playing after another session has taken control.
        del session_id
        return self._state, self._state_lock

    async def _refresh_runtime_status(self, state: SessionMusicState) -> None:
        """Synchronise ``state.status`` with the actual player runtime.

        We synchronously ask the player what it is doing right now. A
        successful answer overwrites ``state.status`` (so a track that
        finished naturally is reflected as "idle"). When the player cannot
        report its status (transient IPC failure, PlayerError), we keep
        the previous status and just log a warning — we never let a
        temporary probe error turn a real "playing" session into "idle".
        """
        try:
            runtime = await self._player.get_status()
        except PlayerError as exc:
            logger.warning(
                "player.get_status failed; keeping previous status: %s", exc
            )
            return
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "player.get_status raised unexpectedly; keeping previous status: %s",
                exc,
            )
            return
        if runtime in (STATUS_IDLE, STATUS_PAUSED, STATUS_PLAYING):
            state.status = runtime

    async def search(self, session_id: str, query: str, limit: int) -> PlayResult:
        state, lock = await self._state_for(session_id)
        async with lock:
            try:
                search_started = time.perf_counter()
                tracks = await self._provider.search(query, limit=limit)
                logger.info(
                    "Music provider search completed: operation=search elapsed=%.3fs results=%d",
                    time.perf_counter() - search_started,
                    len(tracks),
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning("provider.search failed: %s", exc)
                state.last_error = str(exc)
                return PlayResult(
                    reply="音乐服务暂时不可用，请稍后再试。",
                    playback=self.snapshot(state),
                    tracks=[],
                )
            state.search_results = tracks
            state.last_error = None
            if not tracks:
                return PlayResult(
                    reply=f"没有找到与「{query}」相关的歌曲。",
                    playback=self.snapshot(state),
                    tracks=[],
                )
            lines = [f"{i + 1}. {t.name} - {', '.join(t.artists) or '未知歌手'}" for i, t in enumerate(tracks)]
            return PlayResult(
                reply="找到以下歌曲：\n" + "\n".join(lines),
                playback=self.snapshot(state),
                tracks=tracks,
            )

    async def search_catalog_playable(self, query: str, limit: int = 10) -> list[TrackDTO]:
        """Return URL-verified catalog matches without changing playback state.

        This is the read-only boundary used by model-assisted catalog search.
        The caller may expose only opaque references and display metadata to a
        model; playable URLs never leave this service.
        """
        try:
            search_started = time.perf_counter()
            matches = await self._provider.search(query, limit=max(1, min(limit, 20)))
            logger.info(
                "Music provider search completed: operation=catalog_search elapsed=%.3fs results=%d",
                time.perf_counter() - search_started,
                len(matches),
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("provider.search failed during catalog search: %s", exc)
            return []

        playable: list[TrackDTO] = []
        seen_ids: set[str] = set()
        url_started = time.perf_counter()
        for track in matches:
            if not track.id or track.id in seen_ids:
                continue
            seen_ids.add(track.id)
            url = track.playable_url
            if not url:
                try:
                    url = await self._provider.get_playable_url(track.id)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("provider.get_playable_url failed in catalog search: %s", exc)
                    continue
            if url:
                playable.append(track.model_copy(update={"playable_url": url}))
        logger.info(
            "Music URL verification completed: operation=catalog_search elapsed=%.3fs candidates=%d",
            time.perf_counter() - url_started,
            len(playable),
        )
        logger.info(
            "Catalog search completed: source=search metadata_matches=%d "
            "playable_candidates=%d",
            len(matches),
            len(playable),
        )
        return playable

    async def browse_catalog_playable(
        self, category: str, limit: int = 10
    ) -> list[TrackDTO]:
        """Return URL-verified tracks from a curated catalog category.

        Scene language such as "安静一点" is not a song-title query.  This
        read-only lookup deliberately uses the provider's playlist/chart path
        and leaves the global player state untouched.
        """
        if limit <= 0:
            return []
        try:
            browse_started = time.perf_counter()
            candidates = await self._provider.recommendation_candidates(
                category, limit=max(12, min(limit * 4, 50))
            )
            logger.info(
                "Music provider browse completed: elapsed=%.3fs results=%d",
                time.perf_counter() - browse_started,
                len(candidates),
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("provider catalog browse failed: %s", exc)
            return []

        unique: list[TrackDTO] = []
        seen_ids: set[str] = set()
        for track in candidates:
            if not track.id or track.id in seen_ids:
                continue
            seen_ids.add(track.id)
            unique.append(track)

        url_started = time.perf_counter()
        playable = await self._verify_playable_candidates(
            unique[:12],
            limit=limit,
            preserve_order=False,
        )
        logger.info(
            "Music URL verification completed: operation=catalog_browse elapsed=%.3fs candidates=%d",
            time.perf_counter() - url_started,
            len(playable),
        )
        logger.info(
            "Catalog search completed: source=browse metadata_matches=%d "
            "playable_candidates=%d",
            len(candidates),
            len(playable),
        )
        return playable

    async def resolve_recommendation_tracks(
        self, candidates: list[tuple[str, str | None]], *, limit: int = 5
    ) -> list[TrackDTO]:
        """Resolve only *playable* named recommendations without starting them.

        A recommendation is not an explicit request for a particular song.
        Therefore an upstream search hit alone is insufficient: before the
        assistant presents it (or uses it for ``换一首``), we must obtain its
        playable URL. Unplayable and unverified candidates are skipped so the
        assistant can try another recommendation instead of exposing a
        copyright/availability failure for a song the user did not choose.

        This intentionally bypasses a session's ``search_results``: resolving
        chat recommendations must not change the user's normal search list.
        """
        resolved: list[TrackDTO] = []
        seen_ids: set[str] = set()
        for raw_title, artist in candidates[:limit]:
            title = raw_title.strip()
            if not title:
                continue
            queries = [f"{artist} {title}"] if artist else []
            queries.append(title)
            matches: list[TrackDTO] = []
            seen_match_ids: set[str] = set()
            for query in queries:
                try:
                    search_matches = await self._provider.search(query, limit=10)
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "provider.search failed resolving recommendation: %s", exc
                    )
                    continue
                for track in search_matches:
                    if track.id not in seen_match_ids:
                        matches.append(track)
                        seen_match_ids.add(track.id)
            expected = self._clean_track_name(title).casefold()
            exact_matches = [
                track
                for track in matches
                if self._clean_track_name(track.name).casefold() == expected
            ]
            if artist:
                wanted_artist = artist.casefold()
                exact_matches = [
                    track
                    for track in exact_matches
                    if any(
                        name.strip().casefold() == wanted_artist
                        for name in track.artists
                    )
                ]

            # Search results can contain more than one version of the exact
            # song. Keep trying exact matches until a playable version is
            # found; an unavailable first hit must not hide a later playable
            # one from a generic recommendation.
            for exact in exact_matches:
                if exact.id in seen_ids:
                    continue
                playable = await self._with_playable_url(exact)
                if playable is None:
                    continue
                resolved.append(playable)
                seen_ids.add(exact.id)
                break
        return resolved

    async def curated_recommendation_tracks(
        self,
        category: str | None,
        *,
        limit: int,
        exclude_track: TrackDTO | None = None,
        exclude_tracks: list[TrackDTO] | None = None,
        exclude_artists: set[str] | None = None,
    ) -> list[TrackDTO]:
        """Resolve verified chart/playlist candidates for generic requests.

        This deliberately leaves normal search state untouched. Curated
        sources are only a recommendation input; each returned track still
        needs an individual URL check before the assistant can offer it.
        """
        if limit <= 0:
            return []
        try:
            candidates = await self._provider.recommendation_candidates(
                category, limit=max(12, limit * 4)
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("provider curated recommendation lookup failed: %s", exc)
            return []

        filtered: list[TrackDTO] = []
        seen_ids: set[str] = set()
        excluded = ([exclude_track] if exclude_track is not None else []) + (
            exclude_tracks or []
        )
        for track in candidates:
            if not track.id or track.id in seen_ids:
                continue
            seen_ids.add(track.id)
            if self._matches_any_excluded_track(track, None, excluded):
                continue
            if self._has_excluded_artist(track, exclude_artists):
                continue
            filtered.append(track)

        # URL checks are independent network calls. Bound the fan-out so a
        # large upstream playlist cannot turn one recommendation into a burst.
        return await self._verify_playable_candidates(
            filtered[:12],
            limit=limit,
            preserve_order=True,
        )

    async def _verify_playable_candidates(
        self,
        candidates: list[TrackDTO],
        *,
        limit: int,
        preserve_order: bool,
    ) -> list[TrackDTO]:
        """Verify URLs concurrently and cancel requests no longer needed.

        Single-song playback keeps the provider's candidate order, while a
        catalog only needs enough verified entries for opaque model refs and
        can accept them as soon as they arrive.
        """
        if limit <= 0 or not candidates:
            return []
        tasks = [asyncio.create_task(self._with_playable_url(track)) for track in candidates]
        selected: list[TrackDTO] = []
        try:
            if preserve_order:
                pending = set(tasks)
                completed: dict[int, TrackDTO | None] = {}
                next_index = 0
                while pending:
                    done, pending = await asyncio.wait(
                        pending,
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    for task in done:
                        completed[tasks.index(task)] = task.result()
                    while next_index in completed:
                        track = completed.pop(next_index)
                        next_index += 1
                        if track is not None:
                            selected.append(track)
                            if len(selected) >= limit:
                                return selected
            else:
                for task in asyncio.as_completed(tasks):
                    track = await task
                    if track is None:
                        continue
                    selected.append(track)
                    if len(selected) >= limit:
                        return selected
            return selected
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    async def find_playable_recommendation_alternatives(
        self,
        candidates: list[tuple[str, str | None]],
        *,
        limit: int = 1,
        exclude_track: TrackDTO | None = None,
        exclude_tracks: list[TrackDTO] | None = None,
        exclude_artists: set[str] | None = None,
    ) -> list[TrackDTO]:
        """Find distinct, verified generic-recommendation fallbacks.

        This is used both when a model named an unavailable track and when it
        supplied too few titles for a user who explicitly asked for a list.
        Candidate artists are searched in order; every selected item has its
        stream URL verified before it can be presented to the user.
        """
        if limit <= 0:
            return []

        selected: list[TrackDTO] = []
        excluded = list(exclude_tracks or [])
        if exclude_track is not None:
            excluded.append(exclude_track)
        for title, artist in candidates:
            query = artist.strip() if artist and artist.strip() else title.strip()
            if not query:
                continue
            try:
                matches = await self._provider.search(query, limit=10)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "provider.search failed finding recommendation fallback: %s", exc
                )
                continue
            for track in matches:
                if self._matches_any_excluded_track(track, None, excluded):
                    continue
                if self._has_excluded_artist(track, exclude_artists):
                    continue
                playable = await self._with_playable_url(track)
                if playable is None:
                    continue
                selected.append(playable)
                excluded.append(playable)
                if len(selected) >= limit:
                    return selected
        return selected

    async def find_playable_recommendation_alternative(
        self,
        candidates: list[tuple[str, str | None]],
        *,
        exclude_track: TrackDTO | None = None,
        exclude_tracks: list[TrackDTO] | None = None,
        exclude_artists: set[str] | None = None,
    ) -> TrackDTO | None:
        """Choose one verified fallback for a generic recommendation."""
        alternatives = await self.find_playable_recommendation_alternatives(
            candidates,
            limit=1,
            exclude_track=exclude_track,
            exclude_tracks=exclude_tracks,
            exclude_artists=exclude_artists,
        )
        return alternatives[0] if alternatives else None

    async def find_playable_alternative(
        self,
        session_id: str,
        *,
        exclude_track: TrackDTO | None = None,
        exclude_tracks: list[TrackDTO] | None = None,
        exclude_artists: set[str] | None = None,
    ) -> TrackDTO | None:
        """Find a playable replacement related to the current track.

        This is a fallback for an unqualified ``换一首`` request when the LLM
        suggested only unavailable songs. The current artist is used as the
        provider query so a new, verified track can still be played without
        exposing a failed recommendation to the user.
        """
        state, lock = await self._state_for(session_id)
        async with lock:
            current = exclude_track
            if current is None and state.queue_index is not None:
                if 0 <= state.queue_index < len(state.queue):
                    current = state.queue[state.queue_index]
            if current is None:
                return None

            queries = [artist.strip() for artist in current.artists if artist.strip()]
            for query in queries:
                try:
                    matches = await self._provider.search(query, limit=10)
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "provider.search failed finding replacement track: %s", exc
                    )
                    continue
                for track in matches:
                    if self._matches_any_excluded_track(
                        track, current, exclude_tracks
                    ):
                        continue
                    if self._has_excluded_artist(track, exclude_artists):
                        continue
                    playable = await self._with_playable_url(track)
                    if playable is not None:
                        return playable
        return None

    async def _with_playable_url(self, track: TrackDTO) -> TrackDTO | None:
        """Return ``track`` with a verified URL, or ``None`` if unavailable."""
        url = track.playable_url
        if not url:
            try:
                url_started = time.perf_counter()
                url = await self._provider.get_playable_url(track.id)
                logger.info(
                    "Music URL lookup completed: operation=play elapsed=%.3fs found=%s",
                    time.perf_counter() - url_started,
                    bool(url),
                )
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "provider.get_playable_url failed resolving recommendation: %s",
                    exc,
                )
                return None
        if not url:
            logger.info(
                "skip unplayable recommendation track_id=%s title=%r",
                track.id,
                track.name,
            )
            return None
        return track.model_copy(update={"playable_url": url})

    @staticmethod
    def _same_track_identity(left: TrackDTO, right: TrackDTO) -> bool:
        """Avoid replacing a song with another result for that same song."""
        return left.name.strip().casefold() == right.name.strip().casefold()

    @classmethod
    def _matches_any_excluded_track(
        cls,
        track: TrackDTO,
        exclude_track: TrackDTO | None,
        exclude_tracks: list[TrackDTO] | None,
    ) -> bool:
        """Whether a generic recommendation repeats one of its local referents."""
        candidates = ([exclude_track] if exclude_track is not None else []) + (
            exclude_tracks or []
        )
        return any(cls._same_track_identity(track, candidate) for candidate in candidates)

    @staticmethod
    def _has_excluded_artist(track: TrackDTO, excluded_artists: set[str] | None) -> bool:
        """Whether ``track`` includes an artist excluded for this local turn."""
        if not excluded_artists:
            return False
        normalized_excluded = {
            artist.strip().casefold() for artist in excluded_artists if artist.strip()
        }
        return any(
            artist.strip().casefold() in normalized_excluded
            for artist in track.artists
            if artist.strip()
        )

    async def play_recommendation(
        self, session_id: str, track: TrackDTO
    ) -> PlayResult:
        """Play a resolved candidate or verify an unresolved recommendation.

        An unresolved candidate only contains the text named by the LLM. It
        is never treated as a playable track directly: we re-enter the normal
        strict artist/title flow before the player can be started.
        """
        if track.id:
            return await self.play_track(session_id, track)
        artist = track.artists[0] if len(track.artists) == 1 else None
        query = f"{artist}的{track.name}" if artist else track.name
        return await self.play(
            session_id,
            query=query,
            artist=artist,
            track_name=track.name if artist else None,
        )

    async def play(
        self,
        session_id: str,
        *,
        query: str | None = None,
        index: int | None = None,
        artist: str | None = None,
        track_name: str | None = None,
        request_kind: MusicRequestKind | None = None,
        exclude_current: bool = False,
        excluded_track_ids: set[str] | None = None,
    ) -> PlayResult:
        # Tool-provided artist/title slots are still only candidates. The
        # music service decides whether to enter strict mode after validating
        # that the artist exists in the upstream structured results.
        strict_candidate_artist = (
            artist.strip() if artist and artist.strip() else None
        )
        strict_candidate_track = (
            track_name.strip() if track_name and track_name.strip() else None
        )
        strict_candidate_mode = bool(
            strict_candidate_artist and strict_candidate_track
        )
        # We enter ``strict_artist`` only after confirming the candidate
        # is a real artist name. ``strict_track`` matches the candidate
        # *and* the upstream track titles.
        strict_artist: str | None = None
        strict_track: str | None = None

        state, lock = await self._state_for(session_id)
        async with lock:
            # 1) explicit index from search results
            if index is not None:
                if not state.search_results:
                    return PlayResult(
                        reply="还没有搜索结果，请先告诉我你想听什么。",
                        playback=self.snapshot(state),
                    )
                if index < 0 or index >= len(state.search_results):
                    return PlayResult(
                        reply=f"当前搜索结果只有 {len(state.search_results)} 首，请输入 1～{len(state.search_results)} 之间的序号。",
                        playback=self.snapshot(state),
                    )
                # Strict mode (post-Validation) also validates the
                # indexed track. Until we have a validated strict_artist
                # we let the index pass through unchanged.
                chosen = state.search_results[index]
                if (
                    strict_artist is not None
                    and strict_track is not None
                    and not self._matches_strict(
                        chosen, strict_artist, strict_track
                    )
                ):
                    return self._strict_miss_reply(
                        strict_artist, strict_track, self.snapshot(state)
                    )
                return await self._play_track(
                    state,
                    chosen,
                    append_to_queue=True,
                    strict_label=(
                        (strict_artist, strict_track)
                        if strict_artist and strict_track
                        else None
                    ),
                )

            # 2) query-based: search, then decide strict / non-strict.
            if query:
                # 2a) search the full query exactly once. Re-use cached
                # state.search_results when possible.
                if (
                    state.search_results
                    and self._full_query_in_results(state, query)
                ):
                    tracks = list(state.search_results)
                else:
                    try:
                        search_started = time.perf_counter()
                        tracks = await self._provider.search(
                            query, limit=10
                        )
                        logger.info(
                            "Music provider search completed: operation=play elapsed=%.3fs results=%d",
                            time.perf_counter() - search_started,
                            len(tracks),
                        )
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("provider.search failed during play: %s", exc)
                        return PlayResult(
                            reply="音乐服务暂时不可用，请稍后再试。",
                            playback=self.snapshot(state),
                        )

                if not tracks:
                    if request_kind is MusicRequestKind.ARTIST_PLAY:
                        return PlayResult(
                            reply=f"没有找到{query}的可播放歌曲。",
                            playback=self.snapshot(state),
                        )
                    return PlayResult(
                        reply=f"没有找到与「{query}」相关的歌曲。",
                        playback=self.snapshot(state),
                    )

                # 2b-d) Result-driven disambiguation.
                #
                # When the router gave us a candidate artist +
                # candidate track, we must NOT use a full-query
                # ``name == query`` match to bypass the artist
                # validation — otherwise a Lucky小爱 cover of
                # "周杰伦的晴天" would play despite the user asking
                # specifically for "周杰伦". The decision tree is:
                #
                #   1. Did the full-query results already contain a
                #      track whose ``artists`` field exactly matches
                #      the candidate artist? If yes, the artist is
                #      confirmed (VALID) and we go straight to the
                #      strict artist + track_name match.
                #   2. Otherwise issue at most one extra
                #      ``provider.search(artist)`` round-trip to
                #      confirm the artist.
                #      * UNAVAILABLE → refuse to play (do not fall
                #        back to a first hit).
                #      * VALID → enter strict mode and refuse covers.
                #      * INVALID → candidate is not a real artist;
                #        NOW we may use a full-query title match,
                #        and otherwise fall back to a first hit.
                #   3. Without a candidate, the legacy non-strict
                #      path runs (full-query title match then first
                #      hit).
                if strict_candidate_mode:
                    if self._artist_in_tracks(
                        tracks, strict_candidate_artist
                    ):
                        # Step 1: artist already confirmed by the
                        # full-query result. No extra round-trip.
                        artist_validation = _ArtistValidation.VALID
                    else:
                        # Step 2: confirm the artist via a single
                        # extra search on the artist name.
                        artist_validation = (
                            await self._validate_artist_in_catalogue(
                                strict_candidate_artist
                            )
                        )
                    if artist_validation is _ArtistValidation.UNAVAILABLE:
                        return self._unavailable_strict_reply(
                            strict_candidate_artist,
                            strict_candidate_track,
                            self.snapshot(state),
                        )
                    if artist_validation is _ArtistValidation.VALID:
                        strict_artist = strict_candidate_artist
                        strict_track = strict_candidate_track
                        # Step 1 cont.: strict match in the existing
                        # ``tracks`` list. Never use a full-query title
                        # match here — the user asked for a specific
                        # artist, and "周杰伦的晴天" matching a
                        # Lucky小爱 cover must be rejected.
                        match = self._find_strict_match(
                            tracks, strict_artist, strict_track
                        )
                        state.search_results = tracks
                        if match is None:
                            return self._strict_miss_reply(
                                strict_artist,
                                strict_track,
                                self.snapshot(state),
                            )
                        state.search_results = [match] + [
                            t for t in tracks if t.id != match.id
                        ]
                        return await self._play_track(
                            state,
                            match,
                            append_to_queue=True,
                            strict_label=(strict_artist, strict_track),
                        )
                    # INVALID: the candidate is not a real artist.
                    # Fall through to the non-strict path below; the
                    # full query is allowed to be treated as a song
                    # title here.
                    strict_artist = None
                    strict_track = None

                if request_kind is MusicRequestKind.ARTIST_PLAY:
                    excluded_ids = set(excluded_track_ids or ())
                    if exclude_current and state.queue_index is not None:
                        excluded_ids.add(state.queue[state.queue_index].id)
                    artist_match = next(
                        (
                            track
                            for track in tracks
                            if any(
                                candidate.strip().casefold() == query.strip().casefold()
                                for candidate in track.artists
                            )
                            and track.id not in excluded_ids
                        ),
                        None,
                    )
                    if artist_match is None:
                        if exclude_current:
                            return PlayResult(
                                reply=f"没有找到{query}的其他可播放歌曲。",
                                playback=self.snapshot(state),
                            )
                        return PlayResult(
                            reply=f"没有找到{query}的可播放歌曲。",
                            playback=self.snapshot(state),
                        )
                    state.search_results = tracks
                    logger.info("direct play selected request_kind=artist_play")
                    return await self._play_track(state, artist_match, append_to_queue=True)

                # For a title request, only an exact normalized title can
                # authorise playback. A model-selected title must not fall
                # through to an artist match or an upstream raw result.
                full_name_match = next(
                    (
                        t for t in tracks
                        if self._clean_track_name(t.name).lower()
                        == self._clean_track_name(query).lower()
                    ),
                    None,
                )
                if full_name_match is not None:
                    state.search_results = tracks
                    logger.info("direct play selected exact_title match")
                    return await self._play_track(state, full_name_match, append_to_queue=True)
                if request_kind is MusicRequestKind.TITLE_PLAY:
                    state.search_results = tracks
                    return PlayResult(
                        reply=f"没有找到可播放的《{query}》。",
                        playback=self.snapshot(state),
                    )

                # 2f) Non-strict path (no strict candidate). Never turn an
                # arbitrary raw upstream result into a user-authorised action.
                # Prefer an exact title, then an exact artist for
                # "播放周杰伦" style artist playback. ``state.search_results``
                # is cached so "播放第二首" still works after an explicit
                # search.
                state.search_results = tracks
                wanted_artist = query.strip().casefold()
                artist_match = next(
                    (
                        track
                        for track in tracks
                        if any(
                            artist.strip().casefold() == wanted_artist
                            for artist in track.artists
                        )
                    ),
                    None,
                )
                if artist_match is not None:
                    logger.info("direct play selected exact_artist match")
                    return await self._play_track(state, artist_match, append_to_queue=True)
                return PlayResult(
                    reply=f"没有找到可播放的《{query}》。",
                    playback=self.snapshot(state),
                )

            # 3) no query, no index: resume paused or replay current queue item
            if state.status == STATUS_PAUSED and state.queue and state.queue_index is not None:
                try:
                    await self._player.resume()
                    state.status = STATUS_PLAYING
                except PlayerError as exc:
                    return PlayResult(reply=str(exc), playback=self.snapshot(state))
                return PlayResult(
                    reply=f"已继续播放：{self._track_label(state.queue[state.queue_index])}",
                    playback=self.snapshot(state),
                )

            if state.queue and state.queue_index is not None:
                return await self._play_track(
                    state, state.queue[state.queue_index], append_to_queue=False
                )

            return PlayResult(
                reply="请先告诉我你想听什么，比如「搜索周杰伦」或「播放晴天」。",
                playback=self.snapshot(state),
            )

    async def play_track(self, session_id: str, track: TrackDTO) -> PlayResult:
        """Play a previously selected track (used by confirmation flows)."""
        state, lock = await self._state_for(session_id)
        async with lock:
            state.search_results = [track]
            return await self._play_track(state, track, append_to_queue=True)

    async def pause_for_voice_reply(self, session_id: str) -> bool:
        """Temporarily pause a just-started track while voice TTS speaks.

        This is an internal audio-coordination primitive, not a user music
        command: it deliberately returns no spoken reply and records no
        history. ``True`` means this call owns a temporary pause and must be
        paired with :meth:`resume_after_voice_reply`.
        """
        state, lock = await self._state_for(session_id)
        async with lock:
            await self._refresh_runtime_status(state)
            if state.status != STATUS_PLAYING or state.queue_index is None:
                return False
            track = state.queue[state.queue_index]
            try:
                await self._player.pause()
            except PlayerError as exc:
                logger.debug("could not pause music for voice reply: %s", exc)
                return False
            state.status = STATUS_PAUSED
            self._voice_reply_pause_track_id = track.id
            return True

    async def resume_after_voice_reply(self, session_id: str) -> bool:
        """Resume only the track temporarily paused by voice TTS.

        A different current track, an idle player, or a missing marker means
        another action superseded the voice turn, so this method safely does
        nothing rather than unexpectedly restarting music.
        """
        state, lock = await self._state_for(session_id)
        async with lock:
            paused_track_id = self._voice_reply_pause_track_id
            self._voice_reply_pause_track_id = None
            if paused_track_id is None or state.queue_index is None:
                return False
            current = state.queue[state.queue_index]
            if current.id != paused_track_id or state.status != STATUS_PAUSED:
                return False
            try:
                await self._player.resume()
            except PlayerError as exc:
                logger.debug("could not resume music after voice reply: %s", exc)
                return False
            state.status = STATUS_PLAYING
            return True

    async def pause(self, session_id: str) -> PlayResult:
        state, lock = await self._state_for(session_id)
        async with lock:
            await self._refresh_runtime_status(state)
            if state.status != STATUS_PLAYING or state.queue_index is None:
                return PlayResult(
                    reply="当前没有正在播放的歌曲。",
                    playback=self.snapshot(state),
                )
            try:
                await self._player.pause()
            except PlayerError as exc:
                return PlayResult(reply=str(exc), playback=self.snapshot(state))
            state.status = STATUS_PAUSED
            track = state.queue[state.queue_index]
            return PlayResult(
                reply=f"已暂停：{self._track_label(track)}",
                playback=self.snapshot(state),
            )

    async def resume(self, session_id: str) -> PlayResult:
        state, lock = await self._state_for(session_id)
        async with lock:
            await self._refresh_runtime_status(state)
            if state.status == STATUS_PAUSED:
                try:
                    await self._player.resume()
                except PlayerError as exc:
                    return PlayResult(reply=str(exc), playback=self.snapshot(state))
                state.status = STATUS_PLAYING
                track = state.queue[state.queue_index] if state.queue_index is not None else None
                return PlayResult(
                    reply=f"已继续播放：{self._track_label(track)}" if track else "已继续播放。",
                    playback=self.snapshot(state),
                )
            # IDLE (track finished naturally) or no queue: do NOT auto-restart
            # playback. Phase 1 explicitly does not implement auto-next.
            return PlayResult(
                reply="当前没有可继续的歌曲。",
                playback=self.snapshot(state),
            )

    async def next(self, session_id: str) -> PlayResult:
        state, lock = await self._state_for(session_id)
        async with lock:
            if not state.queue or state.queue_index is None:
                return PlayResult(
                    reply="当前没有播放队列。",
                    playback=self.snapshot(state),
                )
            if state.queue_index >= len(state.queue) - 1:
                return PlayResult(
                    reply="已经是最后一首了。",
                    playback=self.snapshot(state),
                )
            state.queue_index += 1
            return await self._play_track(
                state, state.queue[state.queue_index], append_to_queue=False
            )

    async def previous(self, session_id: str) -> PlayResult:
        state, lock = await self._state_for(session_id)
        async with lock:
            if not state.queue or state.queue_index is None:
                return PlayResult(
                    reply="当前没有播放队列。",
                    playback=self.snapshot(state),
                )
            if state.queue_index <= 0:
                return PlayResult(
                    reply="已经是第一首了。",
                    playback=self.snapshot(state),
                )
            state.queue_index -= 1
            return await self._play_track(
                state, state.queue[state.queue_index], append_to_queue=False
            )

    async def set_volume(self, session_id: str, volume: int) -> PlayResult:
        volume = max(0, min(100, int(volume)))
        state, lock = await self._state_for(session_id)
        async with lock:
            try:
                await self._player.set_volume(volume)
            except PlayerError as exc:
                return PlayResult(reply=str(exc), playback=self.snapshot(state))
            state.volume = volume
            return PlayResult(
                reply=f"音量已设置为 {volume}。",
                playback=self.snapshot(state),
            )

    async def now_playing(self, session_id: str) -> PlayResult:
        state, lock = await self._state_for(session_id)
        async with lock:
            await self._refresh_runtime_status(state)
            # Only IDLE means "nothing to report". When the track is paused
            # we still want to tell the user which song it is, and queue
            # / queue_index are not touched.
            if state.status == STATUS_IDLE:
                return PlayResult(
                    reply="当前没有正在播放的歌曲。",
                    playback=self.snapshot(state),
                )
            if state.queue_index is None or not state.queue:
                return PlayResult(
                    reply="当前没有正在播放的歌曲。",
                    playback=self.snapshot(state),
                )
            track = state.queue[state.queue_index]
            return PlayResult(
                reply=f"正在播放：{self._track_label(track)}（{self._status_label(state.status)}）",
                playback=self.snapshot(state),
            )

    async def show_queue(self, session_id: str) -> PlayResult:
        state, lock = await self._state_for(session_id)
        async with lock:
            await self._refresh_runtime_status(state)
            if not state.queue:
                return PlayResult(
                    reply="当前播放队列为空。",
                    playback=self.snapshot(state),
                )
            lines: list[str] = []
            for i, track in enumerate(state.queue):
                marker = "▶" if i == state.queue_index else " "
                lines.append(f"{marker} {i + 1}. {self._track_label(track)}")
            return PlayResult(
                reply="当前播放队列：\n" + "\n".join(lines),
                playback=self.snapshot(state),
            )

    async def snapshot_dto(self, session_id: str) -> PlaybackStateDTO:
        state, lock = await self._state_for(session_id)
        async with lock:
            await self._refresh_runtime_status(state)
            return self.snapshot(state)

    # ----------------------------------------------------------------- helpers

    def snapshot(self, state: SessionMusicState) -> PlaybackStateDTO:
        current = None
        if state.queue_index is not None and 0 <= state.queue_index < len(state.queue):
            current = state.queue[state.queue_index]
        return PlaybackStateDTO(
            status=state.status,
            current_track=current,
            queue=list(state.queue),
            queue_index=state.queue_index,
            volume=state.volume,
        )

    async def _play_track(
        self,
        state: SessionMusicState,
        track: TrackDTO,
        *,
        append_to_queue: bool,
        strict_label: tuple[str, str] | None = None,
    ) -> PlayResult:
        url = track.playable_url
        if not url:
            try:
                url = await self._provider.get_playable_url(track.id)
            except Exception as exc:  # noqa: BLE001
                logger.warning("provider.get_playable_url failed: %s", exc)
                return PlayResult(
                    reply="音乐服务暂时不可用，请稍后再试。",
                    playback=self.snapshot(state),
                )
            if url:
                track = track.model_copy(update={"playable_url": url})
        if not url:
            # No playable URL — the strict label tells the user which
            # artist/title they were trying to play, so they get a
            # precise "found but unplayable" message instead of a
            # generic refusal.
            if strict_label is not None:
                artist, track_name = strict_label
                reply = (
                    f"找到了{artist}演唱的《{track_name}》，"
                    "但该歌曲当前不可播放。"
                )
            else:
                reply = f"「{track.name}」当前不可播放。"
            return PlayResult(reply=reply, playback=self.snapshot(state))

        try:
            player_started = time.perf_counter()
            await self._player.play(url, state.volume)
            logger.info(
                "MPV play request completed: elapsed=%.3fs",
                time.perf_counter() - player_started,
            )
        except PlayerError as exc:
            return PlayResult(reply=str(exc), playback=self.snapshot(state))
        except Exception as exc:  # noqa: BLE001
            logger.warning("player.play raised: %s", exc)
            return PlayResult(
                reply="本地播放器启动失败，请确认已安装 mpv。",
                playback=self.snapshot(state),
            )
        if append_to_queue:
            # The active queue is a global playback timeline, not a search
            # result list. A newly requested track after going backwards
            # starts a new branch and discards future entries. This happens
            # only after the player accepted the track.
            if state.queue_index is not None:
                state.queue = state.queue[: state.queue_index + 1]
            else:
                state.queue = []
            state.queue.append(track)
            state.queue_index = len(state.queue) - 1
        elif state.queue_index is None or not state.queue:
            state.queue = [track]
            state.queue_index = 0
        elif state.queue_index >= len(state.queue):
            state.queue_index = len(state.queue) - 1
        state.status = STATUS_PLAYING
        return PlayResult(
            reply=f"正在播放：{self._track_label(track)}",
            playback=self.snapshot(state),
            played_track=track,
        )

    @staticmethod
    def _match_in_results(state: SessionMusicState, query: str) -> TrackDTO | None:
        q = query.strip().lower()
        if not q:
            return None
        for track in state.search_results:
            if q == track.name.lower() or q in track.name.lower():
                return track
            for artist in track.artists:
                if q in artist.lower():
                    return track
        return None

    # ----- Phase 2 batch 3: strict artist + track matching -----------

    @staticmethod
    def _clean_track_name(name: str) -> str:
        """Strip surrounding whitespace and a trailing CJK / ASCII
        full-stop for comparison.
        """
        return name.strip().rstrip("。.")

    @classmethod
    def _matches_strict(
        cls,
        track: TrackDTO,
        artist: str,
        track_name: str,
    ) -> bool:
        """A track is a *strict* match only if the song title equals the
        requested one (modulo trivial punctuation / case) AND one of
        its ``artists`` equals the requested artist.

        Substring matches are rejected: ``"周杰伦翻唱"`` does not
        match artist ``"周杰伦"``, and ``"原唱: 周杰伦"`` does not
        match the artist either. Only the structured ``artists`` field
        counts.
        """
        if cls._clean_track_name(track.name).lower() != cls._clean_track_name(
            track_name
        ).lower():
            return False
        wanted_artist = artist.strip().lower()
        if not wanted_artist:
            return False
        for candidate in track.artists:
            if candidate.strip().lower() == wanted_artist:
                return True
        return False

    @classmethod
    def _find_strict_match(
        cls,
        tracks: list[TrackDTO],
        artist: str,
        track_name: str,
    ) -> TrackDTO | None:
        for track in tracks:
            if cls._matches_strict(track, artist, track_name):
                return track
        return None

    @classmethod
    def _strict_in_results(
        cls,
        state: SessionMusicState,
        artist: str,
        track_name: str,
    ) -> TrackDTO | None:
        return cls._find_strict_match(state.search_results, artist, track_name)

    @classmethod
    def _full_query_in_results(
        cls, state: SessionMusicState, query: str
    ) -> bool:
        """Does the cached ``state.search_results`` already contain a
        track whose name matches the *full* query?
        """
        if not state.search_results:
            return False
        wanted = cls._clean_track_name(query).lower()
        if not wanted:
            return False
        return any(
            cls._clean_track_name(t.name).lower() == wanted
            for t in state.search_results
        )

    @classmethod
    def _artist_in_tracks(
        cls, tracks: list[TrackDTO], artist: str
    ) -> bool:
        """True iff any track in ``tracks`` has ``artist`` in its
        ``artists`` field (exact match, case-folded).
        """
        wanted = artist.strip().casefold()
        if not wanted:
            return False
        for track in tracks:
            for candidate in track.artists:
                if candidate.strip().casefold() == wanted:
                    return True
        return False

    async def _validate_artist_in_catalogue(
        self, artist: str
    ) -> _ArtistValidation:
        """Issue a single ``provider.search(artist, ...)`` round-trip
        and check whether at least one returned track lists ``artist``
        in its ``artists`` field.

        Returns a three-valued result so the caller can distinguish
        *the provider is fine but the artist is not real* from
        *the provider itself is unreachable*. The latter must NOT
        fall back to a non-strict first-hit play — that would
        silently surface a cover whenever the music service has a
        transient hiccup.
        """
        try:
            results = await self._provider.search(artist, limit=10)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "provider.search for artist verification failed: %s", exc
            )
            return _ArtistValidation.UNAVAILABLE
        if not results:
            return _ArtistValidation.INVALID
        if self._artist_in_tracks(results, artist):
            return _ArtistValidation.VALID
        return _ArtistValidation.INVALID

    @staticmethod
    def _strict_miss_reply(
        artist: str, track_name: str, playback
    ) -> PlayResult:
        """User-visible reply for a strict-mode miss. We never play
        anything in this branch; ``playback`` is the *current* snapshot
        so a still-paused track stays paused and a clean session
        stays idle.
        """
        return PlayResult(
            reply=(
                f"没有找到{artist}演唱的《{track_name}》，"
                "可能是音乐源暂未收录或受版权限制。"
            ),
            playback=playback,
        )

    @staticmethod
    def _unavailable_strict_reply(
        artist: str, track_name: str, playback
    ) -> PlayResult:
        """The upstream catalogue could not be reached while we were
        trying to verify the candidate artist. The user-visible reply
        is *not* a strict-miss refusal (we never said the song does
        not exist — we said we could not confirm) and we must NOT
        fall back to a first-hit play: that would surface a different
        singer's cover whenever the music service is transiently
        unavailable.
        """
        return PlayResult(
            reply="音乐服务暂时不可用，无法确认指定歌手版本，请稍后再试。",
            playback=playback,
        )

    @staticmethod
    def _track_label(track: TrackDTO | None) -> str:
        if track is None:
            return ""
        artists = ", ".join(track.artists) if track.artists else "未知歌手"
        return f"{track.name} - {artists}"

    @staticmethod
    def _status_label(status: str) -> str:
        return {
            STATUS_PLAYING: "播放中",
            STATUS_PAUSED: "已暂停",
            STATUS_IDLE: "空闲",
        }.get(status, status)
