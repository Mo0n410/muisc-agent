"""Low-overhead feedback events for the optional native voice window.

The voice CLI remains usable in a terminal.  When it is launched by
``app.voice_gui``, this module sends compact, line-delimited JSON events on
standard output so the window can render the audio which is already flowing
through the real microphone and speaker paths.
"""

from __future__ import annotations

import json
import os
import sys
import threading

EVENT_PREFIX = "@@music-agent-gui@@ "
EVENTS_ENV = "MUSIC_AGENT_GUI_EVENTS"


class VoiceGuiEventReporter:
    """Coalesce real audio levels outside of real-time audio callbacks."""

    def __init__(self, *, enabled: bool | None = None) -> None:
        self.enabled = (
            os.environ.get(EVENTS_ENV, "").strip() == "1" if enabled is None else bool(enabled)
        )
        self._lock = threading.Lock()
        self._levels = {"microphone": 0.0, "speaker": 0.0}
        self._sources = {"microphone": False, "speaker": False}
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._write_lock = threading.Lock()

    def start(self) -> None:
        if not self.enabled or self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name="voice-gui-events", daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        thread = self._thread
        if thread is not None:
            thread.join(timeout=0.5)
        self._thread = None

    def status(self, value: str, *, message: str = "") -> None:
        self._emit("status", value=value, message=message)

    def transcript(self, text: str) -> None:
        self._emit("transcript", text=text)

    def microphone_level(self, level: float) -> None:
        self._record_level("microphone", level)

    def speaker_level(self, level: float) -> None:
        self._record_level("speaker", level)

    def _record_level(self, source: str, level: float) -> None:
        if not self.enabled:
            return
        bounded = max(0.0, min(1.0, float(level)))
        # The coordinated output callback renders silence continuously. Do
        # not let those zero-value speaker samples overwrite live microphone
        # feedback while the assistant is listening.
        if bounded < 0.0001:
            return
        with self._lock:
            self._levels[source] = max(self._levels[source], bounded)
            self._sources[source] = True

    def _run(self) -> None:
        while not self._stop.wait(0.06):
            with self._lock:
                levels = self._levels.copy()
                sources = self._sources.copy()
                self._levels = {"microphone": 0.0, "speaker": 0.0}
                self._sources = {"microphone": False, "speaker": False}
            for source, present in sources.items():
                if present:
                    self._emit("level", source=source, value=levels[source])

    def _emit(self, event: str, **payload: object) -> None:
        if not self.enabled:
            return
        body = json.dumps({"event": event, **payload}, ensure_ascii=False, separators=(",", ":"))
        with self._write_lock:
            print(f"{EVENT_PREFIX}{body}", file=sys.stdout, flush=True)


def reporter_for_gui() -> VoiceGuiEventReporter:
    """Build and start the optional reporter without changing CLI defaults."""
    reporter = VoiceGuiEventReporter()
    reporter.start()
    return reporter
