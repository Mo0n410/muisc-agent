"""Launch the native macOS window for the continuous voice assistant."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import uuid
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
WINDOW_SOURCE = Path(__file__).with_name("voice_window.m")
WINDOW_BINARY = Path("/tmp/music-agent-voice-window")
DEVICES_FILE = Path("/tmp/music-agent-voice-devices.json")


def _voice_python() -> str:
    configured = os.environ.get("MUSIC_AGENT_VOICE_PYTHON", "").strip()
    candidates = [
        Path(configured) if configured else None,
        PROJECT_ROOT / ".venv" / "bin" / "python",
        Path.home() / "venvs" / "music-agent-phase2" / "bin" / "python",
    ]
    for candidate in candidates:
        if candidate is not None and candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return sys.executable


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Native window for the continuous music voice assistant")
    parser.add_argument("--user-id", default="default-user")
    parser.add_argument("--session-id", default=None)
    return parser


def _write_devices(voice_python: str) -> None:
    probe = (
        "import json, sounddevice as sd; devices=sd.query_devices(); "
        "print(json.dumps({'input':[{'id':i,'name':d['name']} for i,d in enumerate(devices) if d['max_input_channels']>0],"
        "'output':[{'id':i,'name':d['name']} for i,d in enumerate(devices) if d['max_output_channels']>0]}))"
    )
    try:
        result = subprocess.run([voice_python, "-c", probe], capture_output=True, text=True, timeout=5)
        payload = json.loads(result.stdout) if result.returncode == 0 else {"input": [], "output": []}
    except (OSError, subprocess.TimeoutExpired, json.JSONDecodeError):
        payload = {"input": [], "output": []}
    DEVICES_FILE.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    clang = shutil.which("clang")
    if clang is None:
        print("无法启动原生窗口：未找到 macOS C 编译器。")
        return 1
    if not WINDOW_SOURCE.is_file():
        print(f"无法启动原生窗口：缺少 {WINDOW_SOURCE}")
        return 1
    if not WINDOW_BINARY.is_file() or WINDOW_BINARY.stat().st_mtime < WINDOW_SOURCE.stat().st_mtime:
        compilation = subprocess.run(
            [clang, "-fobjc-arc", "-framework", "Cocoa", str(WINDOW_SOURCE), "-o", str(WINDOW_BINARY)],
            capture_output=True,
            text=True,
        )
        if compilation.returncode:
            print("无法编译原生窗口：")
            print(compilation.stderr.strip() or compilation.stdout.strip())
            return compilation.returncode
    voice_python = _voice_python()
    _write_devices(voice_python)
    command = [
        str(WINDOW_BINARY),
        "--project-root",
        str(PROJECT_ROOT),
        "--voice-python",
        voice_python,
        "--user-id",
        args.user_id,
        "--session-id",
        args.session_id or f"gui-{uuid.uuid4().hex[:8]}",
        "--devices-file",
        str(DEVICES_FILE),
    ]
    os.execv(str(WINDOW_BINARY), command)
    return 1  # pragma: no cover


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
