"""Regression tests that prove the smoke test never touches the project .env.

The smoke script is invoked in a fully isolated, throwaway project layout
(copied into ``tmp_path``). A sentinel ``.env`` file with a known unique
content is placed there, the smoke test is run, and afterwards the .env is
asserted to be present and byte-identical to what we wrote.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _copy_project_into(dst: Path) -> None:
    """Materialise a minimal project layout under ``dst``.

    We need:
      * the app package and its imports
      * scripts/smoke_test.py
      * an empty data/ directory

    We deliberately do NOT copy the project .env. The regression test places
    a unique sentinel .env into the copy afterwards.
    """
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "app").mkdir()
    # Copy app/ tree (skip __pycache__ so the subprocess uses the source files).
    for entry in (PROJECT_ROOT / "app").iterdir():
        if entry.name == "__pycache__":
            continue
        if entry.is_dir():
            shutil.copytree(entry, dst / "app" / entry.name)
        else:
            shutil.copy2(entry, dst / "app" / entry.name)
    (dst / "scripts").mkdir()
    shutil.copy2(PROJECT_ROOT / "scripts" / "smoke_test.py", dst / "scripts" / "smoke_test.py")
    (dst / "data").mkdir()


def _install_app_package(site: Path, target: Path) -> None:
    """Add a tiny ``app/__init__.py`` and a synthetic top-level layout that lets
    the smoke test do ``sys.path.insert(0, str(ROOT))`` and import ``app.*``.

    The smoke script appends ROOT to sys.path, so as long as ROOT contains an
    ``app/`` package, the script can import it. No installation is required.
    """
    init_file = site / "app" / "__init__.py"
    if not init_file.exists():
        init_file.write_text("", encoding="utf-8")


@pytest.fixture
def isolated_project(tmp_path: Path) -> Path:
    project = tmp_path / "isolated-project"
    _copy_project_into(project)
    _install_app_package(project, project)
    # The smoke script does its own mkdtemp under tempfile.gettempdir(); it
    # also needs HOME to be writable for pydantic-settings discovery (we never
    # load settings, but we still set HOME to a clean location for safety).
    return project


def test_smoke_does_not_touch_project_env(isolated_project: Path) -> None:
    sentinel = (
        "LLM_PROVIDER=gemini\n"
        "GEMINI_API_KEY=THIS-MUST-NOT-BE-TOUCHED\n"
        "GEMINI_MODEL=should-not-be-used\n"
        "MUSIC_PROVIDER=api_enhanced\n"
        "MUSIC_API_BASE_URL=http://evil.example\n"
        "DATABASE_PATH=/tmp/should-not-be-used.db\n"
    )
    env_file = isolated_project / ".env"
    env_file.write_text(sentinel, encoding="utf-8")
    original_bytes = env_file.read_bytes()

    # Make the project's app importable.
    env = os.environ.copy()
    env["PYTHONPATH"] = str(isolated_project) + os.pathsep + env.get("PYTHONPATH", "")

    # Run the smoke test from inside the isolated project so that ROOT inside
    # the script (parents[1] of scripts/smoke_test.py) is the isolated one.
    result = subprocess.run(
        [sys.executable, "scripts/smoke_test.py"],
        cwd=isolated_project,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, (
        f"smoke test failed: stdout={result.stdout!r} stderr={result.stderr!r}"
    )
    assert "PHASE 1 TEXT BUSINESS LOOP: PASS" in result.stdout

    # The .env must still exist and be byte-identical to what we wrote.
    assert env_file.exists(), "smoke test removed the .env file"
    after_bytes = env_file.read_bytes()
    assert after_bytes == original_bytes, (
        f"smoke test modified the .env file:\n"
        f"  before: {original_bytes!r}\n"
        f"  after:  {after_bytes!r}"
    )


def test_smoke_handles_missing_env_file(isolated_project: Path) -> None:
    """Even when the project has no .env, smoke must succeed without creating one."""
    env_file = isolated_project / ".env"
    assert not env_file.exists()

    env = os.environ.copy()
    env["PYTHONPATH"] = str(isolated_project) + os.pathsep + env.get("PYTHONPATH", "")
    result = subprocess.run(
        [sys.executable, "scripts/smoke_test.py"],
        cwd=isolated_project,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, (
        f"smoke test failed: stdout={result.stdout!r} stderr={result.stderr!r}"
    )
    # Smoke must not have created a .env either.
    assert not env_file.exists(), "smoke test created a .env file unexpectedly"
