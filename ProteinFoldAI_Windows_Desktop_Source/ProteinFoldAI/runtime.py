"""Small subprocess helper shared by source and frozen desktop builds."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FROZEN = bool(getattr(sys, "frozen", False))


def python_script_command(script: str | Path, *args: str) -> list[str]:
    script_path = Path(script).resolve()
    if FROZEN:
        return [sys.executable, "--worker", str(script_path), *map(str, args)]
    return [sys.executable, str(script_path), *map(str, args)]


def run_script(script: str | Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    command = python_script_command(script, *args)
    env = os.environ.copy()
    previous = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + previous if previous else "")
    print("\n>>>", " ".join(command), flush=True)
    return subprocess.run(command, cwd=ROOT, env=env, check=check)
