"""Launch PyMOL and load a PDB file with a useful default representation.

The helper supports PATH discovery, common Windows Schrodinger/PyMOL install
locations, Windows App Paths registry entries, and an explicitly selected exe.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]


def _valid_executable(value: str | os.PathLike | None) -> Optional[str]:
    if not value:
        return None
    candidate = Path(value).expanduser()
    if candidate.is_file():
        return str(candidate.resolve())
    # Permit executable names such as "pymol" as well as full paths.
    return shutil.which(str(value))


def _windows_registry_candidates():
    if sys.platform != "win32":
        return
    try:
        import winreg
    except ImportError:
        return

    names = ("PyMOLWin.exe", "PyMOL.exe", "pymol.exe")
    roots = (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE)
    views = (0, getattr(winreg, "KEY_WOW64_64KEY", 0), getattr(winreg, "KEY_WOW64_32KEY", 0))
    for root in roots:
        for name in names:
            key_path = rf"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\{name}"
            for view in views:
                try:
                    with winreg.OpenKey(root, key_path, 0, winreg.KEY_READ | view) as key:
                        value, _ = winreg.QueryValueEx(key, None)
                    if value:
                        yield value
                except OSError:
                    continue


def _common_windows_candidates():
    if sys.platform != "win32":
        return

    roots = []
    for variable in ("ProgramW6432", "PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA"):
        value = os.environ.get(variable)
        if value:
            roots.append(Path(value))

    # Typical Schrodinger and standalone Windows install layouts.
    for base in roots:
        patterns = (
            "Schrodinger/PyMOL*/PyMOLWin.exe",
            "Schrodinger/PyMOL*/PyMOL.exe",
            "Schrodinger/PyMOL*/pymol.exe",
            "PyMOL/PyMOL.exe",
            "PyMOL/pymol.exe",
            "PyMOL*/PyMOL.exe",
            "PyMOL*/pymol.exe",
            # User-level Python/launcher installs place pymol.exe under Scripts.
            "Programs/Python/Python*/Scripts/pymol.exe",
            "Programs/Python/Python*/Scripts/PyMOL.exe",
        )
        for pattern in patterns:
            try:
                for item in base.glob(pattern):
                    yield str(item)
            except OSError:
                continue

    # Conda/venv installations sometimes expose the executable in Scripts.
    prefixes = [Path(sys.prefix)]
    if os.environ.get("CONDA_PREFIX"):
        prefixes.append(Path(os.environ["CONDA_PREFIX"]))
    prefixes.append(ROOT / ".venv")
    for prefix in prefixes:
        for name in ("pymol.exe", "PyMOL.exe", "PyMOLWin.exe"):
            yield str(prefix / "Scripts" / name)


def find_pymol_executable(explicit: str | os.PathLike | None = None) -> Optional[str]:
    """Return a usable PyMOL executable path, or None when it is not found."""
    selected = _valid_executable(explicit)
    if selected:
        return selected

    command_names = ("pymol", "pymol.exe", "PyMOL.exe", "PyMOLWin.exe")
    for name in command_names:
        found = shutil.which(name)
        if found and Path(found).is_file():
            return str(Path(found).resolve())

    candidates = list(_windows_registry_candidates() or ())
    candidates.extend(_common_windows_candidates() or ())
    for candidate in candidates:
        selected = _valid_executable(candidate)
        if selected:
            return selected
    return None


def open_pdb_in_pymol(pdb_path: str | os.PathLike, executable: str | os.PathLike | None = None):
    """Start PyMOL and load ``pdb_path``; return the Popen process."""
    path = Path(pdb_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"PDB 파일이 없습니다: {path}")
    if path.suffix.lower() != ".pdb":
        raise ValueError("PyMOL로 열 파일은 .pdb 형식이어야 합니다.")

    exe = find_pymol_executable(executable)
    if not exe:
        raise FileNotFoundError(
            "PyMOL 실행 파일을 찾지 못했습니다. PyMOL.exe 또는 PyMOLWin.exe를 "
            "한 번 지정하면 다음 실행부터 자동으로 사용하도록 저장할 수 있습니다."
        )

    # PyMOL's -d option executes commands in the GUI session at startup.
    pymol_path = path.as_posix().replace('"', '\\"')
    command_text = (
        f'load "{pymol_path}"; '
        "hide everything; show cartoon; spectrum count, rainbow; orient"
    )
    command = [exe, "-d", command_text]

    kwargs = {
        "cwd": str(path.parent),
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
    }
    if sys.platform == "win32":
        kwargs["creationflags"] = (
            getattr(subprocess, "DETACHED_PROCESS", 0)
            | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        )
    return subprocess.Popen(command, **kwargs)


def main():
    parser = argparse.ArgumentParser(description="PyMOL에서 PDB 구조 열기")
    parser.add_argument("pdb", help="열 PDB 파일")
    parser.add_argument("--pymol-exe", help="PyMOL 실행 파일 경로(선택)")
    args = parser.parse_args()

    process = open_pdb_in_pymol(args.pdb, args.pymol_exe)
    print(f"PyMOL 실행 요청 완료 (PID: {process.pid})")


if __name__ == "__main__":
    main()
