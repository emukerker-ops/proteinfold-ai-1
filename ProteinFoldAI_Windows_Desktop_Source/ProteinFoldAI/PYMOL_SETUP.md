# PyMOL setup note

PyMOL is a separate desktop application; it is not a Python dependency of ProteinFoldAI.

1. Install a Windows build of PyMOL.
2. Start ProteinFoldAI and use **PDB 파일을 PyMOL로 열기**.
3. If automatic detection fails, select `PyMOL.exe` or `PyMOLWin.exe` when prompted.
4. The selected path is stored in `%APPDATA%\ProteinFoldAI\settings.json`.

If the GUI action still fails, open PyMOL manually and use `load "C:/full/path/to/file.pdb"`.
