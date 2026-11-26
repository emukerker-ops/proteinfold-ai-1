# PyInstaller one-folder build. Run on Windows with the project's Python 3.11.
from pathlib import Path
from PyInstaller.utils.hooks import collect_all

ROOT = Path(SPECPATH).resolve()

binaries = []
datas = []
hiddenimports = ["tkinter", "tkinter.filedialog", "tkinter.messagebox"]
for package in ("torch", "numpy", "scipy", "Bio"):
    package_datas, package_binaries, package_hidden = collect_all(package)
    datas += package_datas
    binaries += package_binaries
    hiddenimports += package_hidden

# Keep the project layout beside the executable. The app uses these files as
# worker scripts/modules and stores generated PDBs/logs in the same folder.
for folder in ("checkpoints", "models", "training", "reconstruction", "evaluation", "visualization", "preprocessing"):
    source = ROOT / folder
    if source.exists():
        datas.append((str(source), folder))
for filename in (
    "predict_msa.py", "predict_custom_msa.py", "run_final_pipeline.py",
    "run_final_checks.py", "preflight.py", "runtime.py", "requirements.txt",
):
    source = ROOT / filename
    if source.exists():
        datas.append((str(source), "."))

analysis = Analysis(
    [str(ROOT / "app.py")],
    pathex=[str(ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["matplotlib.tests", "numpy.tests", "scipy.tests"],
    noarchive=False,
)
pyz = PYZ(analysis.pure)
exe = EXE(
    pyz,
    analysis.scripts,
    [],
    exclude_binaries=True,
    name="ProteinFoldAI",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
)
coll = COLLECT(
    exe,
    analysis.binaries,
    analysis.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="ProteinFoldAI",
)
