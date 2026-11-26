from pathlib import Path
import importlib

ROOT = Path(__file__).resolve().parent

FILES = [
    "models/sequence_encoder.py",
    "models/pair_encoder.py",
    "models/protein_folding.py",
    "training/dataset.py",
    "training/losses.py",
    "training/train.py",
    "reconstruction/geometry.py",
    "reconstruction/distance_to_3d.py",
    "visualization/export_pdb.py",
    "predict.py",
]

MODULES = [
    "torch",
    "numpy",
    "Bio",
    "scipy",
]

print("===== ProteinFoldAI 시스템 검사 =====")

for file in FILES:
    path = ROOT / file

    if path.exists():
        print("[OK]", file)
    else:
        print("[MISSING]", file)

print("\n===== 라이브러리 검사 =====")

for module in MODULES:
    try:
        importlib.import_module(module)
        print("[OK]", module)
    except ImportError:
        print("[ERROR]", module)

checkpoint = ROOT / "checkpoints" / "best_model.pt"

print("\n===== 학습 모델 검사 =====")

if checkpoint.exists():
    print("[OK] 학습 모델 발견")
else:
    print("[MISSING] best_model.pt")
    print("먼저 학습을 실행해야 합니다.")