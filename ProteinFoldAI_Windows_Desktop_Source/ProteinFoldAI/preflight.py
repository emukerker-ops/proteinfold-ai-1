from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent

def main():
    print("===== ProteinFoldAI 사전 점검 =====")
    required = [
        "training/train_msa.py",
        "training/msa_dataset.py",
        "models/protein_folding_msa.py",
        "predict_msa.py",
        "predict_custom_msa.py",
        "run_final_checks.py",
        "evaluation/evaluate_msa.py",
        "evaluation/geometry_report.py",
        "app.py",
    ]
    missing = [x for x in required if not (ROOT / x).is_file()]
    for x in required:
        print(("OK  " if (ROOT / x).is_file() else "MISS") + x)
    if missing:
        raise SystemExit("필수 코드 파일이 없습니다: " + ", ".join(missing))

    structure_dir = ROOT / "data/processed"
    msa_dir = structure_dir / "msa"
    structures = {p.stem.upper() for p in structure_dir.glob("*.npz")}
    msas = {p.stem.upper() for p in msa_dir.glob("*.npz")}
    paired = structures & msas
    print(f"구조 NPZ: {len(structures)}")
    print(f"MSA NPZ: {len(msas)}")
    print(f"짝이 맞는 데이터: {len(paired)}")
    if not paired:
        raise SystemExit("MSA-구조 데이터 쌍이 없습니다.")

    split_dir = ROOT / "data/splits"
    split_sets = {}
    for name in ("train", "val", "test"):
        path = split_dir / f"{name}.txt"
        if not path.is_file():
            raise SystemExit(f"분할 파일이 없습니다: {path}")
        split_sets[name] = {x.strip().upper() for x in path.read_text(encoding="utf-8").splitlines() if x.strip()}
        print(f"{name}: {len(split_sets[name])}")

    if split_sets["train"] & split_sets["val"] or split_sets["train"] & split_sets["test"] or split_sets["val"] & split_sets["test"]:
        raise SystemExit("Train/Val/Test 사이에 ID 중복이 있습니다.")
    combined = set.union(*split_sets.values())
    if combined != paired:
        print("주의: 분할 ID와 현재 데이터 쌍이 완전히 일치하지 않습니다.")
        print("분할에 없는 데이터:", sorted(paired - combined)[:10])
        print("데이터에 없는 분할 ID:", sorted(combined - paired)[:10])
        raise SystemExit("분할 파일과 데이터셋을 먼저 확인해야 합니다.")

    for name in ("best_msa_model_final.pt", "best_msa_model.pt"):
        print(("발견: " if (ROOT / "checkpoints" / name).exists() else "없음: ") + f"checkpoints/{name}")
    print("\n사전 점검 통과. 기존 데이터와 체크포인트는 변경하지 않았습니다.")

if __name__ == "__main__":
    main()
