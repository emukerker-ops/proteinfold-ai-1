
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent

STRUCTURE_DIR = ROOT / "data" / "processed"
MSA_DIR = STRUCTURE_DIR / "msa"

STEPS = [
    {
        "name": "유사 서열 기반 데이터 분할",
        "command": [
            "-m",
            "preprocessing.split_msa_data"
        ]
    },
    {
        "name": "MSA 모델 학습",
        "command": [
            "-m",
            "training.train_msa"
        ]
    },
    {
        "name": "독립 테스트 평가",
        "command": [
            "-m",
            "evaluation.test_msa_model"
        ]
    },
    {
        "name": "단백질 구조 예측 및 PDB 저장",
        "command": [
            "predict_msa.py"
        ]
    }
]


def check_dataset():
    structures = {
        p.stem.upper()
        for p in STRUCTURE_DIR.glob("*.npz")
    }

    msas = {
        p.stem.upper()
        for p in MSA_DIR.glob("*.npz")
    }

    matched = structures & msas

    print("===== 데이터 준비 상태 =====")
    print("구조 데이터:", len(structures))
    print("MSA 데이터:", len(msas))
    print("연결 가능한 데이터:", len(matched))

    if len(matched) < 3:
        raise RuntimeError(
            "사용 가능한 단백질이 너무 적습니다. "
            "구조 데이터와 MSA 파일을 확인하세요."
        )

    if not (ROOT / "predict_msa.py").exists():
        raise FileNotFoundError(
            "predict_msa.py 파일을 찾을 수 없습니다."
        )

    return len(matched)


def run_step(number, step):
    print("\n" + "=" * 55)
    print(f"[{number}/{len(STEPS)}] {step['name']}")
    print("=" * 55, flush=True)

    command = [
        sys.executable,
        *step["command"]
    ]

    result = subprocess.run(
        command,
        cwd=ROOT,
        check=False
    )

    if result.returncode != 0:
        raise RuntimeError(
            f"{step['name']} 실패. "
            f"종료 코드: {result.returncode}"
        )

    print(f"\n완료: {step['name']}", flush=True)


def main():
    print("=" * 55)
    print("       ProteinFoldAI 통합 실험 프로그램")
    print("=" * 55)

    print("Python:", sys.version.split()[0])
    print("프로젝트:", ROOT)

    check_dataset()

    for number, step in enumerate(STEPS, start=1):
        run_step(number, step)

    print("\n" + "=" * 55)
    print("       전체 실험 과정 완료!")
    print("=" * 55)

    print("최고 모델:")
    print(ROOT / "checkpoints" / "best_msa_model.pt")

    print("\n학습 기록:")
    print(ROOT / "training" / "results" / "training_history.csv")

    print("\n독립 테스트 결과:")
    print(ROOT / "evaluation" / "results" /
          "independent_test_results.csv")

    print("\n예측 결과:")
    print(ROOT / "predictions")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print("\n실험 중단:", error)
        raise SystemExit(1)
