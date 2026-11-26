from pathlib import Path
import argparse
from runtime import run_script

ROOT = Path(__file__).resolve().parent

def run(*args):
    script, *script_args = args
    run_script(script, *script_args)

def main():
    parser = argparse.ArgumentParser(description="ProteinFoldAI 학습-예측-평가 통합 실행")
    parser.add_argument("--skip-training", action="store_true", help="이미 존재하는 최종 체크포인트로 학습을 건너뜀")
    args = parser.parse_args()
    run(ROOT / "preflight.py")
    final_ckpt = ROOT / "checkpoints/best_msa_model_final.pt"
    old_ckpt = ROOT / "checkpoints/best_msa_model.pt"
    if not args.skip_training:
        run(ROOT / "training/train_msa.py")
    elif not (final_ckpt.exists() or old_ckpt.exists()):
        raise SystemExit("--skip-training을 사용할 수 없습니다: 체크포인트가 없습니다.")
    run(ROOT / "predict_msa.py", "--split", "test")
    run(ROOT / "evaluation/evaluate_msa.py")
    print("\n===== ProteinFoldAI 통합 파이프라인 완료 =====")
    print("PDB 및 좌표:", ROOT / "predictions")
    print("독립 Test 평가:", ROOT / "evaluation/results/independent_test_results_final.csv")

if __name__ == "__main__":
    main()
