"""Run non-destructive geometry refinement and independent-test comparison."""
from pathlib import Path
from runtime import run_script

ROOT = Path(__file__).resolve().parent


def run(script, *args):
    run_script(ROOT / script, *args)


def main():
    print("===== ProteinFoldAI 최종 품질 검사 =====", flush=True)
    predictions = ROOT / "predictions"
    if not list(predictions.glob("*_msa_coordinates.npy")):
        raise SystemExit("Test 예측 좌표가 없습니다. 먼저 run_final_pipeline.py를 실행하세요.")

    # 1) 원본 구조 기하학 기준선 기록
    run("evaluation/geometry_report.py")

    # 2) 원본 좌표를 덮어쓰지 않고 별도 refined 폴더에 보정 결과 생성
    run("reconstruction/refine_predictions.py")

    refined_dir = predictions / "refined"
    refined_files = list(refined_dir.glob("*_refined.npy"))
    if not refined_files:
        raise SystemExit("보정 좌표가 생성되지 않았습니다. MSA 파일과 예측 결과를 확인하세요.")

    # 3) 원본과 보정 좌표의 기하학을 함께 보고
    run("evaluation/geometry_report.py")

    # 4) 기존 독립 Test 목록으로 보정 좌표를 별도 평가
    run("evaluation/evaluate_msa.py", "--refined")

    print("\n===== 최종 품질 검사 완료 =====")
    print("원본 예측: predictions/")
    print("보정 예측: predictions/refined/")
    print("기하학 보고서: evaluation/results/geometry_validation.csv")
    print("보정 Test 평가: evaluation/results/independent_test_results_refined.csv")
    print("원본 모델/예측 파일은 수정하지 않았습니다.")


if __name__ == "__main__":
    main()
