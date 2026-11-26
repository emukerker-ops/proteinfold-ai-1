from __future__ import annotations

import json
import os
import runpy
import subprocess
import sys
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox

# In a PyInstaller one-folder build, keep writable outputs and bundled resources
# beside the executable rather than inside the temporary extraction directory.
FROZEN = bool(getattr(sys, "frozen", False))
ROOT = Path(sys.executable).resolve().parent if FROZEN else Path(__file__).resolve().parent
PYTHON = sys.executable


def run_worker_if_requested() -> bool:
    """Re-enter this executable as a lightweight CLI worker when frozen."""
    if len(sys.argv) >= 3 and sys.argv[1] == "--worker":
        script = Path(sys.argv[2]).resolve()
        if not script.is_file():
            raise FileNotFoundError(f"작업 스크립트가 없습니다: {script}")
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        sys.argv = [str(script), *sys.argv[3:]]
        runpy.run_path(str(script), run_name="__main__")
        return True
    return False
SETTINGS_PATH = Path(os.environ.get("APPDATA", Path.home())) / "ProteinFoldAI" / "settings.json"

try:
    from visualization.open_in_pymol import find_pymol_executable, open_pdb_in_pymol
except ImportError:
    # Keep the GUI usable for non-visualization tasks if this helper is moved.
    find_pymol_executable = None
    open_pdb_in_pymol = None


def load_settings() -> dict:
    try:
        return json.loads(SETTINGS_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def save_pymol_path(path: str) -> None:
    try:
        SETTINGS_PATH.parent.mkdir(parents=True, exist_ok=True)
        settings = load_settings()
        settings["pymol_executable"] = path
        SETTINGS_PATH.write_text(
            json.dumps(settings, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    except OSError as exc:
        raise OSError(f"PyMOL 경로 설정을 저장하지 못했습니다: {exc}") from exc


def launch(script: Path, *args, label: str):
    if not script.is_file():
        raise FileNotFoundError(f"실행 파일이 없습니다: {script}")

    logs = ROOT / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    safe_label = "".join(c if c.isalnum() or c in "-_" else "_" for c in label)
    log_path = logs / f"{safe_label}.log"

    if FROZEN:
        command = [PYTHON, "--worker", str(script), *map(str, args)]
    else:
        command = [PYTHON, str(script), *map(str, args)]

    log_handle = log_path.open("a", encoding="utf-8", errors="replace")
    try:
        process = subprocess.Popen(
            command, cwd=ROOT, stdout=log_handle, stderr=subprocess.STDOUT,
            creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            if sys.platform == "win32" else 0,
        )
    finally:
        log_handle.close()
    return process, log_path


def open_folder(path: Path):
    path.mkdir(parents=True, exist_ok=True)
    if sys.platform == "win32":
        os.startfile(str(path))
    elif sys.platform == "darwin":
        subprocess.Popen(["open", str(path)])
    else:
        subprocess.Popen(["xdg-open", str(path)])


def main():
    root = tk.Tk()
    root.title("ProteinFoldAI")
    root.geometry("570x490")
    root.resizable(False, False)

    tk.Label(root, text="ProteinFoldAI", font=("Arial", 22, "bold")).pack(pady=(18, 4))
    tk.Label(
        root,
        text="MSA 기반 단백질 구조 예측 연구 프로토타입",
        font=("Arial", 10),
    ).pack(pady=(0, 10))

    model_ready = (ROOT / "checkpoints" / "best_msa_model_final.pt").is_file() or (ROOT / "checkpoints" / "best_msa_model.pt").is_file()
    status = tk.StringVar(
        value=("모델 준비 완료 | CPU 예측 가능" if model_ready else "모델 가중치를 찾을 수 없습니다")
    )
    tk.Label(root, textvariable=status, wraplength=520, justify="center", fg="#245c8a").pack(pady=8)

    def choose_and_predict():
        path = filedialog.askopenfilename(
            title="예측할 MSA 파일 선택",
            initialdir=str(ROOT / "data" / "processed" / "msa"),
            filetypes=[
                ("ProteinFoldAI MSA", "*.npz *.a3m *.fasta *.fa *.faa"),
                ("NPZ", "*.npz"),
                ("A3M", "*.a3m"),
                ("Aligned FASTA", "*.fasta *.fa *.faa"),
                ("All files", "*.*"),
            ],
        )
        if not path:
            return
        try:
            process, log_path = launch(ROOT / "predict_custom_msa.py", "--input", path, label="custom_prediction")
            status.set(
                f"예측을 시작했습니다 (PID {process.pid}): {Path(path).name}\n"
                f"결과: predictions/custom | 로그: {log_path.relative_to(ROOT)}"
            )
        except Exception as exc:
            messagebox.showerror("실행 오류", str(exc))

    def training_data_ready() -> bool:
        required = [
            ROOT / "data" / "processed",
            ROOT / "data" / "processed" / "msa",
            ROOT / "data" / "splits" / "train.txt",
            ROOT / "data" / "splits" / "val.txt",
            ROOT / "data" / "splits" / "test.txt",
        ]
        missing = [str(item.relative_to(ROOT)) for item in required if not item.exists()]
        if missing:
            messagebox.showinfo(
                "학습 데이터가 필요합니다",
                "이 데스크톱 배포본에는 모델 가중치와 예측 기능이 포함되어 있습니다.\n"
                "전체 재학습·독립 평가를 하려면 원본 프로젝트의 data 폴더가 필요합니다.\n\n"
                "누락 항목: " + ", ".join(missing),
            )
            return False
        return True

    def run_pipeline():
        if not training_data_ready():
            return
        if not messagebox.askyesno(
            "전체 학습 및 평가",
            "최종 모델 체크포인트와 학습 기록을 새 학습 결과로 갱신합니다.\n"
            "기존 데이터는 삭제하지 않습니다. 계속할까요?",
        ):
            return
        try:
            process, log_path = launch(ROOT / "run_final_pipeline.py", label="full_pipeline")
            status.set(f"전체 파이프라인 시작 (PID {process.pid}) | 로그: {log_path.relative_to(ROOT)}")
        except Exception as exc:
            messagebox.showerror("실행 오류", str(exc))

    def rerun_test():
        if not training_data_ready():
            return
        if not messagebox.askyesno(
            "기존 모델로 재평가",
            "학습은 생략하고 현재 체크포인트로 Test 예측과 평가를 다시 실행합니다.\n계속할까요?",
        ):
            return
        try:
            process, log_path = launch(ROOT / "run_final_pipeline.py", "--skip-training", label="test_rerun")
            status.set(f"Test 재예측·평가 시작 (PID {process.pid}) | 로그: {log_path.relative_to(ROOT)}")
        except Exception as exc:
            messagebox.showerror("실행 오류", str(exc))

    def refine_coordinates():
        if not (ROOT / "predictions").exists() or not any((ROOT / "predictions").glob("*.pdb")):
            messagebox.showinfo("예측 결과 없음", "먼저 PDB 구조를 예측하세요.")
            return
        if not messagebox.askyesno(
            "좌표 기하학 보정",
            "원본 예측 좌표는 그대로 보존하고 predictions/refined 에 별도 결과를 생성합니다.\n계속할까요?",
        ):
            return
        try:
            process, log_path = launch(ROOT / "reconstruction" / "refine_predictions.py", label="coordinate_refinement")
            status.set(f"좌표 보정 시작 (PID {process.pid}) | 로그: {log_path.relative_to(ROOT)}")
        except Exception as exc:
            messagebox.showerror("실행 오류", str(exc))

    def audit_geometry():
        if not training_data_ready():
            return
        try:
            process, log_path = launch(ROOT / "run_final_checks.py", label="final_quality_checks")
            status.set(f"최종 품질 검사 시작 (PID {process.pid}) | 로그: {log_path.relative_to(ROOT)}")
        except Exception as exc:
            messagebox.showerror("실행 오류", str(exc))

    def evaluate_refined():
        if not training_data_ready():
            return
        try:
            process, log_path = launch(ROOT / "evaluation" / "evaluate_msa.py", "--refined", label="refined_evaluation")
            status.set(f"보정 좌표 평가 시작 (PID {process.pid}) | 로그: {log_path.relative_to(ROOT)}")
        except Exception as exc:
            messagebox.showerror("실행 오류", str(exc))

    def choose_pymol_executable() -> str | None:
        settings = load_settings()
        stored = settings.get("pymol_executable")
        detected = find_pymol_executable(stored) if find_pymol_executable else None
        if detected:
            return detected

        messagebox.showinfo(
            "PyMOL 경로 지정",
            "PyMOL 실행 파일을 자동으로 찾지 못했습니다.\n"
            "설치된 PyMOL의 PyMOL.exe 또는 PyMOLWin.exe를 선택해 주세요.\n"
            "선택한 경로는 다음 실행을 위해 저장됩니다.",
        )
        selected = filedialog.askopenfilename(
            title="PyMOL 실행 파일 선택",
            filetypes=[("PyMOL 실행 파일", "*.exe"), ("All files", "*.*")],
        )
        if not selected:
            return None
        if find_pymol_executable and not find_pymol_executable(selected):
            messagebox.showerror("잘못된 파일", "선택한 파일을 실행할 수 없습니다.")
            return None
        save_pymol_path(selected)
        return selected

    def open_pymol():
        path = filedialog.askopenfilename(
            title="PyMOL에서 열 PDB 선택",
            initialdir=str(ROOT / "predictions"),
            filetypes=[("PDB structure", "*.pdb")],
        )
        if not path:
            return
        try:
            executable = choose_pymol_executable()
            if not executable:
                status.set("PyMOL 경로가 지정되지 않았습니다. PDB 파일은 보존되어 있습니다.")
                return
            if open_pdb_in_pymol is None:
                raise RuntimeError("PyMOL 실행 모듈을 불러오지 못했습니다.")
            process = open_pdb_in_pymol(path, executable)
            status.set(f"PyMOL 실행 요청 완료 (PID {process.pid}): {Path(path).name}")
        except Exception as exc:
            messagebox.showerror(
                "PyMOL 실행 실패",
                f"PyMOL을 실행하거나 PDB를 전달하지 못했습니다.\n\n{exc}\n\n"
                "PyMOL을 직접 실행한 뒤 명령창에 다음을 입력해도 됩니다:\n"
                f'load "{Path(path).as_posix()}"\nshow cartoon\norient',
            )
            status.set(f"PyMOL 실행 실패: {Path(path).name}")

    buttons = [
        ("선택한 MSA 파일 예측 (NPZ / A3M / FASTA)", choose_and_predict),
        ("전체 학습 → 독립 Test 예측 → 평가", run_pipeline),
        ("기존 모델로 Test 재예측·평가", rerun_test),
        ("최종 품질 검사 + 좌표 보정 + 비교 평가", audit_geometry),
        ("좌표 보정만 실행 (선택)", refine_coordinates),
        ("보정 좌표만 평가 (선택)", evaluate_refined),
        ("PDB 파일을 PyMOL로 열기", open_pymol),
        ("예측 결과 폴더 열기", lambda: open_folder(ROOT / "predictions")),
        ("평가 보고서 폴더 열기", lambda: open_folder(ROOT / "evaluation" / "results")),
    ]

    for label, callback in buttons:
        tk.Button(root, text=label, command=callback, width=48, height=1).pack(pady=3)

    tk.Label(
        root,
        text=(
            "참고: 연구용 프로토타입입니다. 출력은 C-alpha 좌표 기반이며 "
            "AlphaFold와 동등한 정확도를 보장하지 않습니다."
        ),
        wraplength=530,
        font=("Arial", 8),
        fg="#666666",
    ).pack(pady=(10, 4))

    root.mainloop()


if __name__ == "__main__":
    if not run_worker_if_requested():
        main()
