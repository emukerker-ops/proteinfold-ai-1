# ProteinFoldAI

**MSA 기반 단백질 구조 예측 연구용 프로토타입**

ProteinFoldAI는 다중서열정렬(Multiple Sequence Alignment, MSA)을 입력으로 받아 잔기 간 Cα 거리 분포를 예측하고, 거리 행렬을 근사적인 3차원 Cα 좌표로 복원한 뒤 PDB 파일로 저장하는 연구·교육용 프로젝트입니다.

> **중요:** 이 프로젝트는 AlphaFold의 대체품이 아닙니다. 출력은 전체 원자 구조가 아닌 Cα 좌표 중심의 간략화된 구조이며, 실험·의료·임상 판단에 사용하면 안 됩니다.

[English README](README_EN.md) · [PyMOL 설정 안내](PYMOL_SETUP.md) · [GitHub 업로드 안내](GITHUB_UPLOAD.md)

## 주요 기능

- Transformer 기반 MSA 인코더 및 잔기 쌍 거리 예측
- Train / Validation / 독립 Test 데이터 분리 및 학습 파이프라인
- 거리 행렬에서 3차원 Cα 좌표 복원
- PDB 및 NumPy 좌표 파일 생성
- 사용자 NPZ / A3M / 정렬된 FASTA 입력 예측
- Cα 기하학 검사 및 원본을 보존하는 별도 좌표 보정
- Tkinter 데스크톱 앱과 PyMOL 실행 지원

## 현재 실험 결과

현재 로컬 실험에서는 단백질 105개를 학습 83개, 검증 11개, 독립 테스트 11개로 나누어 사용했습니다.

| 평가 항목 | 원본 예측 | Cα 간격 보정 예측 |
|---|---:|---:|
| 평균 RMSD | 11.904 Å | 12.123 Å |
| 평균 거리 MAE | 10.933 Å | 10.650 Å |
| 테스트 성공 | 11 / 11 | 11 / 11 |

보정은 인접 Cα 사이 거리를 정상 범위에 맞추는 데 성공했지만, 평균 RMSD는 약간 커졌습니다. 즉, 국소적인 기하학 개선이 전체 접힘 구조의 정확도 향상을 뜻하지는 않습니다. 이 수치는 작은 로컬 데이터셋과 현재 분할에 대한 결과이며 일반적인 성능을 보장하지 않습니다.

## 1. 실행 환경

- Windows 10/11 권장
- Python 3.11 (64-bit)
- CPU 실행 지원 (CPU 학습은 오래 걸릴 수 있음)
- PyMOL은 선택 사항이며 별도로 설치해야 함
- **학습 가중치 5개는 이 배포 패키지에 포함되어 있음**
- **원본 학습 데이터셋은 용량·출처 관리 때문에 별도로 준비해야 함**

## 2. Windows 설치

### 일반 사용자: 데스크톱 실행 파일

GitHub 저장소의 **Actions → Build Windows Desktop App → 최신 실행 → Artifacts → ProteinFoldAI-Windows**에서 ZIP을 내려받아 압축을 풀고 `ProteinFoldAI\ProteinFoldAI.exe`를 실행합니다. Python을 별도로 설치하지 않아도 됩니다. PyMOL은 3D 보기 기능을 사용할 때만 별도로 설치해야 합니다.

GitHub에 코드를 올리면 Windows 빌드 작업이 자동 실행됩니다. 완료된 빌드는 Actions의 Artifacts에 제공됩니다.

### 개발자: Python으로 실행

저장소를 다운로드하거나 Git으로 복제한 뒤 `setup_windows.bat`을 실행하세요. 가상환경 `.venv`를 만들고 CPU용 PyTorch 및 나머지 의존성을 설치합니다.

PowerShell에서 직접 설치하려면 프로젝트 루트에서 실행합니다.

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

설치 후 `run_app.bat`을 실행하거나 다음 명령을 사용합니다.

```powershell
.venv\Scripts\python.exe app.py
```

개발에 사용한 WSL + Windows 가상환경에서 실행하는 경우:

```bash
cd /mnt/c/Users/USER/Desktop/ProteinFoldAI
./.venv/Scripts/python.exe app.py
```

## 3. 학습 가중치 준비

이 배포 패키지에는 아래 학습 가중치 5개가 `checkpoints/` 폴더에 포함되어 있습니다.

| 파일 | 용도 |
|---|---|
| `best_msa_model_final.pt` | 기본 MSA 예측용 최종 최고 검증 모델 (예측 스크립트가 우선 사용) |
| `last_msa_model_final.pt` | 최종 학습 실행의 마지막 저장 모델 |
| `best_msa_model.pt` | 이전 MSA 모델 체크포인트 |
| `last_msa_model.pt` | 이전 MSA 학습의 마지막 체크포인트 |
| `best_model.pt` | 기존 비-MSA 모델 체크포인트 |

일반적인 MSA 예측은 `best_msa_model_final.pt`를 우선 사용하고, 이 파일이 없을 때 이전 `best_msa_model.pt`를 사용합니다. 학습을 다시 실행하면 최종 체크포인트가 갱신될 수 있으므로 현재 가중치를 보존하려면 별도 백업을 권장합니다.

체크포인트 파일은 각각 GitHub의 일반 파일 크기 제한보다 충분히 작으므로 이 저장소에 함께 커밋할 수 있습니다. 이 패키지의 `.gitignore`는 해당 다섯 `.pt` 파일을 제외하지 않도록 설정되어 있습니다.

## 4. 데이터셋 폴더 구성

학습 및 평가 스크립트는 아래 구조를 사용합니다.

```text
data/
  processed/
    <PDB_ID>.npz
    msa/
      <PDB_ID>.npz
  splits/
    train.txt
    val.txt
    test.txt
```

NPZ 필드 및 분할 파일 형식은 [`data/README.md`](data/README.md)를 참고하세요. 대용량 데이터나 배포 권한이 확인되지 않은 파일은 GitHub에 올리지 않도록 `.gitignore`에서 `data/`를 제외했습니다.

## 5. 데스크톱 앱

일반 사용자는 GitHub Actions에서 생성된 Windows ZIP의 `ProteinFoldAI.exe`를 실행합니다. 소스 코드를 직접 실행하거나 수정하려면:

```bash
python app.py
```

Windows에서 직접 배포용 폴더를 빌드하려면 `build_windows_exe.bat`을 실행합니다. 빌드 결과는 `dist\ProteinFoldAI\`에 생성됩니다.

앱에서 수행할 수 있는 작업:

- 선택한 NPZ / A3M / 정렬 FASTA 파일로 사용자 예측
- 전체 학습 → 독립 Test 예측 → 평가
- 기존 체크포인트로 Test 재예측 및 평가
- Cα 기하학 검사 및 좌표 보정
- 선택한 PDB를 PyMOL에서 열기
- 예측 및 평가 결과 폴더 열기

사용자 입력 예측 결과는 `predictions/custom/`에 생성됩니다. 기존 테스트 예측 결과는 덮어쓰지 않습니다.

### PyMOL 실행

PDB 열기 기능은 PATH, 일반적인 Windows 설치 위치, Windows App Paths 레지스트리를 확인합니다. 자동으로 찾지 못하면 앱에서 `PyMOL.exe` 또는 `PyMOLWin.exe`를 직접 선택하도록 안내합니다. 선택한 실행 파일 경로는 사용자 설정에 저장되어 다음 실행부터 재사용됩니다.

PyMOL은 별도 프로그램이며 설치 스크립트가 자동으로 설치하지 않습니다. 수동으로 열려면 PyMOL 명령창에서 아래처럼 실행할 수 있습니다.

```pymol
load C:/path/to/predictions/example_msa_predicted.pdb
hide everything
show cartoon
spectrum count, rainbow
orient
```

## 6. 학습 및 평가 명령

전체 학습 + 독립 테스트 예측 + 평가:

```bash
python run_final_pipeline.py
```

기존 체크포인트를 사용하고 학습 생략:

```bash
python run_final_pipeline.py --skip-training
```

사전 점검:

```bash
python preflight.py
```

원본을 보존하면서 기하학 검사, 별도 좌표 보정, 보정 결과 테스트 평가:

```bash
python run_final_checks.py
```

원본 결과는 `predictions/`, 보정 결과는 `predictions/refined/`에 각각 저장됩니다.

## 7. 프로젝트 구조

```text
app.py                         # Tkinter 데스크톱 앱
predict_custom_msa.py          # 사용자 입력 MSA 예측
predict_msa.py                 # 데이터셋 예측
models/                         # MSA Transformer 및 거리 예측 모델
preprocessing/                  # MSA와 구조 데이터 전처리
training/                       # 데이터셋 및 학습
reconstruction/                 # 거리-좌표 복원 및 보정
evaluation/                     # 독립 테스트 및 기하학 평가
visualization/                  # PDB / PyMOL 도구
```

## 8. 한계

- 학습 데이터가 105개로 작고, 모델 입력 길이는 최대 128 잔기로 제한됩니다.
- 사용자 입력 MSA는 최대 64개 서열을 사용합니다.
- 출력 PDB에는 Cα 좌표만 있습니다. 곁사슬, 전체 주사슬 원자, 리간드, 용매 및 완전한 입체화학은 모델링하지 않습니다.
- Cα 간격 검사는 기본적인 기하학 검사이며 전체 구조 검증이 아닙니다.
- 좌표 보정으로 인접 잔기 간격을 개선해도 전체 RMSD가 좋아진다는 보장은 없습니다.
- 단백질마다 예측 정확도가 달라지므로 독립적인 평가가 필요합니다.

## 라이선스

아직 이 저장소에 적용할 오픈소스 라이선스를 선택하지 않았습니다. 다른 사람이 코드를 재사용하거나 재배포하도록 공개하기 전에 적절한 라이선스를 추가하세요.
