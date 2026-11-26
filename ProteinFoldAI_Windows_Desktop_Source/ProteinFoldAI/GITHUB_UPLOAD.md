# GitHub에 저장소 올리기

## 방법 A: GitHub 웹사이트에서 업로드

1. GitHub에서 새 repository를 만듭니다. 이름 예: `ProteinFoldAI`.
2. 새 저장소 생성 시 README, `.gitignore`, License 자동 생성은 선택하지 않습니다. 이 ZIP 안에 파일이 이미 있습니다.
3. `ProteinFoldAI_GitHub_Ready.zip`을 PC에 압축 해제합니다.
4. 압축 해제한 `ProteinFoldAI` 폴더 안의 **파일과 하위 폴더 전체**를 새 GitHub 저장소의 `Add file` → `Upload files` 화면에 올립니다. ZIP 파일 자체만 업로드하면 코드 저장소가 되지 않습니다.
5. 업로드 목록에 `.gitignore`, `README.md`, `app.py`, `models/`, `training/` 등이 보이는지 확인한 뒤 Commit 합니다.

## 방법 B: Git 명령어 사용

압축 해제한 `ProteinFoldAI` 폴더에서 터미널을 열고 아래 명령을 실행합니다. 마지막 URL은 본인의 GitHub 저장소 주소로 바꿉니다.

```bash
git init
git add .
git status
git commit -m "Initial ProteinFoldAI prototype"
git branch -M main
git remote add origin https://github.com/<YOUR-ACCOUNT>/ProteinFoldAI.git
git push -u origin main
```

`git status`에서 `checkpoints/*.pt` 5개가 업로드 대상으로 표시되는지 확인하세요. 반대로 `data/`의 실제 데이터, `.venv/`, `predictions/`, 임시 결과 파일은 업로드 대상으로 표시되면 안 됩니다. 확인 후 commit 하세요.

## 학습 가중치 배포

이 패키지에는 다섯 개의 학습 가중치가 `checkpoints/`에 포함되어 있습니다. 모든 가중치 파일은 각각 100 MB보다 작으므로 일반 Git 저장소에 함께 커밋할 수 있습니다. `git status`에서 다섯 `.pt` 파일이 추가 대상으로 보이는지 확인하세요. 원본 학습 데이터셋은 별도로 관리합니다.

## 라이선스

공개 저장소를 만들기 전에 프로젝트에 적용할 오픈소스 라이선스를 선택하세요. 현재 패키지는 임의로 MIT 등 특정 라이선스를 부여하지 않았습니다.
