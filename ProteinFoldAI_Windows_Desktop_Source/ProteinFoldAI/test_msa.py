
from pathlib import Path

import numpy as np
import torch

from models.protein_folding_msa import MSAProteinFoldingModel


ROOT = Path(__file__).resolve().parent

MSA_PATH = (
    ROOT
    / "data"
    / "processed"
    / "msa"
    / "1CRN.npz"
)


def main():
    if not MSA_PATH.exists():
        raise FileNotFoundError(
            f"MSA 파일을 찾을 수 없습니다: {MSA_PATH}"
        )

    data = np.load(MSA_PATH)

    msa = torch.tensor(
        data["msa"],
        dtype=torch.long
    ).unsqueeze(0)

    model = MSAProteinFoldingModel(
        embed_dim=128,
        num_heads=4,
        num_layers=2,
        pair_dim=256,
        num_bins=36,
        max_length=128
    )

    model.eval()

    with torch.no_grad():
        logits = model(msa)

    print("\n===== MSA 통합 모델 테스트 =====")

    print("입력 MSA:", tuple(msa.shape))
    print("출력 거리 예측:", tuple(logits.shape))

    print(
        "대칭성 확인:",
        torch.allclose(
            logits,
            logits.transpose(1, 2),
            atol=1e-6
        )
    )

    print(
        "출력값 유한성:",
        torch.isfinite(logits).all().item()
    )

    print(
        "예측 거리 구간 수:",
        logits.shape[-1]
    )

    print("\n테스트 종료!")


if __name__ == "__main__":
    main()
