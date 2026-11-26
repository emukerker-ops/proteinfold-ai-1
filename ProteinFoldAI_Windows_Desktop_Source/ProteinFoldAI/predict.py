from pathlib import Path

import numpy as np
import torch

from models.protein_folding import ProteinFoldingModel
from models.sequence_encoder import encode_sequence
from reconstruction.geometry import logits_to_distances
from reconstruction.distance_to_3d import distance_to_3d
from visualization.export_pdb import export_pdb


ROOT = Path(__file__).resolve().parent
DEVICE = torch.device("cpu")

CHECKPOINT = ROOT / "checkpoints" / "best_model.pt"
OUTPUT_DIR = ROOT / "predictions"


def predict(sequence):
    sequence = sequence.upper().strip()

    allowed = set("ACDEFGHIKLMNPQRSTVWY")

    if not sequence:
        raise ValueError("단백질 서열을 입력하세요.")

    if not set(sequence).issubset(allowed):
        raise ValueError("올바르지 않은 아미노산 문자가 있습니다.")

    if len(sequence) < 3 or len(sequence) > 128:
        raise ValueError("서열 길이는 3~128개로 제한됩니다.")

    if not CHECKPOINT.exists():
        raise FileNotFoundError(
            "학습된 모델이 없습니다. 먼저 모델을 학습하세요."
        )

    tokens = encode_sequence(sequence).unsqueeze(0).to(DEVICE)

    residue_numbers = torch.arange(
        1, len(sequence) + 1,
        device=DEVICE
    ).unsqueeze(0)

    mask = torch.ones_like(tokens, dtype=torch.bool)

    model = ProteinFoldingModel().to(DEVICE)

    checkpoint = torch.load(
        CHECKPOINT,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    with torch.no_grad():
        logits = model(tokens, residue_numbers, mask)
        distances = logits_to_distances(logits)[0]

    coordinates = distance_to_3d(distances)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    export_pdb(
        sequence,
        coordinates,
        OUTPUT_DIR / "predicted_structure.pdb"
    )

    np.save(
        OUTPUT_DIR / "predicted_coordinates.npy",
        coordinates
    )

    np.savetxt(
        OUTPUT_DIR / "predicted_coordinates.txt",
        coordinates,
        fmt="%.6f"
    )

    print("\n===== ProteinFoldAI 예측 완료 =====")
    print("입력 서열 길이:", len(sequence))
    print("좌표 크기:", coordinates.shape)
    print("PDB 저장:", OUTPUT_DIR / "predicted_structure.pdb")

    return coordinates


if __name__ == "__main__":

    sequence = input(
        "예측할 단백질 아미노산 서열을 입력하세요:\n"
    )

    predict(sequence)