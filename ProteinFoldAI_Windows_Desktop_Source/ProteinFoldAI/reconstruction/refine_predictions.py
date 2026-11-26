
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]

PREDICTION_DIR = ROOT / "predictions"
MSA_DIR = ROOT / "data" / "processed" / "msa"
OUTPUT_DIR = PREDICTION_DIR / "refined"

AA_TO_3 = {
    "A": "ALA", "C": "CYS", "D": "ASP",
    "E": "GLU", "F": "PHE", "G": "GLY",
    "H": "HIS", "I": "ILE", "K": "LYS",
    "L": "LEU", "M": "MET", "N": "ASN",
    "P": "PRO", "Q": "GLN", "R": "ARG",
    "S": "SER", "T": "THR", "V": "VAL",
    "W": "TRP", "Y": "TYR"
}

BOND_LENGTH = 3.83
STEPS = 300
LEARNING_RATE = 0.02


def refine_coordinates(coordinates):
    coordinates = np.asarray(
        coordinates,
        dtype=np.float32
    )

    if coordinates.ndim != 2 or coordinates.shape[1] != 3:
        raise ValueError("좌표는 (N, 3) 형태여야 합니다.")

    if len(coordinates) < 3:
        raise ValueError("최소 3개 잔기가 필요합니다.")

    if not np.isfinite(coordinates).all():
        raise ValueError("좌표에 NaN 또는 무한대가 있습니다.")

    initial = torch.tensor(coordinates)
    initial = initial - initial.mean(dim=0, keepdim=True)

    xyz = torch.nn.Parameter(initial.clone())

    optimizer = torch.optim.Adam(
        [xyz],
        lr=LEARNING_RATE
    )

    n = len(coordinates)

    # 인접하지 않은 잔기 쌍의 거리는 초기 예측 형태를 최대한 유지
    pair_i, pair_j = torch.triu_indices(
        n,
        n,
        offset=3
    )

    target_distances = torch.linalg.vector_norm(
        initial[pair_i] - initial[pair_j],
        dim=-1
    )

    for step in range(STEPS):
        optimizer.zero_grad()

        # 비국소 잔기 거리 보존
        current_distances = torch.linalg.vector_norm(
            xyz[pair_i] - xyz[pair_j],
            dim=-1
        )

        pair_loss = torch.mean(
            (current_distances - target_distances) ** 2
        )

        # 인접 C-alpha 원자 사이의 거리
        bonds = torch.linalg.vector_norm(
            xyz[1:] - xyz[:-1],
            dim=-1
        )

        bond_loss = torch.mean(
            (bonds - BOND_LENGTH) ** 2
        )

        # 두 칸 떨어진 C-alpha 거리의 과도한 왜곡 방지
        second_bonds = torch.linalg.vector_norm(
            xyz[2:] - xyz[:-2],
            dim=-1
        )

        second_loss = torch.mean(
            torch.relu(4.5 - second_bonds) ** 2
            + torch.relu(second_bonds - 7.5) ** 2
        )

        # 초기 좌표에서 불필요하게 크게 이동하는 것을 제한
        anchor_loss = torch.mean(
            (xyz - initial) ** 2
        )

        loss = (
            pair_loss
            + 8.0 * bond_loss
            + 0.5 * second_loss
            + 0.01 * anchor_loss
        )

        loss.backward()
        optimizer.step()

        # 좌표 중심을 원점으로 유지
        with torch.no_grad():
            xyz.sub_(
                xyz.mean(dim=0, keepdim=True)
            )

    refined = xyz.detach().cpu().numpy()

    if not np.isfinite(refined).all():
        raise RuntimeError("보정 좌표가 유효하지 않습니다.")

    return refined


def save_pdb(sequence, coordinates, output_path):
    if len(sequence) != len(coordinates):
        raise ValueError(
            "서열과 좌표의 길이가 일치하지 않습니다."
        )

    with output_path.open("w", encoding="ascii") as f:
        f.write("HEADER    PROTEINFOLDAI REFINED MODEL\n")

        for i, (aa, xyz) in enumerate(
            zip(sequence, coordinates),
            start=1
        ):
            residue = AA_TO_3.get(aa, "UNK")
            x, y, z = xyz

            line = (
                f"ATOM  {i:5d}  CA  {residue:3s} A{i:4d}    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}"
                f"{1.00:6.2f}{50.00:6.2f}           C\n"
            )

            f.write(line)

        f.write("TER\n")
        f.write("END\n")


def main():
    torch.set_num_threads(2)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    prediction_files = sorted(
        PREDICTION_DIR.glob("*_msa_coordinates.npy")
    )

    if not prediction_files:
        raise FileNotFoundError(
            "예측 좌표가 없습니다. 먼저 predict_msa.py를 실행하세요."
        )

    print("===== 3차원 좌표 보정 시작 =====")

    success = 0

    for path in prediction_files:
        pdb_id = path.name.replace(
            "_msa_coordinates.npy",
            ""
        ).upper()

        msa_path = MSA_DIR / f"{pdb_id}.npz"

        if not msa_path.exists():
            print(f"MSA 없음, 건너뜀: {pdb_id}")
            continue

        try:
            coordinates = np.load(
                path,
                allow_pickle=False
            )

            with np.load(
                msa_path,
                allow_pickle=False
            ) as data:
                sequence = str(
                    data["query_sequence"].item()
                )

            refined = refine_coordinates(coordinates)

            np.save(
                OUTPUT_DIR / f"{pdb_id}_refined.npy",
                refined
            )

            save_pdb(
                sequence,
                refined,
                OUTPUT_DIR / f"{pdb_id}_refined.pdb"
            )

            original_bonds = np.linalg.norm(
                np.diff(coordinates, axis=0),
                axis=1
            )

            refined_bonds = np.linalg.norm(
                np.diff(refined, axis=0),
                axis=1
            )

            print(
                f"{pdb_id} | "
                f"기존 평균 결합 거리: {original_bonds.mean():.3f} Å | "
                f"보정 후: {refined_bonds.mean():.3f} Å"
            )

            success += 1

        except Exception as error:
            print(f"오류: {pdb_id} | {error}")

    print("\n===== 좌표 보정 완료 =====")
    print("성공한 단백질:", success)
    print("결과 폴더:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
