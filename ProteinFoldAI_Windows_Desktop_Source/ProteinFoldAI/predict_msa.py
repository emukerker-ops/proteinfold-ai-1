
from pathlib import Path

import argparse
import numpy as np
import torch

from models.protein_folding_msa import MSAProteinFoldingModel


ROOT = Path(__file__).resolve().parent

FINAL_CHECKPOINT_PATH = ROOT / "checkpoints" / "best_msa_model_final.pt"
LEGACY_CHECKPOINT_PATH = ROOT / "checkpoints" / "best_msa_model.pt"
MSA_DIR = ROOT / "data" / "processed" / "msa"
OUTPUT_DIR = ROOT / "predictions"

NUM_BINS = 36
MIN_DISTANCE = 2.0
MAX_DISTANCE = 20.0
MAX_LENGTH = 128


AA_TO_3 = {
    "A": "ALA", "C": "CYS", "D": "ASP",
    "E": "GLU", "F": "PHE", "G": "GLY",
    "H": "HIS", "I": "ILE", "K": "LYS",
    "L": "LEU", "M": "MET", "N": "ASN",
    "P": "PRO", "Q": "GLN", "R": "ARG",
    "S": "SER", "T": "THR", "V": "VAL",
    "W": "TRP", "Y": "TYR",
    "X": "UNK"
}


def scalar_string(value):
    value = np.asarray(value)

    if value.ndim == 0:
        return str(value.item())

    return str(value.tolist())


def load_model():
    CHECKPOINT_PATH = (
        FINAL_CHECKPOINT_PATH
        if FINAL_CHECKPOINT_PATH.exists()
        else LEGACY_CHECKPOINT_PATH
    )
    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"학습 모델이 없습니다: {FINAL_CHECKPOINT_PATH} 또는 {LEGACY_CHECKPOINT_PATH}"
        )

    try:
        checkpoint = torch.load(
            CHECKPOINT_PATH,
            map_location="cpu",
            weights_only=True
        )
    except TypeError:
        checkpoint = torch.load(
            CHECKPOINT_PATH,
            map_location="cpu"
        )

    config = checkpoint.get("model_config", {})

    model = MSAProteinFoldingModel(
        embed_dim=int(config.get("embed_dim", 128)),
        num_heads=int(config.get("num_heads", 4)),
        num_layers=int(config.get("num_layers", 2)),
        pair_dim=int(config.get("pair_dim", 256)),
        num_bins=int(config.get("num_bins", NUM_BINS)),
        max_length=int(config.get("max_length", MAX_LENGTH))
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print("학습된 MSA 모델 불러오기 성공!")
    print("학습 Epoch:", checkpoint.get("epoch", "정보 없음"))
    print("검증 Loss:", checkpoint.get("val_loss", "정보 없음"))

    return model


def logits_to_distances(logits):
    """
    거리 예측 logits를 실수 거리 행렬로 변환한다.
    """

    centers = torch.linspace(
        MIN_DISTANCE + (MAX_DISTANCE - MIN_DISTANCE) / (2 * NUM_BINS),
        MAX_DISTANCE - (MAX_DISTANCE - MIN_DISTANCE) / (2 * NUM_BINS),
        NUM_BINS,
        device=logits.device
    )

    probabilities = torch.softmax(logits, dim=-1)

    distances = torch.sum(
        probabilities * centers,
        dim=-1
    )

    distances = 0.5 * (
        distances + distances.transpose(0, 1)
    )

    distances.fill_diagonal_(0.0)

    return distances.cpu().numpy()


def distance_to_3d(distances):
    """
    Classical Multidimensional Scaling(MDS)을 이용해
    거리 행렬을 3차원 좌표로 변환한다.
    """

    if distances.ndim != 2:
        raise ValueError("거리 행렬은 2차원이어야 합니다.")

    if distances.shape[0] != distances.shape[1]:
        raise ValueError("거리 행렬은 정사각형이어야 합니다.")

    n = distances.shape[0]

    if n < 3:
        raise ValueError("최소 3개 잔기가 필요합니다.")

    distances = 0.5 * (
        distances + distances.T
    )

    distances = np.maximum(distances, 0.0)
    np.fill_diagonal(distances, 0.0)

    squared = distances ** 2

    identity = np.eye(n)
    ones = np.ones((n, n)) / n

    centering = identity - ones

    gram = -0.5 * (
        centering @ squared @ centering
    )

    eigenvalues, eigenvectors = np.linalg.eigh(gram)

    order = np.argsort(eigenvalues)[::-1][:3]

    selected_values = np.maximum(
        eigenvalues[order],
        0.0
    )

    selected_vectors = eigenvectors[:, order]

    coordinates = (
        selected_vectors *
        np.sqrt(selected_values)[None, :]
    )

    if coordinates.shape[1] < 3:
        coordinates = np.pad(
            coordinates,
            ((0, 0), (0, 3 - coordinates.shape[1]))
        )

    return coordinates.astype(np.float32)


def save_pdb(sequence, coordinates, output_path):
    """
    C-alpha 좌표만 포함하는 PDB 파일을 생성한다.
    """

    if len(sequence) != len(coordinates):
        raise ValueError(
            "서열 길이와 좌표 개수가 다릅니다."
        )

    with output_path.open("w", encoding="ascii") as f:
        f.write("HEADER    PROTEINFOLDAI MSA PREDICTION\n")

        for i, (aa, xyz) in enumerate(
            zip(sequence, coordinates),
            start=1
        ):
            residue_name = AA_TO_3.get(
                aa,
                "UNK"
            )

            x, y, z = xyz

            line = (
                f"ATOM  {i:5d}  CA  {residue_name:3s} A{i:4d}    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}"
                f"{1.00:6.2f}{50.00:6.2f}           C\n"
            )

            f.write(line)

        f.write("TER\n")
        f.write("END\n")


def predict_one(model, msa_path):
    """
    하나의 단백질 MSA를 이용해 3차원 구조를 예측한다.
    """

    print(f"\n예측 대상: {msa_path.stem}")

    with np.load(msa_path, allow_pickle=False) as data:
        msa_array = np.asarray(
            data["msa"],
            dtype=np.int64
        )

        sequence = scalar_string(
            data["query_sequence"]
        ).upper()

        query_id = scalar_string(
            data["query_id"]
        )

    if msa_array.ndim != 2:
        raise ValueError("MSA는 (N, L) 형태여야 합니다.")

    if msa_array.shape[1] > MAX_LENGTH:
        raise ValueError("MSA 길이가 모델의 최대 길이를 초과했습니다.")

    # 첫 번째 서열에서 실제 아미노산 위치 찾기
    query_row = msa_array[0]

    query_columns = np.flatnonzero(
        (query_row != 0) &
        (query_row != 22)
    )

    if len(query_columns) != len(sequence):
        raise ValueError(
            "MSA 기준 서열과 query_sequence 길이가 일치하지 않습니다."
        )

    msa_tensor = torch.tensor(
        msa_array,
        dtype=torch.long
    ).unsqueeze(0)

    with torch.no_grad():
        logits = model(msa_tensor)

    full_distances = logits_to_distances(
        logits[0]
    )

    # 검색 기준 서열에 해당하는 열만 선택
    residue_distances = full_distances[
        np.ix_(query_columns, query_columns)
    ]

    coordinates = distance_to_3d(
        residue_distances
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    pdb_id = msa_path.stem.upper()

    pdb_path = OUTPUT_DIR / f"{pdb_id}_msa_predicted.pdb"
    coordinate_path = OUTPUT_DIR / f"{pdb_id}_msa_coordinates.npy"

    save_pdb(
        sequence,
        coordinates,
        pdb_path
    )

    np.save(
        coordinate_path,
        coordinates
    )

    print("기준 서열:", query_id)
    print("아미노산 개수:", len(sequence))
    print("3차원 좌표 크기:", coordinates.shape)
    print("PDB 저장:", pdb_path)
    print("좌표 저장:", coordinate_path)
    return pdb_path, coordinate_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["all", "test"], default="all")
    args = parser.parse_args()

    torch.set_num_threads(2)
    print("===== ProteinFoldAI 구조 예측 =====")
    model = load_model()

    msa_files = sorted(MSA_DIR.glob("*.npz"))
    if not msa_files:
        raise FileNotFoundError(f"MSA 파일을 찾을 수 없습니다: {MSA_DIR}")

    if args.split == "test":
        split_file = ROOT / "data" / "splits" / "test.txt"
        if not split_file.exists():
            raise FileNotFoundError(f"Test split 파일이 없습니다: {split_file}")
        test_ids = {
            line.strip().upper()
            for line in split_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        }
        msa_files = [p for p in msa_files if p.stem.upper() in test_ids]
        if not msa_files:
            raise RuntimeError("Test split에 해당하는 MSA 파일이 없습니다.")

    print(f"예측 대상 단백질: {len(msa_files)}개 (split={args.split})")
    failures = []
    for msa_path in msa_files:
        try:
            predict_one(model, msa_path)
        except Exception as error:
            failures.append((msa_path.name, str(error)))
            print(f"예측 실패: {msa_path.name} | {error}")

    print("\n===== 예측 종료 =====")
    print("성공:", len(msa_files) - len(failures), "/", len(msa_files))
    print("결과 폴더:", OUTPUT_DIR)
    if failures:
        print("실패 목록:", failures)
        raise RuntimeError(f"{len(failures)}개 단백질 예측 실패")



if __name__ == "__main__":
    main()
