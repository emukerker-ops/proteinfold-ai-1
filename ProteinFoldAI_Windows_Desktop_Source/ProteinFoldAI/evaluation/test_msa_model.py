
from pathlib import Path
import csv

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from training.msa_dataset import MSAStructureDataset
from models.protein_folding_msa import MSAProteinFoldingModel


ROOT = Path(__file__).resolve().parents[1]

CHECKPOINT_PATH = ROOT / "checkpoints" / "best_msa_model.pt"
SPLIT_DIR = ROOT / "data" / "splits"
RESULT_DIR = ROOT / "evaluation" / "results"

DEVICE = torch.device("cpu")
NUM_BINS = 36


def load_test_ids():
    path = SPLIT_DIR / "test.txt"

    if not path.exists():
        raise FileNotFoundError(
            "test.txt가 없습니다. 데이터 분할을 먼저 실행하세요."
        )

    return {
        line.strip().upper()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }


def kabsch_rmsd(predicted, reference):
    predicted = np.asarray(predicted, dtype=np.float64)
    reference = np.asarray(reference, dtype=np.float64)

    p = predicted - predicted.mean(axis=0)
    q = reference - reference.mean(axis=0)

    covariance = p.T @ q

    u, _, vt = np.linalg.svd(covariance)

    rotation = u @ vt

    if np.linalg.det(rotation) < 0:
        u[:, -1] *= -1
        rotation = u @ vt

    aligned = p @ rotation

    difference = aligned - q

    return float(
        np.sqrt(
            np.mean(
                np.sum(difference ** 2, axis=1)
            )
        )
    )


def classical_mds(distances):
    n = len(distances)

    if n < 3:
        raise ValueError("MDS에는 최소 3개 잔기가 필요합니다.")

    d2 = distances ** 2

    identity = np.eye(n)
    centering = identity - np.ones((n, n)) / n

    gram = -0.5 * centering @ d2 @ centering

    eigenvalues, eigenvectors = np.linalg.eigh(gram)

    order = np.argsort(eigenvalues)[::-1][:3]

    values = np.maximum(
        eigenvalues[order],
        0.0
    )

    vectors = eigenvectors[:, order]

    coordinates = vectors * np.sqrt(values)[None, :]

    if coordinates.shape[1] < 3:
        coordinates = np.pad(
            coordinates,
            ((0, 0), (0, 3 - coordinates.shape[1]))
        )

    return coordinates


def predicted_distances(logits):
    centers = torch.linspace(
        2.25,
        19.75,
        NUM_BINS,
        device=logits.device
    )

    probabilities = torch.softmax(
        logits,
        dim=-1
    )

    distances = torch.sum(
        probabilities * centers,
        dim=-1
    )

    distances = 0.5 * (
        distances + distances.transpose(0, 1)
    )

    distances.fill_diagonal_(0.0)

    return distances.cpu().numpy()


def evaluate_batch(model, batch):
    msa = batch["msa"].to(DEVICE)
    coordinates = batch["coordinates"].to(DEVICE)
    mask = batch["mask"].to(DEVICE)

    with torch.no_grad():
        logits = model(msa)

    predicted = predicted_distances(logits[0])

    valid_indices = torch.nonzero(
        mask[0],
        as_tuple=True
    )[0].cpu().numpy()

    reference = coordinates[0, valid_indices].cpu().numpy()

    predicted = predicted[
        np.ix_(valid_indices, valid_indices)
    ]

    if len(reference) < 3:
        raise ValueError("평가할 유효 잔기가 부족합니다.")

    # 예측 거리 행렬과 실제 구조의 거리 행렬 비교
    reference_diff = (
        reference[:, None, :] -
        reference[None, :, :]
    )

    reference_distances = np.linalg.norm(
        reference_diff,
        axis=-1
    )

    upper = np.triu_indices(
        len(reference),
        k=1
    )

    distance_mae = float(
        np.mean(
            np.abs(
                predicted[upper] -
                reference_distances[upper]
            )
        )
    )

    # 거리 행렬을 3차원 좌표로 재구성
    reconstructed = classical_mds(predicted)

    rmsd = kabsch_rmsd(
        reconstructed,
        reference
    )

    return {
        "residues": len(reference),
        "distance_mae_angstrom": distance_mae,
        "reconstructed_rmsd_angstrom": rmsd
    }


def main():
    torch.set_num_threads(2)

    print("===== 독립 테스트 평가 =====")

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"학습된 모델이 없습니다: {CHECKPOINT_PATH}"
        )

    try:
        checkpoint = torch.load(
            CHECKPOINT_PATH,
            map_location=DEVICE,
            weights_only=True
        )
    except TypeError:
        checkpoint = torch.load(
            CHECKPOINT_PATH,
            map_location=DEVICE
        )

    config = checkpoint["model_config"]

    model = MSAProteinFoldingModel(
        embed_dim=config["embed_dim"],
        num_heads=config["num_heads"],
        num_layers=config["num_layers"],
        pair_dim=config["pair_dim"],
        num_bins=config["num_bins"],
        max_length=config["max_length"]
    ).to(DEVICE)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    dataset = MSAStructureDataset()

    test_ids = load_test_ids()

    dataset_ids = [
        sample[0].upper()
        for sample in dataset.samples
    ]

    test_indices = [
        i for i, pdb_id in enumerate(dataset_ids)
        if pdb_id in test_ids
    ]

    found_ids = {
        dataset_ids[i]
        for i in test_indices
    }

    if found_ids != test_ids:
        raise RuntimeError(
            "Test 분할과 현재 Dataset의 ID가 일치하지 않습니다. "
            f"찾지 못한 ID: {sorted(test_ids - found_ids)[:10]}"
        )

    if not test_indices:
        raise RuntimeError("독립 테스트 데이터가 없습니다.")

    loader = DataLoader(
        Subset(dataset, test_indices),
        batch_size=1,
        shuffle=False,
        num_workers=0
    )

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    results = []

    for batch in loader:
        pdb_id = batch["pdb_id"][0]

        try:
            metrics = evaluate_batch(
                model,
                batch
            )

            row = {
                "pdb_id": pdb_id,
                **metrics
            }

            results.append(row)

            print(
                f"{pdb_id} | "
                f"잔기 {metrics['residues']} | "
                f"거리 MAE "
                f"{metrics['distance_mae_angstrom']:.3f} Å | "
                f"MDS RMSD "
                f"{metrics['reconstructed_rmsd_angstrom']:.3f} Å"
            )

        except Exception as error:
            print(f"평가 제외: {pdb_id} | {error}")

    if not results:
        raise RuntimeError("테스트 평가 결과가 없습니다.")

    output_path = RESULT_DIR / "independent_test_results.csv"

    with output_path.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as f:
        writer = csv.DictWriter(
            f,
            fieldnames=list(results[0].keys())
        )

        writer.writeheader()
        writer.writerows(results)

    mean_mae = np.mean([
        row["distance_mae_angstrom"]
        for row in results
    ])

    mean_rmsd = np.mean([
        row["reconstructed_rmsd_angstrom"]
        for row in results
    ])

    print("\n===== 독립 테스트 최종 결과 =====")
    print("평가 단백질:", len(results))
    print(f"평균 거리 MAE: {mean_mae:.3f} Å")
    print(f"평균 MDS RMSD: {mean_rmsd:.3f} Å")
    print("보고서:", output_path)


if __name__ == "__main__":
    main()
