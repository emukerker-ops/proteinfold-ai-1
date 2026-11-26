from pathlib import Path
import random

import numpy as np
from Bio.Align import PairwiseAligner


ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed"
SPLIT_DIR = ROOT / "data" / "splits"

SPLIT_DIR.mkdir(parents=True, exist_ok=True)

IDENTITY_THRESHOLD = 0.30
COVERAGE_THRESHOLD = 0.80

SEED = 42


def load_sequences():
    sequences = {}

    for file in sorted(DATA_DIR.glob("*.npz")):
        with np.load(file, allow_pickle=False) as data:
            sequence = str(data["sequence"].item())

        sequences[file.stem] = sequence

    return sequences


def create_aligner():
    aligner = PairwiseAligner()

    aligner.mode = "global"
    aligner.match_score = 2
    aligner.mismatch_score = -1
    aligner.open_gap_score = -5
    aligner.extend_gap_score = -0.5

    return aligner


def calculate_similarity(seq1, seq2, aligner):
    alignment = aligner.align(seq1, seq2)[0]

    indices = alignment.indices

    valid = (indices[0] >= 0) & (indices[1] >= 0)

    aligned_pairs = int(valid.sum())

    if aligned_pairs == 0:
        return 0.0, 0.0

    matches = (
        seq1[indices[0][valid]]
        == seq2[indices[1][valid]]
    ).sum()

    identity = matches / aligned_pairs

    coverage1 = aligned_pairs / len(seq1)
    coverage2 = aligned_pairs / len(seq2)

    coverage = min(coverage1, coverage2)

    return identity, coverage


def find_clusters(sequences):
    ids = list(sequences.keys())
    aligner = create_aligner()

    parent = {pdb_id: pdb_id for pdb_id in ids}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]

        return x

    def union(a, b):
        root_a = find(a)
        root_b = find(b)

        if root_a != root_b:
            parent[root_b] = root_a

    print("단백질 유사도 검사 시작")

    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):

            a = ids[i]
            b = ids[j]

            identity, coverage = calculate_similarity(
                sequences[a],
                sequences[b],
                aligner
            )

            if (
                identity >= IDENTITY_THRESHOLD
                and coverage >= COVERAGE_THRESHOLD
            ):
                union(a, b)

    clusters = {}

    for pdb_id in ids:
        root = find(pdb_id)
        clusters.setdefault(root, []).append(pdb_id)

    return list(clusters.values())


def split_clusters(clusters):
    random.seed(SEED)

    clusters = sorted(
        clusters,
        key=len,
        reverse=True
    )

    random.shuffle(clusters)

    total = sum(len(c) for c in clusters)

    targets = {
        "train": total * 0.8,
        "val": total * 0.1,
        "test": total * 0.1
    }

    result = {
        "train": [],
        "val": [],
        "test": []
    }

    for cluster in clusters:
        # 현재 목표 대비 가장 부족한 그룹에 배정
        destination = max(
            result,
            key=lambda key: targets[key] - len(result[key])
        )

        result[destination].extend(cluster)

    return result


def main():
    sequences = load_sequences()

    if len(sequences) < 3:
        raise ValueError(
            "데이터가 너무 적습니다. 최소 3개 이상의 단백질이 필요합니다."
        )

    print("전체 단백질:", len(sequences))

    clusters = find_clusters(sequences)

    print("유사도 그룹:", len(clusters))

    if len(clusters) < 3:
        raise ValueError(
            "독립적인 유사도 그룹이 3개 미만입니다. "
            "더 다양한 단백질 데이터를 수집해야 합니다."
        )

    splits = split_clusters(clusters)

    for name, ids in splits.items():
        output = SPLIT_DIR / f"{name}.txt"

        output.write_text(
            "\n".join(ids) + "\n",
            encoding="utf-8"
        )

        print(f"{name}: {len(ids)}개")

    print("데이터 분리 완료!")


if __name__ == "__main__":
    main()