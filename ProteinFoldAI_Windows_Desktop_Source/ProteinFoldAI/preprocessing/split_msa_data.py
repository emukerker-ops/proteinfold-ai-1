
from pathlib import Path
import random

import numpy as np
from Bio.Align import PairwiseAligner

from training.msa_dataset import MSAStructureDataset


ROOT = Path(__file__).resolve().parents[1]
SPLIT_DIR = ROOT / "data" / "splits"

SEED = 42
IDENTITY_THRESHOLD = 0.40
COVERAGE_THRESHOLD = 0.80

RATIOS = {
    "train": 0.80,
    "val": 0.10,
    "test": 0.10
}


class UnionFind:
    def __init__(self, size):
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, x):
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, a, b):
        ra = self.find(a)
        rb = self.find(b)

        if ra == rb:
            return

        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra

        self.parent[rb] = ra

        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def load_sequences(dataset):
    ids = []
    sequences = []

    for pdb_id, structure_path, msa_path in dataset.samples:
        with np.load(
            structure_path,
            allow_pickle=False
        ) as data:
            sequence = str(data["sequence"].item()).upper()

        ids.append(pdb_id.upper())
        sequences.append(sequence)

    return ids, sequences


def create_aligner():
    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 2
    aligner.mismatch_score = -1
    aligner.open_gap_score = -5
    aligner.extend_gap_score = -0.5
    return aligner


def calculate_identity_and_coverage(seq1, seq2, aligner):
    alignment = aligner.align(seq1, seq2)[0]
    indices = alignment.indices

    valid = (
        (indices[0] >= 0) &
        (indices[1] >= 0)
    )

    aligned_count = int(valid.sum())

    if aligned_count == 0:
        return 0.0, 0.0

    identical = 0

    for i, j in zip(
        indices[0][valid],
        indices[1][valid]
    ):
        if seq1[i] == seq2[j]:
            identical += 1

    identity = identical / aligned_count

    coverage = aligned_count / min(
        len(seq1),
        len(seq2)
    )

    return identity, coverage


def make_clusters(sequences):
    count = len(sequences)
    union_find = UnionFind(count)
    aligner = create_aligner()

    print(f"유사 서열 비교 시작: {count}개 단백질")

    comparisons = 0

    for i in range(count):
        for j in range(i + 1, count):
            identity, coverage = calculate_identity_and_coverage(
                sequences[i],
                sequences[j],
                aligner
            )

            comparisons += 1

            if (
                identity >= IDENTITY_THRESHOLD
                and coverage >= COVERAGE_THRESHOLD
            ):
                union_find.union(i, j)

        if (i + 1) % 20 == 0:
            print(f"비교 진행: {i + 1}/{count}")

    clusters = {}

    for i in range(count):
        root = union_find.find(i)
        clusters.setdefault(root, []).append(i)

    result = list(clusters.values())
    result.sort(key=len, reverse=True)

    print("비교 쌍:", comparisons)
    print("유사도 기반 그룹:", len(result))

    return result


def assign_splits(ids, clusters):
    rng = random.Random(SEED)

    # 크기가 큰 그룹부터 배정
    clusters = list(clusters)
    rng.shuffle(clusters)
    clusters.sort(key=len, reverse=True)

    split_ids = {
        "train": [],
        "val": [],
        "test": []
    }

    targets = {
        name: len(ids) * ratio
        for name, ratio in RATIOS.items()
    }

    for cluster in clusters:
        # 목표 비율 대비 현재 할당량이 가장 낮은 그룹에 배정
        chosen = min(
            RATIOS,
            key=lambda name: (
                len(split_ids[name]) / max(targets[name], 1)
            )
        )

        split_ids[chosen].extend(
            ids[index]
            for index in cluster
        )

    for name in split_ids:
        split_ids[name].sort()

    return split_ids


def main():
    print("===== MSA 구조 데이터 분할 =====")

    dataset = MSAStructureDataset()

    ids, sequences = load_sequences(dataset)

    if len(ids) < 3:
        raise RuntimeError(
            "분할하려면 최소 3개의 유효한 단백질이 필요합니다."
        )

    clusters = make_clusters(sequences)

    if len(clusters) < 3:
        raise RuntimeError(
            "유사 서열 그룹이 3개 미만입니다. "
            "더 다양한 단백질 구조 데이터를 추가해야 합니다."
        )

    split_ids = assign_splits(ids, clusters)

    for name, values in split_ids.items():
        if not values:
            raise RuntimeError(
                f"{name} 데이터가 비어 있습니다."
            )

    # 분할 간 중복 검사
    train_set = set(split_ids["train"])
    val_set = set(split_ids["val"])
    test_set = set(split_ids["test"])

    if train_set & val_set:
        raise RuntimeError("Train/Val 중복이 발견됐습니다.")

    if train_set & test_set:
        raise RuntimeError("Train/Test 중복이 발견됐습니다.")

    if val_set & test_set:
        raise RuntimeError("Val/Test 중복이 발견됐습니다.")

    all_split_ids = train_set | val_set | test_set

    if all_split_ids != set(ids):
        raise RuntimeError("분할 과정에서 ID가 누락됐습니다.")

    SPLIT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    for name, values in split_ids.items():
        output = SPLIT_DIR / f"{name}.txt"

        output.write_text(
            "\n".join(values) + "\n",
            encoding="utf-8"
        )

        print(
            f"{name}: {len(values)}개 -> {output}"
        )

    print("\n===== 분할 완료 =====")
    print("전체 단백질:", len(ids))
    print("유사 서열 그룹:", len(clusters))
    print("분할 간 ID 중복: 없음")


if __name__ == "__main__":
    main()
