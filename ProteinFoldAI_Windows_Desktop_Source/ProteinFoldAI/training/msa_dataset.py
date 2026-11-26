
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from Bio.Align import PairwiseAligner


ROOT = Path(__file__).resolve().parents[1]

STRUCTURE_DIR = ROOT / "data" / "processed"
MSA_DIR = STRUCTURE_DIR / "msa"

MAX_LENGTH = 128
GAP_ID = 0
PAD_ID = 22


def read_string(value):
    value = np.asarray(value)

    if value.ndim == 0:
        value = value.item()

    if isinstance(value, bytes):
        return value.decode("utf-8")

    return str(value)


def create_aligner():
    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 3
    aligner.mismatch_score = -2
    aligner.open_gap_score = -8
    aligner.extend_gap_score = -0.5
    return aligner


class MSAStructureDataset(Dataset):

    def __init__(
        self,
        structure_dir=STRUCTURE_DIR,
        msa_dir=MSA_DIR,
        max_length=MAX_LENGTH
    ):
        self.structure_dir = Path(structure_dir)
        self.msa_dir = Path(msa_dir)
        self.max_length = max_length

        self.samples = []
        self.cache = []

        if not self.structure_dir.exists():
            raise FileNotFoundError(
                f"구조 데이터 폴더가 없습니다: {self.structure_dir}"
            )

        if not self.msa_dir.exists():
            raise FileNotFoundError(
                f"MSA 폴더가 없습니다: {self.msa_dir}"
            )

        aligner = create_aligner()

        structure_files = sorted(
            self.structure_dir.glob("*.npz")
        )

        for structure_path in structure_files:
            pdb_id = structure_path.stem.upper()
            msa_path = self.msa_dir / f"{pdb_id}.npz"

            if not msa_path.exists():
                continue

            try:
                sample = self.prepare_sample(
                    structure_path,
                    msa_path,
                    aligner
                )

                self.samples.append(
                    (pdb_id, structure_path, msa_path)
                )

                self.cache.append(sample)

                print(
                    f"사용 가능: {pdb_id} | "
                    f"유효 잔기 {int(sample['mask'].sum())}"
                )

            except Exception as error:
                print(
                    f"데이터 제외: {pdb_id} | {error}"
                )

        print(
            f"\n최종 사용 가능한 MSA-구조 데이터: "
            f"{len(self.samples)}개"
        )

        if not self.samples:
            raise RuntimeError(
                "사용 가능한 MSA-구조 데이터가 없습니다. "
                "MSA 파일과 PDB 구조 파일을 확인하세요."
            )

    def prepare_sample(
        self,
        structure_path,
        msa_path,
        aligner
    ):
        with np.load(
            structure_path,
            allow_pickle=False
        ) as structure:

            structure_sequence = read_string(
                structure["sequence"]
            ).upper()

            coordinates = np.asarray(
                structure["coordinates"],
                dtype=np.float32
            )

            residue_numbers = np.asarray(
                structure["residue_numbers"],
                dtype=np.int64
            )

        with np.load(
            msa_path,
            allow_pickle=False
        ) as msa_data:

            msa = np.asarray(
                msa_data["msa"],
                dtype=np.int64
            )

            query_sequence = read_string(
                msa_data["query_sequence"]
            ).upper()

        if msa.ndim != 2:
            raise ValueError("MSA는 2차원 배열이어야 합니다.")

        if msa.shape[1] > self.max_length:
            raise ValueError("MSA 길이가 최대 길이를 초과합니다.")

        if len(coordinates) != len(structure_sequence):
            raise ValueError(
                "구조 서열과 좌표 개수가 다릅니다."
            )

        if len(residue_numbers) != len(coordinates):
            raise ValueError(
                "잔기 번호와 좌표 개수가 다릅니다."
            )

        query_row = msa[0]

        query_columns = np.flatnonzero(
            (query_row != GAP_ID) &
            (query_row != PAD_ID)
        )

        if len(query_columns) != len(query_sequence):
            raise ValueError(
                "MSA 기준 서열과 정렬 위치가 일치하지 않습니다."
            )

        if not query_sequence or not structure_sequence:
            raise ValueError("빈 단백질 서열입니다.")

        # MSA 기준 서열과 실제 구조 서열을 정렬
        alignment = aligner.align(
            query_sequence,
            structure_sequence
        )[0]

        indices = alignment.indices

        query_to_structure = {}
        aligned_pairs = 0
        identical_pairs = 0

        for query_index, structure_index in zip(
            indices[0],
            indices[1]
        ):
            if query_index < 0 or structure_index < 0:
                continue

            aligned_pairs += 1

            if (
                query_sequence[query_index]
                == structure_sequence[structure_index]
            ):
                identical_pairs += 1

            query_to_structure[int(query_index)] = int(
                structure_index
            )

        if aligned_pairs == 0:
            raise ValueError("서열 정렬 결과가 없습니다.")

        coverage = (
            len(query_to_structure) / len(query_sequence)
        )

        identity = (
            identical_pairs / aligned_pairs
        )

        # 잘못 대응된 구조 데이터는 학습에서 제외
        if coverage < 0.70:
            raise ValueError(
                f"서열 대응 범위 부족: {coverage:.2f}"
            )

        if identity < 0.70:
            raise ValueError(
                f"서열 일치율 부족: {identity:.2f}"
            )

        length = msa.shape[1]

        aligned_coordinates = np.zeros(
            (length, 3),
            dtype=np.float32
        )

        aligned_residue_numbers = np.zeros(
            length,
            dtype=np.int64
        )

        mask = np.zeros(
            length,
            dtype=np.bool_
        )

        # MSA 열을 실제 3D 좌표에 대응
        for query_index, msa_column in enumerate(query_columns):
            structure_index = query_to_structure.get(
                query_index
            )

            if structure_index is None:
                continue

            if msa_column >= length:
                continue

            aligned_coordinates[msa_column] = (
                coordinates[structure_index]
            )

            aligned_residue_numbers[msa_column] = (
                residue_numbers[structure_index]
            )

            mask[msa_column] = True

        if int(mask.sum()) < 3:
            raise ValueError("유효한 구조 잔기가 너무 적습니다.")

        return {
            "msa": torch.tensor(
                msa,
                dtype=torch.long
            ),
            "coordinates": torch.tensor(
                aligned_coordinates,
                dtype=torch.float32
            ),
            "residue_numbers": torch.tensor(
                aligned_residue_numbers,
                dtype=torch.long
            ),
            "mask": torch.tensor(
                mask,
                dtype=torch.bool
            )
        }

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.cache[index]

        return {
            "msa": sample["msa"].clone(),
            "coordinates": sample["coordinates"].clone(),
            "residue_numbers": sample["residue_numbers"].clone(),
            "mask": sample["mask"].clone(),
            "pdb_id": self.samples[index][0]
        }
