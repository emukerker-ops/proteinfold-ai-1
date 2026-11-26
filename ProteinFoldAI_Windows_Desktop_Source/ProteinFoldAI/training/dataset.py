
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from models.sequence_encoder import encode_sequence, PAD_ID


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"


class ProteinDataset(Dataset):
    def __init__(
        self,
        data_dir=DATA_DIR,
        max_length=128,
        split_file=None
    ):
        self.data_dir = Path(data_dir)
        self.max_length = max_length

        if split_file is None:
            self.files = sorted(
                self.data_dir.glob("*.npz")
            )
        else:
            split_path = Path(split_file)

            if not split_path.is_absolute():
                split_path = ROOT / split_path

            if not split_path.exists():
                raise FileNotFoundError(
                    f"분리 파일을 찾을 수 없습니다: {split_path}"
                )

            ids = split_path.read_text(
                encoding="utf-8"
            ).splitlines()

            self.files = [
                self.data_dir / f"{pdb_id.strip()}.npz"
                for pdb_id in ids
                if pdb_id.strip()
            ]

            missing = [
                file.name for file in self.files
                if not file.exists()
            ]

            if missing:
                raise FileNotFoundError(
                    f"데이터 파일이 없습니다: {missing}"
                )

        if not self.files:
            raise ValueError(
                f"데이터셋이 비어 있습니다: {self.data_dir}"
            )

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        file_path = self.files[index]

        with np.load(file_path, allow_pickle=False) as data:
            sequence = str(data["sequence"].item())
            coordinates = data["coordinates"].astype(
                np.float32
            )
            residue_numbers = data["residue_numbers"].astype(
                np.int64
            )

        if not (
            len(sequence)
            == len(coordinates)
            == len(residue_numbers)
        ):
            raise ValueError(
                f"데이터 길이가 일치하지 않습니다: {file_path.name}"
            )

        length = min(
            len(sequence),
            self.max_length
        )

        if length < 3:
            raise ValueError(
                f"단백질 길이가 너무 짧습니다: {file_path.name}"
            )

        sequence = sequence[:length]
        coordinates = coordinates[:length]
        residue_numbers = residue_numbers[:length]

        return {
            "tokens": encode_sequence(sequence),

            "coordinates": torch.tensor(
                coordinates,
                dtype=torch.float32
            ),

            "residue_numbers": torch.tensor(
                residue_numbers,
                dtype=torch.long
            ),

            "pdb_id": file_path.stem
        }


def collate_proteins(batch):
    """길이가 다른 단백질들을 하나의 배치로 묶는 함수"""

    batch_size = len(batch)

    max_length = max(
        len(item["tokens"])
        for item in batch
    )

    tokens = torch.full(
        (batch_size, max_length),
        PAD_ID,
        dtype=torch.long
    )

    coordinates = torch.zeros(
        batch_size,
        max_length,
        3
    )

    residue_numbers = torch.zeros(
        batch_size,
        max_length,
        dtype=torch.long
    )

    mask = torch.zeros(
        batch_size,
        max_length,
        dtype=torch.bool
    )

    for i, item in enumerate(batch):
        length = len(item["tokens"])

        tokens[i, :length] = item["tokens"]

        coordinates[i, :length] = item["coordinates"]

        residue_numbers[i, :length] = (
            item["residue_numbers"]
        )

        mask[i, :length] = True

    return {
        "tokens": tokens,
        "coordinates": coordinates,
        "residue_numbers": residue_numbers,
        "mask": mask,
        "pdb_ids": [
            item["pdb_id"] for item in batch
        ]
    }
