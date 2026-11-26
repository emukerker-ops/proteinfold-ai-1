"""Predict a structure from a user-supplied MSA NPZ, A3M, or aligned FASTA."""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from predict_msa import (  # noqa: E402
    load_model,
    logits_to_distances,
    distance_to_3d,
    save_pdb,
)

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_ID = {aa: i + 1 for i, aa in enumerate(AMINO_ACIDS)}
GAP_ID = 0
X_ID = 21
PAD_ID = 22
MAX_SEQUENCES = 64
MAX_LENGTH = 128
CUSTOM_DIR = ROOT / "predictions" / "custom"


def read_fasta_records(path: Path, is_a3m: bool):
    records = []
    header = None
    chunks = []

    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if header is not None:
                    records.append((header, "".join(chunks)))
                header = line[1:].strip() or f"sequence_{len(records) + 1}"
                chunks = []
            elif header is None:
                raise ValueError("FASTA/A3M 파일은 > 헤더로 시작해야 합니다.")
            else:
                chunks.append(line)

    if header is not None:
        records.append((header, "".join(chunks)))
    if not records:
        raise ValueError("입력 파일에서 서열을 찾지 못했습니다.")

    normalized = []
    for name, sequence in records:
        if is_a3m:
            # A3M 소문자는 삽입된 정렬 문자이므로 열 정렬에서 제외한다.
            sequence = re.sub(r"[a-z]", "", sequence)
        sequence = sequence.upper().replace(".", "-")
        sequence = "".join(
            aa if aa in AA_TO_ID or aa in "-X" else "X"
            for aa in sequence
        )
        if sequence:
            normalized.append((name, sequence))

    if not normalized:
        raise ValueError("정규화 후 유효한 서열이 없습니다.")

    # 첫 번째(query) 서열은 항상 유지하고, 완전히 같은 행은 제거한다.
    unique = [normalized[0]]
    seen = {normalized[0][1]}
    for record in normalized[1:]:
        if record[1] not in seen:
            unique.append(record)
            seen.add(record[1])

    widths = {len(seq) for _, seq in unique}
    if len(widths) != 1:
        raise ValueError(
            "입력 서열의 정렬 길이가 서로 다릅니다. "
            "A3M 또는 동일한 열 길이로 정렬된 FASTA를 사용하세요."
        )
    return unique


def trim_to_model_limit(sequences):
    query = sequences[0]
    query_columns = [i for i, aa in enumerate(query) if aa != "-"]
    if len(query_columns) < 3:
        raise ValueError("기준 서열에 아미노산이 3개 미만입니다.")
    if len(query_columns) > MAX_LENGTH:
        # 기준 서열의 처음 128개 잔기를 포함하는 마지막 정렬 열까지만 남김
        end = query_columns[MAX_LENGTH - 1] + 1
        sequences = [seq[:end] for seq in sequences]
    return sequences


def encode_sequences(sequences):
    sequences = trim_to_model_limit(sequences)
    alignment_length = len(sequences[0])
    if alignment_length > MAX_LENGTH:
        raise ValueError("정렬 길이가 모델 한도 128을 초과합니다.")

    msa = np.full((MAX_SEQUENCES, MAX_LENGTH), PAD_ID, dtype=np.int64)
    for row, sequence in enumerate(sequences[:MAX_SEQUENCES]):
        for col, aa in enumerate(sequence):
            if aa == "-":
                msa[row, col] = GAP_ID
            elif aa == "X":
                msa[row, col] = X_ID
            else:
                msa[row, col] = AA_TO_ID[aa]

    query_sequence = sequences[0].replace("-", "")
    if not 3 <= len(query_sequence) <= MAX_LENGTH:
        raise ValueError("기준 서열 길이는 3~128개 잔기여야 합니다.")
    return msa, query_sequence, len(sequences[:MAX_SEQUENCES])


def load_npz(path: Path):
    with np.load(path, allow_pickle=False) as data:
        required = {"msa", "query_sequence"}
        missing = required - set(data.files)
        if missing:
            raise ValueError(f"NPZ 필수 항목이 없습니다: {sorted(missing)}")
        msa = np.asarray(data["msa"], dtype=np.int64)
        query_value = np.asarray(data["query_sequence"]).item()
        query_id_value = (
            np.asarray(data["query_id"]).item()
            if "query_id" in data.files else path.stem
        )
        num_sequences_value = (
            int(np.asarray(data["num_sequences"]).item())
            if "num_sequences" in data.files else None
        )
        query_sequence = query_value.decode("utf-8") if isinstance(query_value, bytes) else str(query_value)
        query_id = query_id_value.decode("utf-8") if isinstance(query_id_value, bytes) else str(query_id_value)
        query_sequence = query_sequence.upper()

    if msa.ndim != 2 or msa.shape[0] < 1 or msa.shape[1] < 1:
        raise ValueError("NPZ의 msa 배열은 비어 있지 않은 2차원이어야 합니다.")
    if msa.min() < 0 or msa.max() > PAD_ID:
        raise ValueError("NPZ에 모델 어휘 범위(0~22)를 벗어난 토큰이 있습니다.")
    if len(query_sequence) > MAX_LENGTH:
        raise ValueError("기준 서열 길이가 128개를 초과합니다.")

    # 모델 한도 내에서 정렬 열을 자른 뒤 기준 서열과 다시 대조한다.
    msa = msa[:MAX_SEQUENCES, :MAX_LENGTH]
    columns = np.flatnonzero(
        (msa[0] != GAP_ID) & (msa[0] != PAD_ID)
    )
    if len(columns) != len(query_sequence):
        raise ValueError(
            "NPZ의 기준 서열과 MSA 첫 행이 일치하지 않거나, "
            "기준 서열 정렬 위치가 처음 128개 열을 벗어났습니다."
        )

    padded = np.full((MAX_SEQUENCES, MAX_LENGTH), PAD_ID, dtype=np.int64)
    padded[: msa.shape[0], : msa.shape[1]] = msa
    if num_sequences_value is None:
        actual_count = int(np.sum(np.any(padded != PAD_ID, axis=1)))
    else:
        actual_count = max(1, min(num_sequences_value, MAX_SEQUENCES, msa.shape[0]))
    return padded, query_sequence, query_id, actual_count


def load_input(path: Path):
    suffix = path.suffix.lower()
    if suffix == ".npz":
        return load_npz(path)
    if suffix not in {".a3m", ".fasta", ".fa", ".faa"}:
        raise ValueError("지원 형식은 .npz, .a3m, .fasta, .fa, .faa 입니다.")

    records = read_fasta_records(path, is_a3m=(suffix == ".a3m"))
    sequences = trim_to_model_limit([seq for _, seq in records])
    msa, query_sequence, count = encode_sequences(sequences)
    return msa, query_sequence, records[0][0], count


def main():
    parser = argparse.ArgumentParser(
        description="사용자 MSA 파일을 이용한 ProteinFoldAI 구조 예측"
    )
    parser.add_argument("--input", required=True, help="입력 NPZ/A3M/정렬 FASTA 파일")
    args = parser.parse_args()

    input_path = Path(args.input).expanduser().resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"입력 파일이 없습니다: {input_path}")

    torch.set_num_threads(2)
    msa, sequence, query_id, sequence_count = load_input(input_path)
    query_columns = np.flatnonzero(
        (msa[0] != GAP_ID) & (msa[0] != PAD_ID)
    )
    if len(query_columns) != len(sequence):
        raise ValueError("정렬 기준 서열과 추출된 잔기 위치가 일치하지 않습니다.")

    print("===== 사용자 MSA 구조 예측 =====")
    print("입력:", input_path)
    print("기준 서열:", query_id)
    print("MSA 서열 수:", sequence_count)
    print("기준 서열 길이:", len(sequence))
    if sequence_count == 1:
        print("주의: 단일 서열 입력입니다. 상동 서열의 공진화 정보는 사용되지 않습니다.")

    model = load_model()
    with torch.no_grad():
        logits = model(torch.from_numpy(msa).long().unsqueeze(0))

    full_distances = logits_to_distances(logits[0])
    residue_distances = full_distances[np.ix_(query_columns, query_columns)]
    coordinates = distance_to_3d(residue_distances)

    CUSTOM_DIR.mkdir(parents=True, exist_ok=True)
    safe_stem = re.sub(r"[^A-Za-z0-9_.-]+", "_", input_path.stem).strip("._")
    safe_stem = safe_stem or "custom_protein"
    pdb_path = CUSTOM_DIR / f"{safe_stem}_custom_predicted.pdb"
    coordinates_path = CUSTOM_DIR / f"{safe_stem}_custom_coordinates.npy"
    msa_path = CUSTOM_DIR / f"{safe_stem}_custom_msa.npz"

    save_pdb(sequence, coordinates, pdb_path)
    np.save(coordinates_path, coordinates)
    np.savez_compressed(
        msa_path,
        msa=msa,
        query_sequence=np.array(sequence),
        query_id=np.array(query_id),
        num_sequences=np.array(sequence_count),
    )

    print("좌표 크기:", coordinates.shape)
    print("PDB 저장:", pdb_path)
    print("좌표 저장:", coordinates_path)
    print("재현용 MSA 저장:", msa_path)
    print("===== 예측 완료 =====")


if __name__ == "__main__":
    main()
