
from pathlib import Path
import re
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

INPUT_DIR = ROOT / "data" / "msa" / "real" / "msa_files_training"
STRUCTURE_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "data" / "processed" / "msa"

AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"

GAP_ID = 0
AA_TO_ID = {aa: i + 1 for i, aa in enumerate(AMINO_ACIDS)}
X_ID = 21
PAD_ID = 22

MAX_SEQUENCES = 64
MAX_LENGTH = 128


def read_fasta(path):
    records = []
    header = None
    sequence = []

    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()

            if not line:
                continue

            if line.startswith(">"):
                if header is not None:
                    records.append((header, "".join(sequence)))

                header = line[1:].strip()
                sequence = []
            else:
                sequence.append(line)

    if header is not None:
        records.append((header, "".join(sequence)))

    return records


def normalize(sequence):
    sequence = sequence.upper().replace(".", "-")
    return "".join(
        aa if aa in AA_TO_ID or aa == "-" else "X"
        for aa in sequence
    )


def find_pdb_id(header):
    token = header.split()[0]

    match = re.search(r"[A-Za-z0-9]{4}", token)

    if not match:
        return None

    return match.group(0).upper()


def encode_msa(sequences, alignment_length):
    encoded = np.full(
        (MAX_SEQUENCES, MAX_LENGTH),
        PAD_ID,
        dtype=np.int64
    )

    for i, sequence in enumerate(sequences[:MAX_SEQUENCES]):
        for j, aa in enumerate(sequence[:alignment_length]):
            if aa == "-":
                encoded[i, j] = GAP_ID
            elif aa == "X":
                encoded[i, j] = X_ID
            else:
                encoded[i, j] = AA_TO_ID[aa]

    return encoded


def process():
    if not INPUT_DIR.exists():
        raise FileNotFoundError(
            f"MSA 폴더가 없습니다: {INPUT_DIR}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    files = sorted(INPUT_DIR.rglob("*.fasta"))

    if not files:
        raise RuntimeError("MSA FASTA 파일이 없습니다.")

    success = 0
    skipped = 0

    for path in files:
        try:
            records = read_fasta(path)

            if not records:
                skipped += 1
                continue

            # 첫 번째 서열이 검색 기준 서열
            pdb_id = find_pdb_id(records[0][0])

            if pdb_id is None:
                skipped += 1
                continue

            structure_path = STRUCTURE_DIR / f"{pdb_id}.npz"

            if not structure_path.exists():
                print(f"구조 없음: {pdb_id}")
                skipped += 1
                continue

            sequences = [
                normalize(seq)
                for _, seq in records
            ]

            if not sequences or not sequences[0]:
                skipped += 1
                continue

            widths = {len(seq) for seq in sequences}

            if len(widths) != 1:
                print(f"정렬 길이 불일치: {pdb_id}")
                skipped += 1
                continue

            # 기준 서열을 가장 먼저 유지하면서 중복 제거
            unique_sequences = []
            seen = set()

            for sequence in sequences:
                if sequence not in seen:
                    unique_sequences.append(sequence)
                    seen.add(sequence)

            query_sequence = unique_sequences[0].replace("-", "")

            if not 1 <= len(query_sequence) <= MAX_LENGTH:
                skipped += 1
                continue

            # 처음 128개 기준 잔기에 해당하는 정렬 열 선택
            query_columns = [
                i for i, aa in enumerate(unique_sequences[0])
                if aa != "-"
            ]

            if len(query_columns) < len(query_sequence):
                skipped += 1
                continue

            if len(query_columns) > MAX_LENGTH:
                alignment_length = query_columns[MAX_LENGTH - 1] + 1
            else:
                alignment_length = min(
                    len(unique_sequences[0]),
                    MAX_LENGTH
                )

            unique_sequences = [
                sequence[:alignment_length]
                for sequence in unique_sequences
            ]

            msa = encode_msa(
                unique_sequences,
                alignment_length
            )

            with np.load(
                structure_path,
                allow_pickle=False
            ) as structure:
                structure_sequence = str(
                    structure["sequence"].item()
                )

            # MSA 기준 서열과 구조 서열이 다른 경우
            # 다음 Dataset 단계에서 정렬하여 대응시킨다.
            output_path = OUTPUT_DIR / f"{pdb_id}.npz"

            np.savez_compressed(
                output_path,
                msa=msa,
                query_id=np.array(records[0][0]),
                query_sequence=np.array(query_sequence),
                num_sequences=np.array(
                    min(len(unique_sequences), MAX_SEQUENCES)
                ),
                alignment_length=np.array(alignment_length),
                structure_sequence=np.array(structure_sequence)
            )

            success += 1

            print(
                f"[{success}] {pdb_id} | "
                f"서열 {min(len(unique_sequences), MAX_SEQUENCES)}개 | "
                f"길이 {alignment_length}"
            )

        except Exception as error:
            print(f"오류: {path.name} | {error}")
            skipped += 1

    print("\n===== 대량 MSA 변환 완료 =====")
    print("성공:", success)
    print("건너뜀:", skipped)
    print("저장 위치:", OUTPUT_DIR)


if __name__ == "__main__":
    process()
