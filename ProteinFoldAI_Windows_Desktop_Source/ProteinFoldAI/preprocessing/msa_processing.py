
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

# MMseqs2에서 추출한 MSA 파일 폴더
INPUT_DIR = ROOT / "data" / "msa" / "uniprot_db" / "sprot_msa_files"

# 변환된 MSA 저장 폴더
OUTPUT_DIR = ROOT / "data" / "processed" / "msa"

# 아미노산 20종
AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"

# 토큰 번호
GAP_ID = 0
AA_TO_ID = {aa: i + 1 for i, aa in enumerate(AMINO_ACIDS)}
X_ID = 21
PAD_ID = 22
VOCAB_SIZE = 23

# 모델 입력 크기
MAX_SEQUENCES = 64
MAX_LENGTH = 128


def read_fasta(path):
    records = []
    name = None
    sequence = []

    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()

            if not line:
                continue

            if line.startswith(">"):
                if name is not None and sequence:
                    records.append((name, "".join(sequence)))

                name = line[1:].strip()
                sequence = []
            else:
                sequence.append(line)

    if name is not None and sequence:
        records.append((name, "".join(sequence)))

    return records


def normalize_sequence(sequence):
    result = []

    for char in sequence:
        # A3M 형식의 삽입 소문자는 제거
        if char.islower():
            continue

        char = char.upper()

        if char == ".":
            char = "-"

        if char == "-" or char in AA_TO_ID:
            result.append(char)
        else:
            result.append("X")

    return "".join(result)


def encode_msa(sequences):
    encoded = np.full(
        (MAX_SEQUENCES, MAX_LENGTH),
        PAD_ID,
        dtype=np.int64
    )

    selected = sequences[:MAX_SEQUENCES]

    for i, sequence in enumerate(selected):
        for j, amino_acid in enumerate(sequence[:MAX_LENGTH]):
            if amino_acid == "-":
                encoded[i, j] = GAP_ID
            elif amino_acid == "X":
                encoded[i, j] = X_ID
            else:
                encoded[i, j] = AA_TO_ID[amino_acid]

    return encoded


def process_all_msa():
    if not INPUT_DIR.exists():
        raise FileNotFoundError(
            f"MSA 폴더를 찾을 수 없습니다: {INPUT_DIR}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    files = [
        p for p in INPUT_DIR.rglob("*")
        if p.is_file() and p.suffix.lower() in {".fasta", ".fa", ".a3m"}
    ]

    if not files:
        raise FileNotFoundError("MSA FASTA 파일이 없습니다.")

    processed = 0

    for path in sorted(files):
        records = read_fasta(path)

        if not records:
            print(f"건너뜀: {path.name} (서열 없음)")
            continue

        query_id = records[0][0].split()[0]
        pdb_id = query_id.split("_")[0].upper()

        # 정렬된 서열 정규화
        sequences = [
            normalize_sequence(sequence)
            for _, sequence in records
        ]

        # 빈 서열 제거
        sequences = [s for s in sequences if s]

        if not sequences:
            continue

        # 모든 정렬 서열의 길이가 같은지 검사
        lengths = {len(s) for s in sequences}

        if len(lengths) != 1:
            print(f"건너뜀: {query_id} (정렬 길이가 서로 다름)")
            continue

        # 중복 서열 제거
        unique_sequences = list(dict.fromkeys(sequences))

        alignment_length = len(unique_sequences[0])

        msa = encode_msa(unique_sequences)

        # 첫 번째 서열은 검색 기준 단백질
        query_sequence = unique_sequences[0][:MAX_LENGTH].replace("-", "")

        output_path = OUTPUT_DIR / f"{pdb_id}.npz"

        np.savez_compressed(
            output_path,
            msa=msa,
            query_id=np.array(query_id),
            query_sequence=np.array(query_sequence),
            num_sequences=np.array(
                min(len(unique_sequences), MAX_SEQUENCES)
            ),
            alignment_length=np.array(
                min(alignment_length, MAX_LENGTH)
            )
        )

        print(
            f"완료: {pdb_id} | "
            f"서열 {min(len(unique_sequences), MAX_SEQUENCES)}개 | "
            f"정렬 길이 {min(alignment_length, MAX_LENGTH)}"
        )

        processed += 1

    print("\nMSA 변환 완료!")
    print(f"처리한 단백질: {processed}개")
    print(f"저장 위치: {OUTPUT_DIR}")


if __name__ == "__main__":
    process_all_msa()
