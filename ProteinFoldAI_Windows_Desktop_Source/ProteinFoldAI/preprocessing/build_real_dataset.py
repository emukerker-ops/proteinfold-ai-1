
from pathlib import Path
from urllib.request import Request, urlopen
import gzip
import random
import re
import time

import numpy as np
from Bio.PDB import MMCIFParser
from Bio.PDB.Polypeptide import is_aa
from Bio.SeqUtils import seq1


ROOT = Path(__file__).resolve().parents[1]

RAW_DIR = ROOT / "data" / "raw" / "pdb"
PROCESSED_DIR = ROOT / "data" / "processed"
MSA_DIR = ROOT / "data" / "msa"

SEQRES_PATH = ROOT / "data" / "raw" / "pdb_seqres.txt.gz"

SEQRES_URL = (
    "https://files.rcsb.org/pub/pdb/"
    "derived_data/pdb_seqres.txt.gz"
)

PDB_URL = "https://files.rcsb.org/download/{}.cif"

TARGET_NEW_PROTEINS = 100
MIN_LENGTH = 40
MAX_LENGTH = 128

AMINO_ACIDS = set("ACDEFGHIKLMNPQRSTVWY")
RANDOM_SEED = 2026


def download_file(url, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)

    temporary = destination.with_suffix(
        destination.suffix + ".part"
    )

    request = Request(
        url,
        headers={"User-Agent": "ProteinFoldAI/1.0"}
    )

    with urlopen(request, timeout=120) as response:
        with temporary.open("wb") as output:
            while True:
                chunk = response.read(1024 * 1024)

                if not chunk:
                    break

                output.write(chunk)

    temporary.replace(destination)


def get_candidate_ids():
    if not SEQRES_PATH.exists():
        print("PDB 서열 목록 다운로드 중...")
        download_file(SEQRES_URL, SEQRES_PATH)

    candidates = set()
    header = None
    sequence_parts = []

    def save_record(record_header, parts):
        if not record_header:
            return

        if "mol:protein" not in record_header.lower():
            return

        token = record_header[1:].split()[0]

        match = re.match(
            r"^([A-Za-z0-9]{4})_",
            token
        )

        if not match:
            return

        pdb_id = match.group(1).upper()
        sequence = "".join(parts).upper()

        if not MIN_LENGTH <= len(sequence) <= MAX_LENGTH:
            return

        if not set(sequence).issubset(AMINO_ACIDS):
            return

        candidates.add(pdb_id)

    print("PDB 단백질 서열 목록 분석 중...")

    with gzip.open(
        SEQRES_PATH,
        "rt",
        encoding="utf-8",
        errors="ignore"
    ) as handle:

        for line in handle:
            line = line.strip()

            if not line:
                continue

            if line.startswith(">"):
                save_record(header, sequence_parts)
                header = line
                sequence_parts = []
            else:
                sequence_parts.append(line)

        save_record(header, sequence_parts)

    return sorted(candidates)


def extract_best_chain(cif_path, pdb_id):
    parser = MMCIFParser(QUIET=True)

    structure = parser.get_structure(
        pdb_id,
        str(cif_path)
    )

    model = next(structure.get_models())

    candidates = []

    for chain in model:
        sequence = []
        coordinates = []
        residue_numbers = []

        for residue in chain:
            if not is_aa(residue, standard=True):
                continue

            if "CA" not in residue:
                continue

            amino_acid = seq1(residue.resname)

            if amino_acid not in AMINO_ACIDS:
                continue

            sequence.append(amino_acid)

            coordinates.append(
                residue["CA"].coord
            )

            residue_numbers.append(
                residue.id[1]
            )

        length = len(sequence)

        if MIN_LENGTH <= length <= MAX_LENGTH:
            candidates.append(
                (
                    length,
                    chain.id,
                    "".join(sequence),
                    np.asarray(coordinates, dtype=np.float32),
                    np.asarray(residue_numbers, dtype=np.int64)
                )
            )

    if not candidates:
        return None

    candidates.sort(
        key=lambda item: item[0],
        reverse=True
    )

    return candidates[0]


def save_structure(pdb_id, result):
    length, chain_id, sequence, coordinates, residue_numbers = result

    output_path = PROCESSED_DIR / f"{pdb_id}.npz"

    np.savez_compressed(
        output_path,
        sequence=np.array(sequence),
        coordinates=coordinates,
        residue_numbers=residue_numbers,
        chain_id=np.array(chain_id),
        pdb_id=np.array(pdb_id)
    )

    return length


def write_training_fasta():
    MSA_DIR.mkdir(parents=True, exist_ok=True)

    output_path = MSA_DIR / "training_queries.fasta"

    records = []

    for path in sorted(PROCESSED_DIR.glob("*.npz")):
        try:
            with np.load(path, allow_pickle=False) as data:
                sequence = str(data["sequence"].item())
                pdb_id = str(data["pdb_id"].item())

            if (
                MIN_LENGTH <= len(sequence) <= MAX_LENGTH
                and set(sequence).issubset(AMINO_ACIDS)
            ):
                records.append((pdb_id, sequence))

        except Exception as error:
            print(f"서열 파일 제외: {path.name}: {error}")

    with output_path.open("w", encoding="utf-8") as output:
        for pdb_id, sequence in records:
            output.write(f">{pdb_id}\n{sequence}\n")

    return output_path, len(records)


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    print("===== 실전 PDB 데이터 구축 =====")

    candidates = get_candidate_ids()

    existing = {
        path.stem.upper()
        for path in PROCESSED_DIR.glob("*.npz")
    }

    candidates = [
        pdb_id for pdb_id in candidates
        if pdb_id not in existing
    ]

    random.Random(RANDOM_SEED).shuffle(candidates)

    print("다운로드 후보:", len(candidates))
    print("추가 목표:", TARGET_NEW_PROTEINS)

    parser_failures = 0
    added = 0

    for pdb_id in candidates:
        if added >= TARGET_NEW_PROTEINS:
            break

        cif_path = RAW_DIR / f"{pdb_id}.cif"

        try:
            if not cif_path.exists():
                download_file(
                    PDB_URL.format(pdb_id.lower()),
                    cif_path
                )

                time.sleep(0.4)

            result = extract_best_chain(
                cif_path,
                pdb_id
            )

            if result is None:
                continue

            length = save_structure(
                pdb_id,
                result
            )

            added += 1

            print(
                f"[{added}/{TARGET_NEW_PROTEINS}] "
                f"{pdb_id} | {length} residues"
            )

        except Exception as error:
            parser_failures += 1
            print(f"제외: {pdb_id} | {error}")

            continue

    fasta_path, total = write_training_fasta()

    print("\n===== 데이터 구축 완료 =====")
    print("이번에 추가한 단백질:", added)
    print("파싱 실패:", parser_failures)
    print("전체 구조 데이터:", total)
    print("검색용 FASTA:", fasta_path)


if __name__ == "__main__":
    main()
