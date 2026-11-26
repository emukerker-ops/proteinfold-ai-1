
from pathlib import Path
import numpy as np

from Bio.PDB import MMCIFParser, is_aa
from Bio.SeqUtils import seq1


ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = ROOT / "data" / "raw" / "pdb"
OUTPUT_DIR = ROOT / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def extract_chain(cif_file):
    parser = MMCIFParser(QUIET=True)
    structure = parser.get_structure("protein", str(cif_file))

    model = structure[0]

    best_chain = None
    best_residues = []

    # C-alpha 좌표가 가장 많이 존재하는 chain 선택
    for chain in model:
        residues = []

        for residue in chain:
            if not is_aa(residue, standard=True):
                continue

            if not residue.has_id("CA"):
                continue

            residues.append(residue)

        if len(residues) > len(best_residues):
            best_chain = chain
            best_residues = residues

    if best_chain is None or len(best_residues) < 20:
        raise ValueError("유효한 단백질 chain을 찾지 못했습니다.")

    sequence = []
    coordinates = []
    residue_numbers = []

    for residue in best_residues:
        amino_acid = seq1(residue.resname)

        if len(amino_acid) != 1:
            continue

        ca = residue["CA"]

        sequence.append(amino_acid)
        coordinates.append(ca.coord)
        residue_numbers.append(residue.id[1])

    sequence = "".join(sequence)
    coordinates = np.asarray(coordinates, dtype=np.float32)
    residue_numbers = np.asarray(residue_numbers, dtype=np.int32)

    if len(sequence) != len(coordinates):
        raise ValueError("서열과 좌표의 길이가 다릅니다.")

    return sequence, coordinates, residue_numbers, best_chain.id


def process_file(cif_file):
    pdb_id = cif_file.stem.upper()

    sequence, coordinates, residue_numbers, chain_id = (
        extract_chain(cif_file)
    )

    output_file = OUTPUT_DIR / f"{pdb_id}.npz"

    np.savez_compressed(
        output_file,
        sequence=np.array(sequence),
        coordinates=coordinates,
        residue_numbers=residue_numbers,
        chain_id=np.array(chain_id),
        pdb_id=np.array(pdb_id),
    )

    print(f"[완료] {pdb_id}")
    print(f"  서열 길이: {len(sequence)}")
    print(f"  좌표 크기: {coordinates.shape}")
    print(f"  Chain: {chain_id}")


if __name__ == "__main__":
    cif_files = sorted(RAW_DIR.glob("*.cif"))

    if not cif_files:
        print("PDB 파일이 없습니다. 먼저 다운로드를 실행하세요.")
    else:
        success = 0

        for cif_file in cif_files:
            try:
                process_file(cif_file)
                success += 1

            except Exception as error:
                print(f"[실패] {cif_file.name}: {error}")

        print()
        print(f"전처리 성공: {success}/{len(cif_files)}")
        print(f"저장 위치: {OUTPUT_DIR}")
