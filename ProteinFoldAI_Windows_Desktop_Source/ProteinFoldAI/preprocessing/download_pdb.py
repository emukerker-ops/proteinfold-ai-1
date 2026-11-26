
from pathlib import Path
from urllib.request import urlretrieve
import time

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw" / "pdb"

DATA_DIR.mkdir(parents=True, exist_ok=True)

PDB_IDS = [
    "1UBQ",
    "1CRN",
    "1VII",
    "1LYZ",
    "2GB1",
]

def download_pdb(pdb_id):
    pdb_id = pdb_id.upper()

    url = (
        f"https://files.rcsb.org/download/{pdb_id}.cif"
    )

    output = DATA_DIR / f"{pdb_id}.cif"

    if output.exists():
        print(f"[SKIP] {pdb_id}")
        return True

    try:
        urlretrieve(url, output)

        if output.stat().st_size == 0:
            output.unlink()
            raise ValueError("빈 파일")

        print(f"[OK] {pdb_id}")
        return True

    except Exception as error:
        if output.exists():
            output.unlink()

        print(f"[ERROR] {pdb_id}: {error}")
        return False


def main():
    success = 0

    for pdb_id in PDB_IDS:
        if download_pdb(pdb_id):
            success += 1

        time.sleep(0.2)

    print("\n다운로드 완료")
    print("성공:", success)
    print("전체:", len(PDB_IDS))


if __name__ == "__main__":
    main()
