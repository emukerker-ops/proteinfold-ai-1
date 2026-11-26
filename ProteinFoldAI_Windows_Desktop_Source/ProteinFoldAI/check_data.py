
from pathlib import Path
import numpy as np

DATA_DIR = Path("data/processed")

files = sorted(DATA_DIR.glob("*.npz"))

print("발견한 데이터:", len(files))
print("-" * 40)

for file in files:
    with np.load(file, allow_pickle=False) as data:
        sequence = str(data["sequence"].item())
        coordinates = data["coordinates"]
        residue_numbers = data["residue_numbers"]

        print("PDB:", file.stem)
        print("Sequence:", sequence[:30], "...")
        print("Length:", len(sequence))
        print("Coordinates:", coordinates.shape)
        print("Residue numbers:", residue_numbers.shape)
        print("유한한 좌표:", np.isfinite(coordinates).all())
        print("-" * 40)

print("데이터 검사 완료!")
