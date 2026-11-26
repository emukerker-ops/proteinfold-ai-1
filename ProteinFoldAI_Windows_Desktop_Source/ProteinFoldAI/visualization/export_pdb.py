from pathlib import Path
import numpy as np


AA3 = {
    "A": "ALA", "C": "CYS", "D": "ASP",
    "E": "GLU", "F": "PHE", "G": "GLY",
    "H": "HIS", "I": "ILE", "K": "LYS",
    "L": "LEU", "M": "MET", "N": "ASN",
    "P": "PRO", "Q": "GLN", "R": "ARG",
    "S": "SER", "T": "THR", "V": "VAL",
    "W": "TRP", "Y": "TYR"
}


def export_pdb(sequence, coordinates, output_path):
    coordinates = np.asarray(coordinates)

    if len(sequence) != len(coordinates):
        raise ValueError("서열 길이와 좌표 개수가 다릅니다.")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="ascii") as file:
        for i, (aa, xyz) in enumerate(
            zip(sequence, coordinates), start=1
        ):
            residue = AA3.get(aa, "UNK")
            x, y, z = xyz

            line = (
                f"ATOM   {i:4d}  CA  {residue:3s} A{i:4d}    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}"
                f"{1.00:6.2f}{50.00:6.2f}           C\n"
            )

            file.write(line)

        file.write("TER\nEND\n")

    print(f"PDB 저장 완료: {output_path}")