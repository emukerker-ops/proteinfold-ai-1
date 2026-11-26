"""Audit C-alpha coordinate geometry for original and refined predictions."""
from pathlib import Path
import csv
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PREDICTION_DIR = ROOT / "predictions"
REFINED_DIR = PREDICTION_DIR / "refined"
CUSTOM_DIR = PREDICTION_DIR / "custom"
RESULT_DIR = ROOT / "evaluation" / "results"
REPORT_PATH = RESULT_DIR / "geometry_validation.csv"


def pdb_ca_count(pdb_path: Path) -> int:
    if not pdb_path.exists():
        return 0
    count = 0
    with pdb_path.open("r", encoding="ascii", errors="ignore") as handle:
        for line in handle:
            if line.startswith(("ATOM  ", "HETATM")) and line[12:16].strip() == "CA":
                count += 1
    return count


def summarize(path: Path, pdb_path: Path, pdb_id: str, source: str):
    xyz = np.asarray(np.load(path, allow_pickle=False), dtype=np.float64)
    row = {
        "pdb_id": pdb_id,
        "source": source,
        "residues": int(len(xyz)) if xyz.ndim else 0,
        "pdb_ca_atoms": pdb_ca_count(pdb_path),
        "valid_shape": bool(xyz.ndim == 2 and xyz.shape[1] == 3),
        "all_finite": bool(np.isfinite(xyz).all()),
        "ca_bond_mean_A": "",
        "ca_bond_std_A": "",
        "bonds_3.4_to_4.2_A_fraction": "",
        "bonds_outside_3.0_to_4.5_A": "",
        "nonlocal_clashes_below_2.5_A": "",
        "radius_of_gyration_A": "",
        "pdb_atom_count_matches": False,
    }
    if not row["valid_shape"] or not row["all_finite"] or len(xyz) < 2:
        return row

    bonds = np.linalg.norm(np.diff(xyz, axis=0), axis=1)
    pairwise = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=-1)
    i, j = np.triu_indices(len(xyz), k=3)
    rg = np.sqrt(np.mean(np.sum((xyz - xyz.mean(axis=0)) ** 2, axis=1)))

    row.update({
        "ca_bond_mean_A": round(float(bonds.mean()), 4),
        "ca_bond_std_A": round(float(bonds.std()), 4),
        "bonds_3.4_to_4.2_A_fraction": round(float(np.mean((bonds >= 3.4) & (bonds <= 4.2))), 4),
        "bonds_outside_3.0_to_4.5_A": int(np.sum((bonds < 3.0) | (bonds > 4.5))),
        "nonlocal_clashes_below_2.5_A": int(np.sum(pairwise[i, j] < 2.5)),
        "radius_of_gyration_A": round(float(rg), 4),
        "pdb_atom_count_matches": pdb_ca_count(pdb_path) == len(xyz),
    })
    return row


def main():
    print("===== C-alpha 구조 기하학 검사 =====")
    entries = []

    if PREDICTION_DIR.exists():
        for path in sorted(PREDICTION_DIR.glob("*_msa_coordinates.npy")):
            pdb_id = path.name.replace("_msa_coordinates.npy", "")
            pdb_path = PREDICTION_DIR / f"{pdb_id}_msa_predicted.pdb"
            entries.append((path, pdb_path, pdb_id, "original_test_or_batch"))

    if REFINED_DIR.exists():
        for path in sorted(REFINED_DIR.glob("*_refined.npy")):
            pdb_id = path.name.replace("_refined.npy", "")
            pdb_path = REFINED_DIR / f"{pdb_id}_refined.pdb"
            entries.append((path, pdb_path, pdb_id, "refined"))

    if CUSTOM_DIR.exists():
        for path in sorted(CUSTOM_DIR.glob("*_custom_coordinates.npy")):
            pdb_id = path.name.replace("_custom_coordinates.npy", "")
            pdb_path = CUSTOM_DIR / f"{pdb_id}_custom_predicted.pdb"
            entries.append((path, pdb_path, pdb_id, "custom"))

    if not entries:
        raise FileNotFoundError("검사할 예측 좌표가 없습니다. 먼저 구조 예측을 실행하세요.")

    rows = []
    for coord_path, pdb_path, pdb_id, source in entries:
        try:
            row = summarize(coord_path, pdb_path, pdb_id, source)
            rows.append(row)
            print(
                f"{pdb_id} [{source}] | 잔기 {row['residues']} | "
                f"CA 간격 평균 {row['ca_bond_mean_A']} Å | "
                f"3.4~4.2 Å 비율 {row['bonds_3.4_to_4.2_A_fraction']} | "
                f"PDB 일치 {row['pdb_atom_count_matches']}"
            )
        except Exception as exc:
            print(f"검사 실패: {pdb_id} | {exc}")

    if not rows:
        raise RuntimeError("검사에 성공한 좌표가 없습니다.")

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    with REPORT_PATH.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("\n검사한 구조:", len(rows))
    print("CSV 저장:", REPORT_PATH)
    print("주의: 이 보고서는 C-alpha 기하학 점검이며, 전체 원자 입체화학 검증은 아닙니다.")


if __name__ == "__main__":
    main()
