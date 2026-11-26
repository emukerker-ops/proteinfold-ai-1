from pathlib import Path
import csv
import argparse
import numpy as np
from Bio.Align import PairwiseAligner

ROOT = Path(__file__).resolve().parents[1]
PREDICTION_DIR = ROOT / "predictions"
STRUCTURE_DIR = ROOT / "data" / "processed"
MSA_DIR = STRUCTURE_DIR / "msa"
SPLIT_FILE = ROOT / "data" / "splits" / "test.txt"
RESULT_DIR = ROOT / "evaluation" / "results"
REPORT_PATH = RESULT_DIR / "independent_test_results_final.csv"


def read_string(value):
    value = np.asarray(value)
    if value.ndim == 0:
        value = value.item()
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def aligner():
    a = PairwiseAligner()
    a.mode = "global"
    a.match_score = 3
    a.mismatch_score = -2
    a.open_gap_score = -8
    a.extend_gap_score = -0.5
    return a


def kabsch_rmsd(predicted, reference):
    p = np.asarray(predicted, dtype=np.float64)
    q = np.asarray(reference, dtype=np.float64)
    if p.shape != q.shape or p.ndim != 2 or p.shape[1] != 3 or len(p) < 3:
        raise ValueError("RMSD 좌표 크기 또는 잔기 수가 올바르지 않습니다.")
    pc, qc = p.mean(axis=0), q.mean(axis=0)
    x, y = p - pc, q - qc
    u, _, vt = np.linalg.svd(x.T @ y)
    rotation = u @ vt
    if np.linalg.det(rotation) < 0:
        u[:, -1] *= -1
        rotation = u @ vt
    aligned = x @ rotation + qc
    return float(np.sqrt(np.mean(np.sum((aligned - q) ** 2, axis=1))))


def distance_mae(p, q):
    pd = np.linalg.norm(p[:, None, :] - p[None, :, :], axis=-1)
    qd = np.linalg.norm(q[:, None, :] - q[None, :, :], axis=-1)
    upper = np.triu_indices(len(p), k=1)
    return float(np.mean(np.abs(pd[upper] - qd[upper])))


def evaluate_one(pdb_id, align, refined=False):
    if refined:
        pred_path = PREDICTION_DIR / "refined" / f"{pdb_id}_refined.npy"
    else:
        pred_path = PREDICTION_DIR / f"{pdb_id}_msa_coordinates.npy"
    structure_path = STRUCTURE_DIR / f"{pdb_id}.npz"
    msa_path = MSA_DIR / f"{pdb_id}.npz"
    for path in (pred_path, structure_path, msa_path):
        if not path.exists():
            raise FileNotFoundError(f"필요한 파일 없음: {path}")

    predicted = np.load(pred_path, allow_pickle=False).astype(np.float64)
    with np.load(structure_path, allow_pickle=False) as d:
        ref_seq = read_string(d["sequence"]).upper()
        ref_coords = np.asarray(d["coordinates"], dtype=np.float64)
    with np.load(msa_path, allow_pickle=False) as d:
        query_seq = read_string(d["query_sequence"]).upper()

    if len(predicted) != len(query_seq):
        raise ValueError("예측 좌표와 MSA 기준 서열 길이가 다릅니다.")

    alignment = align.align(query_seq, ref_seq)[0]
    qi, ri = alignment.indices
    q_to_r = {}
    for q, r in zip(qi, ri):
        if q >= 0 and r >= 0:
            q_to_r[int(q)] = int(r)

    pairs = [(q, r) for q, r in q_to_r.items()
             if query_seq[q] == ref_seq[r]]
    if len(pairs) < 3:
        raise ValueError("구조 서열과 일치하는 대응 잔기가 3개 미만입니다.")
    qidx = np.array([x[0] for x in pairs], dtype=int)
    ridx = np.array([x[1] for x in pairs], dtype=int)
    if len(pairs) / max(1, len(query_seq)) < 0.70:
        raise ValueError("서열 대응 범위가 70% 미만입니다.")

    p = predicted[qidx]
    q = ref_coords[ridx]
    rmsd = kabsch_rmsd(p, q)
    mae = distance_mae(p, q)
    pb = np.linalg.norm(np.diff(p, axis=0), axis=1)
    qb = np.linalg.norm(np.diff(q, axis=0), axis=1)
    return {
        "pdb_id": pdb_id,
        "aligned_residues": len(pairs),
        "query_length": len(query_seq),
        "sequence_coverage": len(pairs) / max(1, len(query_seq)),
        "rmsd_angstrom": rmsd,
        "distance_mae_angstrom": mae,
        "predicted_ca_bond_mean": float(pb.mean()),
        "reference_ca_bond_mean": float(qb.mean())
    }


def main():
    parser = argparse.ArgumentParser(description="독립 Test 데이터 구조 평가")
    parser.add_argument("--refined", action="store_true", help="predictions/refined 의 별도 보정 좌표를 평가")
    args = parser.parse_args()
    refined = args.refined
    report_path = RESULT_DIR / ("independent_test_results_refined.csv" if refined else "independent_test_results_final.csv")

    print("===== 독립 Test 데이터 평가 =====")
    print("평가 대상:", "좌표 보정 결과" if refined else "원본 예측 결과")
    if not SPLIT_FILE.exists():
        raise FileNotFoundError(f"Test 분할 파일이 없습니다: {SPLIT_FILE}")
    ids = sorted({x.strip().upper() for x in SPLIT_FILE.read_text(encoding="utf-8").splitlines() if x.strip()})
    if not ids:
        raise RuntimeError("Test 데이터 목록이 비어 있습니다.")
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    a = aligner()
    results = []
    for pdb_id in ids:
        try:
            row = evaluate_one(pdb_id, a, refined=refined)
            results.append(row)
            print(f"{pdb_id} | 정렬 잔기 {row['aligned_residues']} | RMSD {row['rmsd_angstrom']:.3f} Å | 거리 MAE {row['distance_mae_angstrom']:.3f} Å")
        except Exception as e:
            print(f"평가 제외: {pdb_id} | {e}")
    if not results:
        raise RuntimeError("독립 Test 데이터 평가에 성공한 단백질이 없습니다.")
    with report_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    print("\n===== 평가 요약 =====")
    print("성공한 Test 단백질:", len(results), "/", len(ids))
    print(f"평균 RMSD: {np.mean([r['rmsd_angstrom'] for r in results]):.3f} Å")
    print(f"평균 거리 MAE: {np.mean([r['distance_mae_angstrom'] for r in results]):.3f} Å")
    print("CSV 저장:", report_path)


if __name__ == "__main__":
    main()
