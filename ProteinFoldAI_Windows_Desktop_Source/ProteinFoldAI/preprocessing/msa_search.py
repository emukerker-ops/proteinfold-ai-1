
from pathlib import Path
import json
import time
import requests
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

API = "https://search.mmseqs.com/api"
DATABASE = "uniclust30_2017_10_seed"

QUERY_FILE = ROOT / "data" / "msa" / "query.fasta"
RESULT_DIR = ROOT / "data" / "msa" / "search_results"


def load_query():
    # 실제 데이터가 있다면 1UBQ 서열을 우선 사용
    pdb_file = ROOT / "data" / "processed" / "1UBQ.npz"

    if pdb_file.exists():
        data = np.load(pdb_file, allow_pickle=True)
        sequence = str(data["sequence"].item())
        print("검색 서열: 1UBQ")
        return sequence

    if not QUERY_FILE.exists():
        raise FileNotFoundError(
            "data/msa/query.fasta 파일이 없습니다."
        )

    lines = QUERY_FILE.read_text(
        encoding="utf-8-sig"
    ).splitlines()

    sequence = "".join(
        line.strip()
        for line in lines
        if line.strip() and not line.startswith(">")
    ).upper()

    print("검색 서열: query.fasta")
    return sequence


def validate_sequence(sequence):
    allowed = set("ACDEFGHIKLMNPQRSTVWY")

    if not sequence:
        raise ValueError("단백질 서열이 비어 있습니다.")

    invalid = set(sequence) - allowed

    if invalid:
        raise ValueError(
            f"지원하지 않는 아미노산 문자: {invalid}"
        )

    if len(sequence) < 10:
        raise ValueError("검색 서열이 너무 짧습니다.")

    return sequence


def submit_search(sequence):
    fasta = f">ProteinFoldAI_query\n{sequence}\n"

    response = requests.post(
        f"{API}/ticket",
        data=[
            ("q", fasta),
            ("database[]", DATABASE),
            ("mode", "all"),
        ],
        timeout=60
    )

    response.raise_for_status()
    result = response.json()

    if "id" not in result:
        raise RuntimeError(
            f"검색 작업 번호를 받지 못했습니다: {result}"
        )

    return result["id"]


def wait_for_search(ticket):
    print("검색 작업 제출 완료:", ticket)

    for attempt in range(120):
        response = requests.get(
            f"{API}/ticket/{ticket}",
            timeout=30
        )

        response.raise_for_status()
        status_data = response.json()
        status = status_data.get("status", "UNKNOWN")

        print(
            f"\r검색 상태: {status} "
            f"({attempt + 1}/120)",
            end=""
        )

        if status == "COMPLETE":
            print()
            return

        if status == "ERROR":
            raise RuntimeError(
                f"검색 서버에서 오류가 발생했습니다: "
                f"{status_data}"
            )

        time.sleep(5)

    raise TimeoutError(
        "검색 시간이 너무 오래 걸립니다. "
        "나중에 다시 시도해 주세요."
    )


def download_result(ticket):
    response = requests.get(
        f"{API}/result/{ticket}/0",
        timeout=60
    )

    response.raise_for_status()
    return response.json()


def main():
    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    sequence = validate_sequence(load_query())

    print("서열 길이:", len(sequence))
    print("검색 데이터베이스:", DATABASE)

    ticket = submit_search(sequence)

    wait_for_search(ticket)

    result = download_result(ticket)

    output_file = (
        RESULT_DIR / "msa_search_result.json"
    )

    with open(
        output_file,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            result,
            file,
            indent=2,
            ensure_ascii=False
        )

    alignments = []

    for entry in result.get("results", []):
        alignments.extend(
            entry.get("alignments", [])
        )

    print("\n검색 완료!")
    print("정렬 결과 개수:", len(alignments))
    print("저장 위치:", output_file)

    if alignments:
        print("\n첫 번째 정렬 결과:")

        first = alignments[0]

        print("Query:", first.get("qAln", ""))
        print("Target:", first.get("dbAln", ""))
    else:
        print(
            "검색 결과가 없습니다. "
            "다른 데이터베이스나 서열을 확인해 주세요."
        )


if __name__ == "__main__":
    main()
