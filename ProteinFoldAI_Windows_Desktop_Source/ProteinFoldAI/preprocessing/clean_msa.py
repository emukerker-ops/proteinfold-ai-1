
from pathlib import Path

input_dir = Path("data/msa/local_db/msa_files")
output_file = Path("data/msa/local_db/cleaned_msa.fasta")

sequences = {}

for path in input_dir.rglob("*"):
    if not path.is_file():
        continue

    try:
        text = path.read_text(errors="ignore")
    except Exception:
        continue

    name = None
    sequence = ""

    for line in text.splitlines():
        line = line.strip()

        if not line:
            continue

        if line.startswith(">"):
            if name and sequence:
                sequences[name] = sequence

            name = line[1:].strip()
            sequence = ""
        else:
            sequence += line

    if name and sequence:
        sequences[name] = sequence

with output_file.open("w") as f:
    for name, sequence in sorted(sequences.items()):
        f.write(f">{name}\n{sequence}\n")

print("중복 제거 완료!")
print("고유 단백질 수:", len(sequences))
print("저장 위치:", output_file)
