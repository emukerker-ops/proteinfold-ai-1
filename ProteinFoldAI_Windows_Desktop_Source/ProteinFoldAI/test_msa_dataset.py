
import torch

from torch.utils.data import DataLoader

from training.msa_dataset import MSAStructureDataset
from models.protein_folding_msa import MSAProteinFoldingModel


def main():
    print("===== MSA 구조 데이터 테스트 =====")

    dataset = MSAStructureDataset()

    print("데이터 개수:", len(dataset))

    loader = DataLoader(
        dataset,
        batch_size=1,
        shuffle=False
    )

    batch = next(iter(loader))

    msa = batch["msa"]
    coordinates = batch["coordinates"]
    residue_numbers = batch["residue_numbers"]
    mask = batch["mask"]

    print("\n===== 데이터 확인 =====")
    print("단백질:", batch["pdb_id"][0])
    print("MSA:", tuple(msa.shape))
    print("좌표:", tuple(coordinates.shape))
    print("잔기 번호:", tuple(residue_numbers.shape))
    print("유효 잔기:", int(mask.sum().item()))

    model = MSAProteinFoldingModel()
    model.eval()

    with torch.no_grad():
        logits = model(msa)

    print("\n===== 모델 연결 테스트 =====")
    print("거리 예측:", tuple(logits.shape))
    print(
        "출력 유한성:",
        torch.isfinite(logits).all().item()
    )

    print(
        "MSA와 구조 데이터 연결 테스트 성공!"
    )


if __name__ == "__main__":
    main()
