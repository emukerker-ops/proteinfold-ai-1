
import torch

from training.losses import folding_loss


def main():
    batch_size = 1
    length = 10

    logits = torch.randn(
        batch_size,
        length,
        length,
        36,
        requires_grad=True
    )

    coordinates = torch.randn(
        batch_size,
        length,
        3
    ) * 10

    residue_numbers = torch.arange(
        1,
        length + 1
    ).unsqueeze(0)

    mask = torch.ones(
        batch_size,
        length,
        dtype=torch.bool
    )

    loss, details = folding_loss(
        logits,
        coordinates,
        residue_numbers,
        mask
    )

    print("총 손실:", loss.item())
    print("거리 손실:", details["distance_loss"].item())
    print("결합 손실:", details["bond_loss"].item())

    loss.backward()

    print("역전파 테스트 성공!")
    print("손실 함수 정상 작동!")


if __name__ == "__main__":
    main()
