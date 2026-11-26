
import torch
import torch.nn.functional as F


NUM_BINS = 36

MIN_DISTANCE = 2.0
MAX_DISTANCE = 20.0

BIN_EDGES = torch.linspace(
    MIN_DISTANCE,
    MAX_DISTANCE,
    NUM_BINS + 1
)

BIN_CENTERS = (
    BIN_EDGES[:-1] + BIN_EDGES[1:]
) / 2


def folding_loss(
    logits,
    coordinates,
    residue_numbers,
    mask
):
    device = logits.device

    edges = BIN_EDGES.to(device)
    centers = BIN_CENTERS.to(device)

    batch_size, length, _ = coordinates.shape

    # 1. 실제 C-alpha 원자 사이의 거리
    distances = torch.cdist(
        coordinates,
        coordinates
    )

    # 2. 실제 거리를 36개 구간으로 변환
    targets = torch.bucketize(
        distances.contiguous(),
        edges[1:-1]
    )

    # 20 Å를 초과하는 거리는 마지막 구간으로 제한
    targets = targets.clamp(
        min=0,
        max=NUM_BINS - 1
    )

    # 3. 실제 잔기 위치만 학습에 사용
    valid = (
        mask.unsqueeze(2)
        & mask.unsqueeze(1)
    )

    # 같은 잔기 또는 인접 잔기는 장거리 손실에서 제외
    sequence_separation = torch.abs(
        residue_numbers.unsqueeze(2)
        - residue_numbers.unsqueeze(1)
    )

    indices = torch.arange(
        length,
        device=device
    )

    upper_triangle = (
        indices.unsqueeze(0)
        < indices.unsqueeze(1)
    )

    long_range_mask = (
        valid
        & upper_triangle.unsqueeze(0)
        & (sequence_separation >= 3)
    )

    # 4. 거리 분류 손실
    ce = F.cross_entropy(
        logits.reshape(-1, NUM_BINS),
        targets.reshape(-1),
        reduction="none"
    ).reshape(
        batch_size,
        length,
        length
    )

    if long_range_mask.any():
        distance_loss = ce[long_range_mask].mean()
    else:
        distance_loss = logits.sum() * 0.0

    # 5. 인접 잔기의 C-alpha 간격
    probabilities = torch.softmax(
        logits,
        dim=-1
    )

    predicted_distances = (
        probabilities * centers
    ).sum(dim=-1)

    adjacent_mask = (
        valid
        & upper_triangle.unsqueeze(0)
        & (sequence_separation == 1)
    )

    if adjacent_mask.any():
        bond_loss = (
            predicted_distances[adjacent_mask] - 3.8
        ).abs().mean()
    else:
        bond_loss = logits.sum() * 0.0

    # 6. 최종 손실
    total_loss = (
        distance_loss
        + 0.2 * bond_loss
    )

    return total_loss, {
        "distance_loss": distance_loss.detach(),
        "bond_loss": bond_loss.detach()
    }
