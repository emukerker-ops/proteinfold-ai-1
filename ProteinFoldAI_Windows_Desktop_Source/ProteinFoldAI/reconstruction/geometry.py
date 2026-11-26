import torch


def logits_to_distances(logits):
    """
    거리 구간별 확률을 이용해 예상 거리 계산
    """

    num_bins = logits.shape[-1]

    centers = torch.linspace(
        2.25,
        19.75,
        num_bins,
        device=logits.device
    )

    probabilities = torch.softmax(logits, dim=-1)

    distances = (
        probabilities * centers
    ).sum(dim=-1)

    # 거리 행렬 대칭화
    distances = (
        distances + distances.transpose(-1, -2)
    ) / 2

    distances = distances.clamp(min=0)

    distances.diagonal(dim1=-2, dim2=-1).zero_()

    return distances