
import torch
import torch.nn as nn

from models.msa_encoder import MSAEncoder


class MSAProteinFoldingModel(nn.Module):
    """
    MSA 정보를 이용해 아미노산 쌍 사이의 거리를 예측하는 모델.

    입력:
        msa: (B, N, L)

    출력:
        logits: (B, L, L, num_bins)
    """

    def __init__(
        self,
        embed_dim=128,
        num_heads=4,
        num_layers=2,
        pair_dim=256,
        num_bins=36,
        max_length=128
    ):
        super().__init__()

        self.num_bins = num_bins
        self.max_length = max_length

        # MSA 특징 추출
        self.msa_encoder = MSAEncoder(
            embed_dim=embed_dim,
            num_heads=num_heads,
            num_layers=num_layers,
            max_length=max_length
        )

        # 상대적인 아미노산 위치 정보
        self.relative_position_embedding = nn.Embedding(
            33,
            32
        )

        # 아미노산 쌍의 특징을 거리 예측 특징으로 변환
        pair_input_dim = embed_dim * 3 + 32

        self.pair_network = nn.Sequential(
            nn.Linear(pair_input_dim, pair_dim),
            nn.GELU(),
            nn.LayerNorm(pair_dim),

            nn.Linear(pair_dim, pair_dim),
            nn.GELU(),

            nn.Linear(pair_dim, num_bins)
        )

    def forward(self, msa):
        if msa.ndim != 3:
            raise ValueError(
                "입력은 (B, N, L) 형태여야 합니다."
            )

        batch_size, num_sequences, length = msa.shape

        if length > self.max_length:
            raise ValueError(
                f"입력 길이가 최대 길이 {self.max_length}를 초과했습니다."
            )

        # (B, N, L) -> (B, L, D)
        features = self.msa_encoder(msa)

        # 각 아미노산 위치의 특징을 쌍으로 확장
        left = features.unsqueeze(2).expand(
            -1, -1, length, -1
        )

        right = features.unsqueeze(1).expand(
            -1, length, -1, -1
        )

        # 대칭적인 쌍 특징
        pair_sum = left + right
        pair_difference = torch.abs(left - right)
        pair_product = left * right

        # 아미노산 사이의 상대적 위치
        positions = torch.arange(
            length,
            device=msa.device
        )

        relative_distance = torch.abs(
            positions.unsqueeze(0) -
            positions.unsqueeze(1)
        )

        relative_distance = relative_distance.clamp(
            max=32
        )

        relative_features = (
            self.relative_position_embedding(
                relative_distance
            )
        )

        relative_features = relative_features.unsqueeze(0).expand(
            batch_size, -1, -1, -1
        )

        # 모든 특징 결합
        pair_features = torch.cat(
            [
                pair_sum,
                pair_difference,
                pair_product,
                relative_features
            ],
            dim=-1
        )

        # 거리 예측
        logits = self.pair_network(pair_features)

        # 거리 행렬의 대칭성 보장
        logits = 0.5 * (
            logits + logits.transpose(1, 2)
        )

        return logits
