import torch
import torch.nn as nn


class PairEncoder(nn.Module):
    def __init__(
        self,
        sequence_dim=128,
        pair_dim=128,
        relative_dim=16,
        max_relative=32
    ):
        super().__init__()

        self.max_relative = max_relative

        self.relative_embedding = nn.Embedding(
            max_relative + 1,
            relative_dim
        )

        input_dim = sequence_dim * 3 + relative_dim

        self.mlp = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.GELU(),
            nn.Linear(256, pair_dim),
            nn.GELU(),
            nn.Linear(pair_dim, pair_dim)
        )

    def forward(self, sequence_features, residue_numbers):
        # sequence_features: [B, N, C]
        hi = sequence_features.unsqueeze(2)
        hj = sequence_features.unsqueeze(1)

        # 두 아미노산의 공통 정보
        pair_sum = hi + hj

        # 두 아미노산 정보의 차이
        pair_difference = torch.abs(hi - hj)

        # 두 아미노산 정보의 곱
        pair_product = hi * hj

        # 원본 단백질에서 두 잔기 사이의 번호 차이
        relative = torch.abs(
            residue_numbers.unsqueeze(2)
            - residue_numbers.unsqueeze(1)
        )

        relative = relative.clamp(
            max=self.max_relative
        )

        relative_features = self.relative_embedding(
            relative
        )

        pair_features = torch.cat(
            [
                pair_sum,
                pair_difference,
                pair_product,
                relative_features
            ],
            dim=-1
        )

        return self.mlp(pair_features)