import torch
import torch.nn as nn

from models.sequence_encoder import SequenceEncoder
from models.pair_encoder import PairEncoder


class ProteinFoldingModel(nn.Module):
    def __init__(
        self,
        embed_dim=128,
        pair_dim=128,
        num_bins=36,
        max_length=128
    ):
        super().__init__()

        self.sequence_encoder = SequenceEncoder(
            embed_dim=embed_dim,
            max_length=max_length
        )

        self.pair_encoder = PairEncoder(
            sequence_dim=embed_dim,
            pair_dim=pair_dim
        )

        self.distance_head = nn.Sequential(
            nn.Linear(pair_dim, 128),
            nn.GELU(),
            nn.Linear(128, num_bins)
        )

    def forward(
        self,
        tokens,
        residue_numbers,
        mask
    ):
        # 1. 서열 정보 학습
        sequence_features = self.sequence_encoder(
            tokens,
            mask
        )

        # 2. 아미노산 쌍의 관계 계산
        pair_features = self.pair_encoder(
            sequence_features,
            residue_numbers
        )

        # 3. 거리 분포 예측
        logits = self.distance_head(pair_features)

        # 두 아미노산을 바꾸어도 거리는 같도록 대칭화
        logits = 0.5 * (
            logits + logits.transpose(1, 2)
        )

        return logits