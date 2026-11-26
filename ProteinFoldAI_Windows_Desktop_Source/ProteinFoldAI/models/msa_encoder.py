
import torch
import torch.nn as nn

GAP_ID = 0
PAD_ID = 22
VOCAB_SIZE = 23


class MSAEncoder(nn.Module):
    def __init__(
        self,
        vocab_size=VOCAB_SIZE,
        embed_dim=128,
        num_heads=4,
        num_layers=2,
        max_length=128,
        dropout=0.1
    ):
        super().__init__()

        if embed_dim % num_heads != 0:
            raise ValueError("embed_dim은 num_heads로 나누어져야 합니다.")

        self.max_length = max_length
        self.embed_dim = embed_dim

        self.embedding = nn.Embedding(
            vocab_size,
            embed_dim,
            padding_idx=PAD_ID
        )

        self.position_embedding = nn.Embedding(
            max_length,
            embed_dim
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=dropout,
            batch_first=True,
            activation="gelu"
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

        self.layer_norm = nn.LayerNorm(embed_dim)

    def forward(self, msa):
        """
        입력:
            msa: (B, N, L)

            B = 배치 크기
            N = MSA 서열 개수
            L = 정렬 길이

        출력:
            (B, L, embed_dim)
        """

        if msa.ndim != 3:
            raise ValueError(
                "MSA 입력은 (B, N, L) 형태여야 합니다."
            )

        msa = msa.long()

        batch_size, num_sequences, length = msa.shape

        if length == 0:
            raise ValueError("MSA 길이는 1 이상이어야 합니다.")

        if length > self.max_length:
            raise ValueError(
                f"MSA 길이 {length}가 최대 길이 "
                f"{self.max_length}보다 깁니다."
            )

        if msa.min() < 0 or msa.max() >= VOCAB_SIZE:
            raise ValueError("MSA 토큰 번호가 유효 범위를 벗어났습니다.")

        # (B, N, L) -> (B*N, L)
        flat_msa = msa.reshape(
            batch_size * num_sequences,
            length
        )

        padding_mask = flat_msa.eq(PAD_ID)

        # 패딩만 있는 행에서 Transformer의 전체 마스킹을 방지
        empty_rows = padding_mask.all(dim=1)

        if empty_rows.any():
            padding_mask[empty_rows, 0] = False

        # 아미노산 임베딩
        x = self.embedding(flat_msa)

        # 위치 임베딩
        positions = torch.arange(
            length,
            device=msa.device
        )

        position_features = self.position_embedding(positions)

        x = x + position_features.unsqueeze(0)

        # 서열별 Transformer 인코딩
        x = self.transformer(
            x,
            src_key_padding_mask=padding_mask
        )

        x = self.layer_norm(x)

        # (B*N, L, D) -> (B, N, L, D)
        x = x.reshape(
            batch_size,
            num_sequences,
            length,
            self.embed_dim
        )

        # PAD만 제외하고 GAP은 유효한 정렬 정보로 취급
        valid_mask = msa.ne(PAD_ID).unsqueeze(-1)

        x = x * valid_mask

        # 여러 서열의 정보를 각 정렬 위치별로 평균
        denominator = valid_mask.sum(dim=1).clamp_min(1)

        output = x.sum(dim=1) / denominator

        return output

