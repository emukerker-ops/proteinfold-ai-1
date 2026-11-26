import torch
import torch.nn as nn

# 아미노산 20종 + 미지의 아미노산 X
AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_ID = {aa: i for i, aa in enumerate(AMINO_ACIDS)}
AA_TO_ID["X"] = 20

PAD_ID = 21
VOCAB_SIZE = 22


def encode_sequence(sequence):
    """아미노산 문자열을 정수 ID 텐서로 변환"""
    sequence = sequence.upper()
    ids = [AA_TO_ID.get(aa, AA_TO_ID["X"]) for aa in sequence]
    return torch.tensor(ids, dtype=torch.long)


class SequenceEncoder(nn.Module):
    def __init__(
        self,
        vocab_size=VOCAB_SIZE,
        embed_dim=128,
        max_length=256,
        num_heads=4,
        num_layers=3
    ):
        super().__init__()

        self.amino_embedding = nn.Embedding(
            vocab_size,
            embed_dim,
            padding_idx=PAD_ID
        )

        self.position_embedding = nn.Embedding(
            max_length,
            embed_dim
        )

        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=256,
            dropout=0.1,
            batch_first=True,
            activation="gelu"
        )

        self.transformer = nn.TransformerEncoder(
            layer,
            num_layers=num_layers
        )

        self.max_length = max_length

    def forward(self, tokens, mask):
        batch_size, length = tokens.shape

        if length > self.max_length:
            raise ValueError(
                f"서열 길이 {length}가 최대 길이 {self.max_length}를 초과했습니다."
            )

        positions = torch.arange(
            length,
            device=tokens.device
        ).unsqueeze(0).expand(batch_size, -1)

        x = (
            self.amino_embedding(tokens)
            + self.position_embedding(positions)
        )

        x = self.transformer(
            x,
            src_key_padding_mask=~mask
        )

        return x