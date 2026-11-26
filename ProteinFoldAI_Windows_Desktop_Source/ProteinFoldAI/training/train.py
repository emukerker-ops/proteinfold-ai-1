from pathlib import Path

import torch
from torch.utils.data import DataLoader, random_split

from training.dataset import ProteinDataset, collate_proteins
from training.losses import folding_loss
from models.protein_folding import ProteinFoldingModel


ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_DIR = ROOT / "checkpoints"
CHECKPOINT_DIR.mkdir(exist_ok=True)

DEVICE = torch.device("cpu")


def run_epoch(model, loader, optimizer=None):
    training = optimizer is not None

    if training:
        model.train()
    else:
        model.eval()

    total_loss = 0.0

    for batch in loader:
        tokens = batch["tokens"].to(DEVICE)
        coordinates = batch["coordinates"].to(DEVICE)
        residue_numbers = batch["residue_numbers"].to(DEVICE)
        mask = batch["mask"].to(DEVICE)

        if training:
            optimizer.zero_grad()

        with torch.set_grad_enabled(training):
            logits = model(
                tokens,
                residue_numbers,
                mask
            )

            loss, details = folding_loss(
                logits,
                coordinates,
                residue_numbers,
                mask
            )

            if training:
                loss.backward()

                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=1.0
                )

                optimizer.step()

        total_loss += loss.item()

    return total_loss / max(len(loader), 1)


def main():
    torch.manual_seed(42)

    dataset = ProteinDataset(max_length=128)

    if len(dataset) < 2:
        raise ValueError(
            "학습과 검증을 위해 최소 2개의 단백질 데이터가 필요합니다."
        )

    train_size = max(1, int(len(dataset) * 0.8))
    val_size = len(dataset) - train_size

    if val_size == 0:
        train_size -= 1
        val_size = 1

    train_dataset, val_dataset = random_split(
        dataset,
        [train_size, val_size],
        generator=torch.Generator().manual_seed(42)
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=1,
        shuffle=True,
        collate_fn=collate_proteins
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=1,
        shuffle=False,
        collate_fn=collate_proteins
    )

    model = ProteinFoldingModel().to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.0003,
        weight_decay=0.01
    )

    epochs = 30
    best_val_loss = float("inf")

    print("ProteinFoldAI 학습 시작")
    print("학습 데이터:", len(train_dataset))
    print("검증 데이터:", len(val_dataset))

    for epoch in range(epochs):
        train_loss = run_epoch(
            model,
            train_loader,
            optimizer
        )

        val_loss = run_epoch(
            model,
            val_loader
        )

        print(
            f"Epoch [{epoch + 1}/{epochs}] "
            f"Train Loss: {train_loss:.4f} "
            f"Validation Loss: {val_loss:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "epoch": epoch + 1,
                    "val_loss": val_loss
                },
                CHECKPOINT_DIR / "best_model.pt"
            )

    print("학습 완료!")
    print("최고 검증 손실:", best_val_loss)


if __name__ == "__main__":
    main()