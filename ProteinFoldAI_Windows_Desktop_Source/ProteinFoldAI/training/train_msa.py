
from pathlib import Path
import sys

# Ensure project-root packages are importable when this file is run directly.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
import csv
import random

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from training.msa_dataset import MSAStructureDataset
from training.losses import folding_loss
from models.protein_folding_msa import MSAProteinFoldingModel


ROOT = Path(__file__).resolve().parents[1]

SPLIT_DIR = ROOT / "data" / "splits"
CHECKPOINT_DIR = ROOT / "checkpoints"
RESULT_DIR = ROOT / "training" / "results"

DEVICE = torch.device("cpu")

SEED = 42
EPOCHS = 15
BATCH_SIZE = 1

LEARNING_RATE = 0.0002
WEIGHT_DECAY = 0.0001

EARLY_STOPPING_PATIENCE = 4


def set_seed():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(2)


def read_ids(name):
    path = SPLIT_DIR / f"{name}.txt"

    if not path.exists():
        raise FileNotFoundError(
            f"{path}가 없습니다. 먼저 split_msa_data를 실행하세요."
        )

    return {
        line.strip().upper()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }


def create_subsets(dataset):
    ids = [
        sample[0].upper()
        for sample in dataset.samples
    ]

    if len(ids) != len(set(ids)):
        raise RuntimeError("Dataset에 중복 ID가 있습니다.")

    train_ids = read_ids("train")
    val_ids = read_ids("val")
    test_ids = read_ids("test")

    if train_ids & val_ids:
        raise RuntimeError("Train/Val 데이터가 중복됩니다.")

    if train_ids & test_ids:
        raise RuntimeError("Train/Test 데이터가 중복됩니다.")

    if val_ids & test_ids:
        raise RuntimeError("Val/Test 데이터가 중복됩니다.")

    expected = train_ids | val_ids | test_ids

    if expected != set(ids):
        missing = set(ids) - expected
        unknown = expected - set(ids)

        raise RuntimeError(
            f"분할 파일과 Dataset이 일치하지 않습니다. "
            f"누락={sorted(missing)[:10]}, "
            f"미확인={sorted(unknown)[:10]}"
        )

    train_indices = [
        i for i, pdb_id in enumerate(ids)
        if pdb_id in train_ids
    ]

    val_indices = [
        i for i, pdb_id in enumerate(ids)
        if pdb_id in val_ids
    ]

    test_indices = [
        i for i, pdb_id in enumerate(ids)
        if pdb_id in test_ids
    ]

    if not train_indices or not val_indices or not test_indices:
        raise RuntimeError(
            "Train, Val, Test 각각에 데이터가 있어야 합니다."
        )

    return (
        Subset(dataset, train_indices),
        Subset(dataset, val_indices),
        Subset(dataset, test_indices)
    )


def run_epoch(model, loader, optimizer=None):
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    count = 0

    for batch in loader:
        msa = batch["msa"].to(DEVICE)
        coordinates = batch["coordinates"].to(DEVICE)
        residue_numbers = batch["residue_numbers"].to(DEVICE)
        mask = batch["mask"].to(DEVICE)

        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            logits = model(msa)

            loss, _ = folding_loss(
                logits,
                coordinates,
                residue_numbers,
                mask
            )

            if not torch.isfinite(loss):
                raise RuntimeError(
                    "Loss에서 NaN 또는 무한대가 발생했습니다."
                )

            if training:
                loss.backward()

                nn.utils.clip_grad_norm_(
                    model.parameters(),
                    max_norm=1.0
                )

                optimizer.step()

        total_loss += loss.detach().item()
        count += 1

    if count == 0:
        raise RuntimeError("비어 있는 DataLoader입니다.")

    return total_loss / count


def save_checkpoint(
    path,
    model,
    optimizer,
    epoch,
    train_loss,
    val_loss
):
    checkpoint = {
        "epoch": epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "train_loss": train_loss,
        "val_loss": val_loss,
        "model_config": {
            "embed_dim": 128,
            "num_heads": 4,
            "num_layers": 2,
            "pair_dim": 256,
            "num_bins": 36,
            "max_length": 128
        }
    }

    torch.save(checkpoint, path)


def main():
    set_seed()

    CHECKPOINT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("===== ProteinFoldAI 실전 학습 =====")
    print("장치:", DEVICE)
    print("최대 Epoch:", EPOCHS)

    dataset = MSAStructureDataset()

    train_dataset, val_dataset, test_dataset = (
        create_subsets(dataset)
    )

    print("\n===== 데이터 분할 =====")
    print("전체:", len(dataset))
    print("Train:", len(train_dataset))
    print("Validation:", len(val_dataset))
    print("Test:", len(test_dataset))
    print("Test 데이터는 학습 및 모델 선택에 사용하지 않습니다.")

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0
    )

    model = MSAProteinFoldingModel(
        embed_dim=128,
        num_heads=4,
        num_layers=2,
        pair_dim=256,
        num_bins=36,
        max_length=128
    ).to(DEVICE)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2
    )

    best_path = CHECKPOINT_DIR / "best_msa_model_final.pt"
    last_path = CHECKPOINT_DIR / "last_msa_model_final.pt"
    history_path = RESULT_DIR / "training_history_final.csv"

    best_val_loss = float("inf")
    patience_counter = 0
    history = []

    for epoch in range(1, EPOCHS + 1):
        train_loss = run_epoch(
            model,
            train_loader,
            optimizer
        )

        val_loss = run_epoch(
            model,
            val_loader
        )

        scheduler.step(val_loss)

        current_lr = optimizer.param_groups[0]["lr"]

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "learning_rate": current_lr
        })

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"Train: {train_loss:.4f} | "
            f"Val: {val_loss:.4f} | "
            f"LR: {current_lr:.7f}"
        )

        save_checkpoint(
            last_path,
            model,
            optimizer,
            epoch,
            train_loss,
            val_loss
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0

            save_checkpoint(
                best_path,
                model,
                optimizer,
                epoch,
                train_loss,
                val_loss
            )

            print("최고 검증 모델 저장!")

        else:
            patience_counter += 1
            print(
                f"개선 없음: {patience_counter}/"
                f"{EARLY_STOPPING_PATIENCE}"
            )

        with history_path.open(
            "w",
            newline="",
            encoding="utf-8-sig"
        ) as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "epoch",
                    "train_loss",
                    "val_loss",
                    "learning_rate"
                ]
            )

            writer.writeheader()
            writer.writerows(history)

        if patience_counter >= EARLY_STOPPING_PATIENCE:
            print("Early stopping 실행")
            break

    print("\n===== 학습 완료 =====")
    print("최고 Val Loss:", best_val_loss)
    print("최고 모델:", best_path)
    print("최종 모델:", last_path)
    print("학습 기록:", history_path)
    print("독립 Test 데이터는 별도 평가 스크립트로 평가합니다.")


if __name__ == "__main__":
    main()
