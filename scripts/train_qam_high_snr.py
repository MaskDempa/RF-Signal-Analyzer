
import sys
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import TensorDataset, DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rf_analyzer.ml.model import RFSignalCNN
from rf_analyzer.ml.data_loader import create_data_loaders


CONFIG_PATH = PROJECT_ROOT / "configs" / "training.json"
DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "dataset_split.npz"

MODEL_PATH = PROJECT_ROOT / "models" / "qam_high_snr_best.pt"
LOG_PATH = PROJECT_ROOT / "logs" / "qam_high_snr_history.csv"


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for signals, labels in loader:
        signals = signals.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(signals)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)

        total_loss += loss.item() * batch_size
        total_correct += (
            outputs.argmax(dim=1) == labels
        ).sum().item()

        total_samples += batch_size

    return (
        total_loss / total_samples,
        total_correct / total_samples
    )


def evaluate(model, loader, criterion, device):
    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    with torch.no_grad():
        for signals, labels in loader:
            signals = signals.to(device)
            labels = labels.to(device)

            outputs = model(signals)
            loss = criterion(outputs, labels)

            predictions = outputs.argmax(dim=1)

            total_loss += loss.item() * labels.size(0)
            total_correct += (
                predictions == labels
            ).sum().item()

            total_samples += labels.size(0)

    return (
        total_loss / total_samples,
        total_correct / total_samples
    )


def evaluate_qam_high_snr(
    model,
    loader,
    device,
    class_names
):
    model.eval()

    qam16_id = class_names.index("QAM16")
    qam64_id = class_names.index("QAM64")

    confusion = np.zeros(
        (2, len(class_names)),
        dtype=np.int64
    )

    with torch.no_grad():
        for signals, labels in loader:
            signals = signals.to(device)

            predictions = model(signals).argmax(dim=1)
            predictions = predictions.cpu().numpy()

            labels = labels.numpy()

            for row, class_id in enumerate(
                [qam16_id, qam64_id]
            ):
                mask = labels == class_id

                if mask.any():
                    confusion[row] += np.bincount(
                        predictions[mask],
                        minlength=len(class_names)
                    )

    accuracies = []

    for row in range(2):
        total = confusion[row].sum()

        accuracy = (
            confusion[row, [qam16_id, qam64_id][row]] / total
            if total > 0 else 0.0
        )

        accuracies.append(accuracy)

    return confusion, accuracies


def main():
    print("=== ОБУЧЕНИЕ С ДИАГНОСТИКОЙ QAM ПРИ SNR +18 dB ===")

    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        config = json.load(file)

    set_seed(config["random_seed"])

    device = torch.device(
        "cuda" if (
            config.get("device", "auto") == "auto"
            and torch.cuda.is_available()
        ) else "cpu"
    )

    if config.get("device") == "cpu":
        device = torch.device("cpu")

    print(f"Устройство: {device}")

    train_loader, val_loader, _, class_names = create_data_loaders(
        batch_size=config["batch_size"],
        num_workers=config["num_workers"]
    )

    with np.load(DATASET_PATH, allow_pickle=False) as data:
        X_val = data["X_val"]
        y_val = data["y_val"]
        snr_val = data["snr_val"]

    # Отбираем только QAM16 и QAM64 при SNR +18 dB
    qam_ids = [
        class_names.index("QAM16"),
        class_names.index("QAM64")
    ]

    mask = (
        (snr_val == 18)
        & np.isin(y_val, qam_ids)
    )

    X_qam = torch.from_numpy(X_val[mask]).float()
    y_qam = torch.from_numpy(y_val[mask]).long()

    qam_dataset = TensorDataset(X_qam, y_qam)

    qam_loader = DataLoader(
        qam_dataset,
        batch_size=256,
        shuffle=False,
        num_workers=0
    )

    print(f"Сигналов QAM при +18 dB: {len(qam_dataset)}")

    model = RFSignalCNN(
        num_classes=len(class_names)
    ).to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"]
    )

    best_val_loss = float("inf")
    patience_counter = 0
    patience = config["patience"]

    history = []

    for epoch in range(1, config["epochs"] + 1):
        train_loss, train_accuracy = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device
        )

        val_loss, val_accuracy = evaluate(
            model,
            val_loader,
            criterion,
            device
        )

        confusion, qam_accuracy = evaluate_qam_high_snr(
            model,
            qam_loader,
            device,
            class_names
        )

        qam16_accuracy = qam_accuracy[0]
        qam64_accuracy = qam_accuracy[1]

        print(f"\n{'=' * 45}")
        print(f"Эпоха {epoch}/{config['epochs']}")
        print(f"Train loss: {train_loss:.4f}")
        print(f"Val loss: {val_loss:.4f}")
        print(f"Val accuracy: {val_accuracy * 100:.2f}%")

        print("\nQAM16 при +18 dB:")
        print(f"Точность: {qam16_accuracy * 100:.2f}%")

        for class_id, class_name in enumerate(class_names):
            count = confusion[0, class_id]
            percentage = count / confusion[0].sum() * 100

            print(
                f"  {class_name:8} "
                f"{count:4} ({percentage:5.1f}%)"
            )

        print("\nQAM64 при +18 dB:")
        print(f"Точность: {qam64_accuracy * 100:.2f}%")

        for class_id, class_name in enumerate(class_names):
            count = confusion[1, class_id]
            percentage = count / confusion[1].sum() * 100

            print(
                f"  {class_name:8} "
                f"{count:4} ({percentage:5.1f}%)"
            )

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
            "qam16_accuracy_snr18": qam16_accuracy,
            "qam64_accuracy_snr18": qam64_accuracy
        })

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "class_names": class_names,
                    "num_classes": len(class_names),
                    "epoch": epoch,
                    "val_loss": val_loss,
                    "val_accuracy": val_accuracy
                },
                MODEL_PATH
            )

            print("\nСохранена лучшая диагностическая модель.")

        else:
            patience_counter += 1

            print(
                f"\nБез улучшения: {patience_counter}/{patience}"
            )

        if patience_counter >= patience:
            print("\nСработала ранняя остановка.")
            break

    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

    import csv

    with open(
        LOG_PATH,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=list(history[0].keys())
        )

        writer.writeheader()
        writer.writerows(history)

    print("\n=== ДИАГНОСТИКА ЗАВЕРШЕНА ===")
    print(f"Модель: {MODEL_PATH}")
    print(f"История: {LOG_PATH}")


if __name__ == "__main__":
    main()
