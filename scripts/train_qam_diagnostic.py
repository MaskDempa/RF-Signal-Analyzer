
import sys
import json
import csv
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rf_analyzer.ml.model import RFSignalCNN
from rf_analyzer.ml.data_loader import create_data_loaders


CONFIG_PATH = PROJECT_ROOT / "configs" / "training.json"
MODEL_PATH = PROJECT_ROOT / "models" / "qam_diagnostic_best.pt"
LOG_PATH = PROJECT_ROOT / "logs" / "qam_diagnostic_history.csv"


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


def evaluate(model, loader, criterion, device, num_classes):
    model.eval()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    class_correct = np.zeros(num_classes, dtype=np.int64)
    class_total = np.zeros(num_classes, dtype=np.int64)

    # Распределение предсказаний для QAM16 и QAM64
    # Строки: настоящий класс
    # Столбцы: предсказанный класс
    qam_predictions = np.zeros(
        (2, num_classes),
        dtype=np.int64
    )

    with torch.no_grad():
        for signals, labels in loader:
            signals = signals.to(device)
            labels = labels.to(device)

            outputs = model(signals)
            loss = criterion(outputs, labels)

            predictions = outputs.argmax(dim=1)
            batch_size = labels.size(0)

            total_loss += loss.item() * batch_size
            total_correct += (
                predictions == labels
            ).sum().item()

            total_samples += batch_size

            for class_id in range(num_classes):
                mask = labels == class_id

                class_total[class_id] += mask.sum().item()

                class_correct[class_id] += (
                    (predictions == labels) & mask
                ).sum().item()

            # QAM16 имеет индекс 3, QAM64 — индекс 4
            for row, class_id in enumerate([3, 4]):
                mask = labels == class_id

                if mask.any():
                    counts = torch.bincount(
                        predictions[mask],
                        minlength=num_classes
                    )

                    qam_predictions[row] += (
                        counts.cpu().numpy()
                    )

    class_accuracy = {}

    for class_id in range(num_classes):
        if class_total[class_id] > 0:
            class_accuracy[class_id] = (
                class_correct[class_id] / class_total[class_id]
            )
        else:
            class_accuracy[class_id] = 0.0

    return (
        total_loss / total_samples,
        total_correct / total_samples,
        class_accuracy,
        qam_predictions
    )


def main():
    print("=== ДИАГНОСТИЧЕСКОЕ ОБУЧЕНИЕ QAM ===")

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

    print(f"Классы: {class_names}")

    qam16_id = class_names.index("QAM16")
    qam64_id = class_names.index("QAM64")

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

        (
            val_loss,
            val_accuracy,
            class_accuracy,
            qam_predictions
        ) = evaluate(
            model,
            val_loader,
            criterion,
            device,
            len(class_names)
        )

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "val_loss": val_loss,
            "val_accuracy": val_accuracy
        }

        for class_id, class_name in enumerate(class_names):
            row[f"{class_name}_accuracy"] = (
                class_accuracy[class_id]
            )

        history.append(row)

        print(
            f"\n{'=' * 45}"
            f"\nЭпоха {epoch}/{config['epochs']}"
            f"\nTrain loss: {train_loss:.4f}"
            f"\nTrain accuracy: {train_accuracy * 100:.2f}%"
            f"\nVal loss: {val_loss:.4f}"
            f"\nVal accuracy: {val_accuracy * 100:.2f}%"
        )

        print(
            f"\nQAM16 accuracy: "
            f"{class_accuracy[qam16_id] * 100:.2f}%"
        )

        print(
            f"QAM64 accuracy: "
            f"{class_accuracy[qam64_id] * 100:.2f}%"
        )

        print("\nРаспределение предсказаний QAM16:")

        total_qam16 = qam_predictions[0].sum()

        for class_id, class_name in enumerate(class_names):
            count = qam_predictions[0, class_id]
            percentage = count / total_qam16 * 100

            print(
                f"  {class_name:8} "
                f"{count:5} сигналов "
                f"({percentage:5.1f}%)"
            )

        print("\nРаспределение предсказаний QAM64:")

        total_qam64 = qam_predictions[1].sum()

        for class_id, class_name in enumerate(class_names):
            count = qam_predictions[1, class_id]
            percentage = count / total_qam64 * 100

            print(
                f"  {class_name:8} "
                f"{count:5} сигналов "
                f"({percentage:5.1f}%)"
            )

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
                f"\nБез улучшения: "
                f"{patience_counter}/{patience}"
            )

        if patience_counter >= patience:
            print("\nСработала ранняя остановка.")
            break

    LOG_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    fieldnames = list(history[0].keys())

    with open(
        LOG_PATH,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(history)

    print("\n=== ДИАГНОСТИЧЕСКОЕ ОБУЧЕНИЕ ЗАВЕРШЕНО ===")
    print(f"Лучшая модель: {MODEL_PATH}")
    print(f"История обучения: {LOG_PATH}")


if __name__ == "__main__":
    main()
