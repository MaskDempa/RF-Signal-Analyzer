
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rf_analyzer.ml.data_loader import create_data_loaders
from rf_analyzer.ml.model import RFSignalCNN


CONFIG_PATH = PROJECT_ROOT / "configs" / "training.json"
MODEL_DIR = PROJECT_ROOT / "models"
LOG_DIR = PROJECT_ROOT / "logs"

# CNN V3: отдельные файлы, V2 не перезаписывается
BEST_MODEL_PATH = MODEL_DIR / "best_model_v3.pt"
HISTORY_PATH = LOG_DIR / "training_history_v3.csv"

# Вес QAM16 увеличен относительно остальных классов
QAM16_WEIGHT = 1.5


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config():
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(
            f"Конфигурация не найдена: {CONFIG_PATH}"
        )

    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device,
    gradient_clip,
):
    model.train()

    total_loss = 0.0
    correct = 0
    total = 0

    for signals, labels in loader:
        signals = signals.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        outputs = model(signals)
        loss = criterion(outputs, labels)

        loss.backward()

        if gradient_clip > 0:
            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=gradient_clip,
            )

        optimizer.step()

        batch_size = labels.size(0)

        total_loss += loss.item() * batch_size

        predictions = outputs.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += batch_size

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    for signals, labels in loader:
        signals = signals.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        outputs = model(signals)
        loss = criterion(outputs, labels)

        batch_size = labels.size(0)

        total_loss += loss.item() * batch_size

        predictions = outputs.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += batch_size

    return total_loss / total, correct / total


def save_history(history):
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "epoch",
        "train_loss_weighted",
        "train_accuracy",
        "val_loss_unweighted",
        "val_accuracy",
        "learning_rate",
    ]

    with open(
        HISTORY_PATH,
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )
        writer.writeheader()
        writer.writerows(history)


def main():
    config = load_config()
    set_seed(config["random_seed"])

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    if config["device"] == "auto":
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    else:
        device = torch.device(config["device"])

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            "Выбрана CUDA, но она недоступна."
        )

    print("=== ОБУЧЕНИЕ RF SIGNAL ANALYZER V3 ===")
    print("Эксперимент: повышенный вес класса QAM16")
    print(f"Устройство: {device}")

    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # Загружаем только train и validation.
    # Test не используется при подборе модели.
    train_loader, val_loader, _, class_names = (
        create_data_loaders(
            batch_size=config["batch_size"],
            num_workers=config["num_workers"],
        )
    )

    if "QAM16" not in class_names:
        raise ValueError(
            f"Класс QAM16 не найден. Классы: {class_names}"
        )

    qam16_index = class_names.index("QAM16")

    # Веса по умолчанию равны 1.0
    class_weights = torch.ones(
        len(class_names),
        dtype=torch.float32,
        device=device,
    )

    # Повышаем значимость ошибок QAM16
    class_weights[qam16_index] = QAM16_WEIGHT

    # Создание модели
    model = RFSignalCNN(
        num_classes=len(class_names)
    ).to(device)

    # Взвешенная функция потерь для обучения
    train_criterion = nn.CrossEntropyLoss(
        weight=class_weights
    )

    # Обычная функция потерь для оценки.
    # Так результаты V3 можно честно сравнить с V2.
    eval_criterion = nn.CrossEntropyLoss()

    optimizer = Adam(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"],
    )

    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=config["scheduler_factor"],
        patience=config["scheduler_patience"],
        min_lr=config["min_learning_rate"],
    )

    epochs = config["epochs"]
    patience = config["patience"]
    gradient_clip = config["gradient_clip"]

    best_val_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0

    history = []

    print("\nНастройки эксперимента:")
    print(f"Максимум эпох: {epochs}")
    print(f"Batch size: {config['batch_size']}")
    print(f"Learning rate: {config['learning_rate']}")
    print(f"Gradient clipping: {gradient_clip}")
    print(f"Вес QAM16: {QAM16_WEIGHT}")

    print("\nВеса классов:")
    for name, weight in zip(
        class_names,
        class_weights.tolist(),
    ):
        print(f"{name:8s}: {weight:.2f}")

    print("\nНачинаем обучение...")

    for epoch in range(1, epochs + 1):

        train_loss, train_accuracy = train_one_epoch(
            model,
            train_loader,
            train_criterion,
            optimizer,
            device,
            gradient_clip,
        )

        # Validation оценивается без весов классов
        val_loss, val_accuracy = evaluate(
            model,
            val_loader,
            eval_criterion,
            device,
        )

        scheduler.step(val_loss)

        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"Эпоха {epoch:02d}/{epochs} | "
            f"Train Loss (weighted): {train_loss:.4f} | "
            f"Train Acc: {train_accuracy * 100:.2f}% | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_accuracy * 100:.2f}% | "
            f"LR: {current_lr:.6f}"
        )

        history.append({
            "epoch": epoch,
            "train_loss_weighted": train_loss,
            "train_accuracy": train_accuracy,
            "val_loss_unweighted": val_loss,
            "val_accuracy": val_accuracy,
            "learning_rate": current_lr,
        })

        # Сохраняем модель по обычной validation loss
        if val_loss < best_val_loss:

            best_val_loss = val_loss
            best_epoch = epoch
            epochs_without_improvement = 0

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "class_names": class_names,
                    "num_classes": len(class_names),
                    "epoch": epoch,
                    "val_loss": val_loss,
                    "val_accuracy": val_accuracy,
                    "experiment": "CNN V3 weighted QAM16",
                    "qam16_weight": QAM16_WEIGHT,
                    "class_weights": class_weights.cpu(),
                },
                BEST_MODEL_PATH,
            )

            print("  Лучшая модель V3 сохранена.")

        else:
            epochs_without_improvement += 1

        save_history(history)

        if epochs_without_improvement >= patience:
            print(
                "\nРанняя остановка: "
                "валидационная ошибка не улучшается."
            )
            break

    if not BEST_MODEL_PATH.exists():
        raise RuntimeError(
            "Лучшая модель не была сохранена."
        )

    checkpoint = torch.load(
        BEST_MODEL_PATH,
        map_location=device,
        weights_only=True,
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    print("\n=== ОБУЧЕНИЕ V3 ЗАВЕРШЕНО ===")
    print(f"Лучшая эпоха: {checkpoint['epoch']}")
    print(f"Лучшая Val Loss: {checkpoint['val_loss']:.4f}")
    print(
        f"Val Accuracy: "
        f"{checkpoint['val_accuracy'] * 100:.2f}%"
    )
    print(f"Вес QAM16: {QAM16_WEIGHT}")
    print(f"Модель: {BEST_MODEL_PATH}")
    print(f"История: {HISTORY_PATH}")


if __name__ == "__main__":
    main()
