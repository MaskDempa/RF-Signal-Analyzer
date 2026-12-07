
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rf_analyzer.ml.model import RFSignalCNN


DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "dataset_split.npz"
CONFIG_PATH = PROJECT_ROOT / "configs" / "training.json"

MODEL_PATH = PROJECT_ROOT / "models" / "qam_binary_best.pt"
HISTORY_PATH = PROJECT_ROOT / "logs" / "qam_binary_history.csv"
REPORT_PATH = PROJECT_ROOT / "logs" / "qam_binary_report.csv"
CONFUSION_PATH = PROJECT_ROOT / "logs" / "qam_binary_confusion.csv"
SNR_REPORT_PATH = PROJECT_ROOT / "logs" / "qam_binary_snr.csv"

CLASS_NAMES = ["QAM16", "QAM64"]
CLASS_IDS = [3, 4]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_binary_split(data, split_name):
    X = data[f"X_{split_name}"]
    y = data[f"y_{split_name}"]
    snr = data[f"snr_{split_name}"]

    mask = np.isin(y, CLASS_IDS)

    X = X[mask].astype(np.float32)
    y = y[mask].astype(np.int64)
    snr = snr[mask].astype(np.int64)

    # QAM16 -> 0, QAM64 -> 1
    y = np.where(y == 3, 0, 1).astype(np.int64)

    return X, y, snr


def create_loader(X, y, batch_size, shuffle, device):
    dataset = TensorDataset(
        torch.from_numpy(X),
        torch.from_numpy(y)
    )

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=(device.type == "cuda")
    )


def evaluate(model, loader, criterion, device):
    model.eval()

    total_loss = 0.0
    predictions = []
    targets = []

    with torch.no_grad():
        for X, y in loader:
            X = X.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            logits = model(X)
            loss = criterion(logits, y)

            total_loss += loss.item() * X.size(0)

            predictions.extend(
                logits.argmax(dim=1).cpu().numpy()
            )
            targets.extend(y.cpu().numpy())

    average_loss = total_loss / len(loader.dataset)
    accuracy = accuracy_score(targets, predictions)

    return average_loss, accuracy, np.array(targets), np.array(predictions)


def main():
    print("=== БИНАРНАЯ КЛАССИФИКАЦИЯ QAM16 / QAM64 ===")

    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        config = json.load(file)

    set_seed(config["random_seed"])

    device_name = config.get("device", "auto")

    if device_name == "auto":
        device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    else:
        device = torch.device(device_name)

    print(f"Устройство: {device}")

    if device.type == "cuda":
        print(f"Видеокарта: {torch.cuda.get_device_name(0)}")

    print("\nЗагрузка данных...")

    with np.load(DATASET_PATH, allow_pickle=False) as data:
        X_train, y_train, snr_train = load_binary_split(data, "train")
        X_val, y_val, snr_val = load_binary_split(data, "val")
        X_test, y_test, snr_test = load_binary_split(data, "test")

    for name, labels in [
        ("Train", y_train),
        ("Validation", y_val),
        ("Test", y_test)
    ]:
        print(
            f"{name}: всего {len(labels)}, "
            f"QAM16={np.sum(labels == 0)}, "
            f"QAM64={np.sum(labels == 1)}"
        )

    batch_size = config["batch_size"]

    train_loader = create_loader(
        X_train, y_train, batch_size, True, device
    )
    val_loader = create_loader(
        X_val, y_val, batch_size, False, device
    )
    test_loader = create_loader(
        X_test, y_test, batch_size, False, device
    )

    model = RFSignalCNN(num_classes=2).to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = Adam(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"]
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=config["scheduler_factor"],
        patience=config["scheduler_patience"],
        min_lr=config["min_learning_rate"]
    )

    epochs = config["epochs"]
    patience = config["patience"]
    gradient_clip = config["gradient_clip"]

    best_val_loss = float("inf")
    epochs_without_improvement = 0
    history = []

    print("\nНачало обучения...\n")

    for epoch in range(1, epochs + 1):
        model.train()

        train_loss = 0.0
        train_predictions = []
        train_targets = []

        for X, y in train_loader:
            X = X.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            logits = model(X)
            loss = criterion(logits, y)

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                gradient_clip
            )

            optimizer.step()

            train_loss += loss.item() * X.size(0)

            train_predictions.extend(
                logits.argmax(dim=1).detach().cpu().numpy()
            )
            train_targets.extend(y.cpu().numpy())

        train_loss /= len(train_loader.dataset)
        train_accuracy = accuracy_score(
            train_targets, train_predictions
        )

        val_loss, val_accuracy, _, _ = evaluate(
            model, val_loader, criterion, device
        )

        scheduler.step(val_loss)

        current_lr = optimizer.param_groups[0]["lr"]

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
            "learning_rate": current_lr
        })

        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"Train Loss: {train_loss:.4f} | "
            f"Train Acc: {train_accuracy * 100:.2f}% | "
            f"Val Loss: {val_loss:.4f} | "
            f"Val Acc: {val_accuracy * 100:.2f}% | "
            f"LR: {current_lr:.6f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_without_improvement = 0

            torch.save({
                "model_state_dict": model.state_dict(),
                "class_names": CLASS_NAMES,
                "num_classes": 2,
                "epoch": epoch,
                "val_loss": val_loss,
                "val_accuracy": val_accuracy
            }, MODEL_PATH)

            print("  -> Сохранена лучшая модель")
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= patience:
            print("\nРанняя остановка обучения.")
            break

    # Сохраняем историю обучения
    with open(HISTORY_PATH, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=history[0].keys()
        )
        writer.writeheader()
        writer.writerows(history)

    # Загружаем лучшую модель
    checkpoint = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=True
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    print("\n=== ОЦЕНКА НА ТЕСТОВОЙ ВЫБОРКЕ ===")
    print(f"Лучшая эпоха: {checkpoint['epoch']}")

    test_loss, test_accuracy, y_true, y_pred = evaluate(
        model, test_loader, criterion, device
    )

    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy * 100:.2f}%")

    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0
    )

    for class_name in CLASS_NAMES:
        metrics = report[class_name]
        print(
            f"{class_name}: "
            f"Precision={metrics['precision']:.4f}, "
            f"Recall={metrics['recall']:.4f}, "
            f"F1={metrics['f1-score']:.4f}"
        )

    with open(REPORT_PATH, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "class", "precision", "recall", "f1-score", "support"
            ]
        )
        writer.writeheader()

        for class_name in CLASS_NAMES:
            writer.writerow({
                "class": class_name,
                **report[class_name]
            })

    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])

    with open(CONFUSION_PATH, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["True / Predicted", "QAM16", "QAM64"])
        writer.writerow(["QAM16", *matrix[0]])
        writer.writerow(["QAM64", *matrix[1]])

    # Точность отдельно для каждого уровня SNR
    print("\n=== ТОЧНОСТЬ ПО УРОВНЯМ SNR ===")

    model.eval()
    snr_results = []

    X_tensor = torch.from_numpy(X_test)
    y_tensor = torch.from_numpy(y_test)

    with torch.no_grad():
        logits_parts = []

        for start in range(0, len(X_tensor), batch_size):
            X_batch = X_tensor[start:start + batch_size].to(device)
            logits_parts.append(
                model(X_batch).argmax(dim=1).cpu().numpy()
            )

    snr_predictions = np.concatenate(logits_parts)

    for snr_value in sorted(np.unique(snr_test)):
        mask = snr_test == snr_value

        accuracy = accuracy_score(
            y_test[mask],
            snr_predictions[mask]
        )

        qam16_mask = mask & (y_test == 0)
        qam64_mask = mask & (y_test == 1)

        qam16_accuracy = accuracy_score(
            y_test[qam16_mask],
            snr_predictions[qam16_mask]
        )

        qam64_accuracy = accuracy_score(
            y_test[qam64_mask],
            snr_predictions[qam64_mask]
        )

        print(
            f"SNR {snr_value:>3} dB | "
            f"Общая: {accuracy * 100:6.2f}% | "
            f"QAM16: {qam16_accuracy * 100:6.2f}% | "
            f"QAM64: {qam64_accuracy * 100:6.2f}%"
        )

        snr_results.append({
            "snr": int(snr_value),
            "accuracy": accuracy,
            "qam16_accuracy": qam16_accuracy,
            "qam64_accuracy": qam64_accuracy
        })

    with open(SNR_REPORT_PATH, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=snr_results[0].keys()
        )
        writer.writeheader()
        writer.writerows(snr_results)

    print("\n=== ЭКСПЕРИМЕНТ ЗАВЕРШЁН ===")
    print(f"Модель: {MODEL_PATH}")
    print(f"История: {HISTORY_PATH}")
    print(f"Отчёт: {REPORT_PATH}")
    print(f"Матрица ошибок: {CONFUSION_PATH}")
    print(f"Анализ SNR: {SNR_REPORT_PATH}")


if __name__ == "__main__":
    main()
