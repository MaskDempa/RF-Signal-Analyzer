
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rf_analyzer.ml.model import RFSignalCNN


DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "dataset_split.npz"
MODEL_PATH = PROJECT_ROOT / "models" / "best_model_v3.pt"
OUTPUT_DIR = PROJECT_ROOT / "logs" / "cnn_v3_evaluation"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BATCH_SIZE = 512


def main():
    print("=" * 65)
    print("CNN V3 — FULL TEST EVALUATION")
    print("=" * 65)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
    print(f"Устройство: {device}")

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Датасет не найден: {DATASET_PATH}"
        )

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Модель не найдена: {MODEL_PATH}"
        )

    # Загрузка тестовой выборки
    data = np.load(DATASET_PATH, allow_pickle=False)

    X_test = data["X_test"].astype(np.float32)
    y_test = data["y_test"].astype(np.int64)
    snr_test = data["snr_test"]

    class_names = data["class_names"].tolist()

    print(f"Тестовых сигналов: {len(X_test)}")
    print(f"Количество классов: {len(class_names)}")
    print(f"Классы: {class_names}")

    # Загрузка checkpoint V3
    checkpoint = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=True,
    )

    saved_classes = checkpoint["class_names"]

    if list(saved_classes) != list(class_names):
        raise ValueError(
            "Порядок классов в checkpoint и датасете не совпадает!"
        )

    num_classes = checkpoint["num_classes"]

    model = RFSignalCNN(num_classes=num_classes).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print("\nCheckpoint V3:")
    print(f"Эксперимент: {checkpoint['experiment']}")
    print(f"Эпоха: {checkpoint['epoch']}")
    print(f"Validation loss: {checkpoint['val_loss']:.4f}")
    print(
        f"Validation accuracy: "
        f"{checkpoint['val_accuracy'] * 100:.2f}%"
    )
    print(f"Вес QAM16: {checkpoint['qam16_weight']}")

    # Предсказание пакетами
    predictions = []
    probabilities = []

    print("\nВыполнение предсказаний...")

    with torch.inference_mode():
        for start in range(0, len(X_test), BATCH_SIZE):
            end = min(start + BATCH_SIZE, len(X_test))

            batch = torch.from_numpy(
                X_test[start:end]
            ).to(device)

            logits = model(batch)
            probs = torch.softmax(logits, dim=1)

            predictions.extend(
                torch.argmax(probs, dim=1).cpu().numpy()
            )

            probabilities.extend(
                probs.cpu().numpy()
            )

            if end % 5000 < BATCH_SIZE or end == len(X_test):
                print(f"Обработано: {end}/{len(X_test)}")

    predictions = np.asarray(predictions)
    probabilities = np.asarray(probabilities)

    # Общая точность
    accuracy = accuracy_score(y_test, predictions)

    print("\n" + "=" * 65)
    print("ОБЩИЙ РЕЗУЛЬТАТ")
    print("=" * 65)
    print(f"Test Accuracy: {accuracy * 100:.2f}%")

    # Classification report
    report = classification_report(
        y_test,
        predictions,
        labels=np.arange(len(class_names)),
        target_names=class_names,
        digits=4,
        zero_division=0,
    )

    print("\nМЕТРИКИ ПО КЛАССАМ")
    print(report)

    # Матрица ошибок
    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=np.arange(len(class_names)),
    )

    print("\nМАТРИЦА ОШИБОК")
    print("Строки — истинный класс, столбцы — предсказанный класс")
    print("\t" + "\t".join(class_names))

    for name, row in zip(class_names, matrix):
        print(name + "\t" + "\t".join(map(str, row)))

    # Accuracy по SNR
    print("\nACCURACY ПО УРОВНЯМ SNR")

    snr_rows = []

    for snr in sorted(np.unique(snr_test)):
        mask = np.isclose(snr_test, snr)

        snr_accuracy = accuracy_score(
            y_test[mask],
            predictions[mask],
        )

        print(
            f"SNR {snr:+3.0f} dB | "
            f"Accuracy: {snr_accuracy * 100:.2f}% | "
            f"Samples: {np.sum(mask)}"
        )

        snr_rows.append(
            (float(snr), snr_accuracy, int(np.sum(mask)))
        )

    # Сохранение результатов
    np.save(
        OUTPUT_DIR / "confusion_matrix.npy",
        matrix,
    )

    np.save(
        OUTPUT_DIR / "predictions.npy",
        predictions,
    )

    np.save(
        OUTPUT_DIR / "probabilities.npy",
        probabilities,
    )

    np.savetxt(
        OUTPUT_DIR / "confusion_matrix.csv",
        matrix,
        delimiter=",",
        fmt="%d",
    )

    with (OUTPUT_DIR / "classification_report.txt").open(
        "w",
        encoding="utf-8",
    ) as file:
        file.write(report)

    with (OUTPUT_DIR / "snr_accuracy.csv").open(
        "w",
        encoding="utf-8",
    ) as file:
        file.write("snr,accuracy,samples\n")

        for snr, value, count in snr_rows:
            file.write(f"{snr},{value},{count}\n")

    print("\nРезультаты сохранены:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
