
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rf_analyzer.ml.inference import RFSignalPredictor


DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "dataset_split.npz"
MODEL_PATH = PROJECT_ROOT / "models" / "best_model_v2.pt"
OUTPUT_DIR = PROJECT_ROOT / "logs"


def main():
    print("=" * 65)
    print("АНАЛИЗ ПРОИЗВОДИТЕЛЬНОСТИ МОДЕЛИ В ЗАВИСИМОСТИ ОТ SNR")
    print("=" * 65)

    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Не найден датасет: {DATASET_PATH}")

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Не найдена модель: {MODEL_PATH}")

    print("\nЗагрузка тестовой выборки...")
    data = np.load(DATASET_PATH, allow_pickle=False)

    X_test = data["X_test"]
    y_test = data["y_test"]
    snr_test = data["snr_test"]
    class_names = data["class_names"]

    print(f"Всего сигналов: {len(X_test)}")
    print(f"Количество классов: {len(class_names)}")

    print("\nЗагрузка модели...")
    predictor = RFSignalPredictor(str(MODEL_PATH))

    print("\nКлассификация тестовой выборки...")
    predictions = []

    for i, signal in enumerate(X_test):
        result = predictor.predict(signal)
        predictions.append(result["predicted_class"])

        if (i + 1) % 2000 == 0:
            print(f"Обработано: {i + 1}/{len(X_test)}")

    predictions = np.asarray(predictions)

    true_names = class_names[y_test]
    correct = predictions == true_names

    rows = []

    print("\n" + "=" * 65)
    print("ОБЩАЯ ТОЧНОСТЬ ПО УРОВНЯМ SNR")
    print("=" * 65)

    for snr in sorted(np.unique(snr_test)):
        mask = snr_test == snr

        total = int(np.sum(mask))
        right = int(np.sum(correct[mask]))
        accuracy = right / total * 100

        rows.append({
            "snr_db": int(snr),
            "class": "ALL",
            "total": total,
            "correct": right,
            "incorrect": total - right,
            "accuracy_percent": round(accuracy, 2),
        })

        print(
            f"SNR {int(snr):>3} dB | "
            f"Точность: {accuracy:6.2f}% | "
            f"Верно: {right:4}/{total}"
        )

    print("\n" + "=" * 65)
    print("ТОЧНОСТЬ ПО КЛАССАМ И УРОВНЯМ SNR")
    print("=" * 65)

    for snr in sorted(np.unique(snr_test)):
        print(f"\nSNR = {int(snr)} dB")

        snr_mask = snr_test == snr

        for class_id, class_name in enumerate(class_names):
            mask = snr_mask & (y_test == class_id)

            total = int(np.sum(mask))

            if total == 0:
                continue

            right = int(np.sum(correct[mask]))
            accuracy = right / total * 100

            rows.append({
                "snr_db": int(snr),
                "class": str(class_name),
                "total": total,
                "correct": right,
                "incorrect": total - right,
                "accuracy_percent": round(accuracy, 2),
            })

            print(
                f"  {str(class_name):8} | "
                f"{accuracy:6.2f}% | "
                f"{right:3}/{total}"
            )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    report_path = OUTPUT_DIR / "snr_performance.csv"
    pd.DataFrame(rows).to_csv(
        report_path,
        index=False,
        encoding="utf-8-sig",
    )

    print("\n" + "=" * 65)
    print("АНАЛИЗ ЗАВЕРШЁН")
    print("=" * 65)
    print(f"Отчёт сохранён: {report_path}")


if __name__ == "__main__":
    main()
