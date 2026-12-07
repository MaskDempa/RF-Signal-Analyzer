
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "dataset_split.npz"
MODEL_PATH = PROJECT_ROOT / "models" / "best_model_v2.pt"
OUTPUT_DIR = PROJECT_ROOT / "data" / "samples"

# Добавляем исходный код проекта в Python path.
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rf_analyzer.ml.inference import RFSignalPredictor


def main():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Не найден файл датасета: {DATASET_PATH}"
        )

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Не найдена модель: {MODEL_PATH}"
        )

    print("Загрузка тестовой выборки...")

    data = np.load(DATASET_PATH, allow_pickle=False)

    X_test = data["X_test"]
    y_test = data["y_test"]
    snr_test = data["snr_test"]
    class_names = data["class_names"]

    print(f"Всего тестовых сигналов: {len(X_test)}")
    print(f"Количество классов: {len(class_names)}")

    print("\nЗагрузка нейронной сети...")

    predictor = RFSignalPredictor(str(MODEL_PATH))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    manifest = {
        "model": MODEL_PATH.name,
        "dataset": "RadioML 2016.10A",
        "source_split": "test",
        "signals": []
    }

    print("\nПодбор демонстрационных сигналов...\n")

    for class_index, class_name in enumerate(class_names):
        print(f"Класс: {class_name}")

        # Индексы сигналов заданного класса.
        indices = np.where(y_test == class_index)[0]

        if len(indices) == 0:
            print("  Сигналы этого класса не найдены.\n")
            continue

        # Сначала рассматриваем сигналы с более высоким SNR.
        sorted_indices = indices[
            np.argsort(snr_test[indices])[::-1]
        ]

        selected = None

        for index in sorted_indices:
            signal = X_test[index]

            prediction = predictor.predict(signal)

            predicted_class = prediction["predicted_class"]
            confidence = float(prediction["confidence"])

            if predicted_class == str(class_name):
                selected = {
                    "index": int(index),
                    "signal": signal,
                    "true_class": str(class_name),
                    "predicted_class": predicted_class,
                    "confidence": confidence,
                    "snr": int(snr_test[index])
                }
                break

        if selected is None:
            print("  Не удалось найти правильно распознанный пример.\n")
            continue

        filename = (
            f"{selected['true_class']}_"
            f"{selected['snr']}dB.json"
        )

        output_path = OUTPUT_DIR / filename

        # Формат совместим с существующим API.
        result = {
            "signal": selected["signal"].tolist()
        }

        with open(output_path, "w", encoding="utf-8") as file:
            json.dump(result, file, ensure_ascii=False)

        manifest["signals"].append({
            "file": filename,
            "true_class": selected["true_class"],
            "predicted_class": selected["predicted_class"],
            "confidence": selected["confidence"],
            "snr_db": selected["snr"],
            "test_index": selected["index"]
        })

        print(f"  Найден: {filename}")
        print(f"  Предсказание: {selected['predicted_class']}")
        print(f"  Softmax: {selected['confidence'] * 100:.2f}%")
        print(f"  SNR: {selected['snr']} dB")
        print()

    manifest_path = OUTPUT_DIR / "demo_manifest.json"

    with open(manifest_path, "w", encoding="utf-8") as file:
        json.dump(
            manifest,
            file,
            ensure_ascii=False,
            indent=4
        )

    print("=" * 55)
    print("ПОДГОТОВКА ЗАВЕРШЕНА")
    print("=" * 55)

    print(
        f"Успешно подготовлено сигналов: "
        f"{len(manifest['signals'])}/{len(class_names)}"
    )

    print(f"Каталог: {OUTPUT_DIR}")
    print(f"Манифест: {manifest_path}")


if __name__ == "__main__":
    main()
