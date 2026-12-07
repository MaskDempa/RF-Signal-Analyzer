
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rf_analyzer.ml.inference import RFSignalPredictor


DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "dataset_split.npz"
MODEL_PATH = PROJECT_ROOT / "models" / "best_model_v2.pt"
OUTPUT_DIR = PROJECT_ROOT / "data" / "samples"

# Класс и уровень SNR для подбора демонстрационных примеров.
TARGETS = [
    ("BPSK", -10),
    ("QPSK", -10),
    ("QAM16", 0),
    ("QAM64", 0),
    ("GFSK", -8),
    ("PAM4", -8),
]


def main():
    print("=" * 65)
    print("ПОДБОР ДЕМОНСТРАЦИОННЫХ СИГНАЛОВ С НИЗКИМ SNR")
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

    true_names = class_names[y_test]

    print(f"Всего тестовых сигналов: {len(X_test)}")

    print("\nЗагрузка нейронной сети...")
    predictor = RFSignalPredictor(str(MODEL_PATH))

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    manifest = {
        "model": "best_model_v2.pt",
        "dataset": "RadioML 2016.10A",
        "source_split": "test",
        "selection": "Highest-confidence correct and incorrect predictions",
        "samples": [],
    }

    print("\nПодбор примеров...")

    for target_class, target_snr in TARGETS:
        print(f"\n{target_class}, SNR {target_snr} dB")

        mask = (
            (true_names == target_class)
            & (snr_test == target_snr)
        )

        indices = np.flatnonzero(mask)

        if len(indices) == 0:
            print("  Подходящие сигналы не найдены.")
            continue

        correct_candidates = []
        incorrect_candidates = []

        for index in indices:
            result = predictor.predict(X_test[index])

            predicted_class = str(result["predicted_class"])
            confidence = float(result["confidence"])

            candidate = {
                "index": int(index),
                "predicted_class": predicted_class,
                "confidence": confidence,
            }

            if predicted_class == target_class:
                correct_candidates.append(candidate)
            else:
                incorrect_candidates.append(candidate)

        selections = []

        if correct_candidates:
            best_correct = max(
                correct_candidates,
                key=lambda item: item["confidence"],
            )
            selections.append(("correct", best_correct))

        if incorrect_candidates:
            best_incorrect = max(
                incorrect_candidates,
                key=lambda item: item["confidence"],
            )
            selections.append(("incorrect", best_incorrect))

        for status, candidate in selections:
            index = candidate["index"]

            filename = (
                f"{target_class}_{target_snr}dB_{status}.json"
            )

            output_path = OUTPUT_DIR / filename

            # Формат совместим с загрузкой сигнала в приложение.
            with open(output_path, "w", encoding="utf-8") as file:
                json.dump(
                    {"signal": X_test[index].tolist()},
                    file,
                    ensure_ascii=False,
                )

            entry = {
                "file": filename,
                "true_class": target_class,
                "predicted_class": candidate["predicted_class"],
                "confidence": round(candidate["confidence"], 6),
                "snr_db": target_snr,
                "test_index": index,
                "status": status,
            }

            manifest["samples"].append(entry)

            print(
                f"  {status.upper()}: {filename}\n"
                f"    Предсказание: {candidate['predicted_class']}\n"
                f"    Confidence: {candidate['confidence'] * 100:.2f}%"
            )

        print(
            f"  Всего проверено сигналов: {len(indices)}\n"
            f"  Правильно распознано: {len(correct_candidates)}\n"
            f"  Ошибок: {len(incorrect_candidates)}"
        )

    manifest_path = OUTPUT_DIR / "low_snr_manifest.json"

    with open(manifest_path, "w", encoding="utf-8") as file:
        json.dump(
            manifest,
            file,
            ensure_ascii=False,
            indent=4,
        )

    print("\n" + "=" * 65)
    print("ПОДБОР ЗАВЕРШЁН")
    print("=" * 65)
    print(f"Создано сигналов: {len(manifest['samples'])}")
    print(f"Каталог: {OUTPUT_DIR}")
    print(f"Манифест: {manifest_path}")


if __name__ == "__main__":
    main()
