
import csv
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import joblib


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "dataset_split.npz"
MODEL_PATH = PROJECT_ROOT / "models" / "qam_random_forest.joblib"
REPORT_PATH = PROJECT_ROOT / "logs" / "qam_random_forest_report.csv"
SNR_PATH = PROJECT_ROOT / "logs" / "qam_random_forest_snr.csv"
CONFUSION_PATH = PROJECT_ROOT / "logs" / "qam_random_forest_confusion.csv"


def extract_features(X):
    features = []

    for signal in X:
        i = signal[0]
        q = signal[1]

        amplitude = np.sqrt(i ** 2 + q ** 2)
        power = amplitude ** 2
        phase = np.angle(i + 1j * q)

        centered_i = i - np.mean(i)
        centered_q = q - np.mean(q)

        correlation = np.mean(centered_i * centered_q) / (
            np.std(i) * np.std(q) + 1e-12
        )

        row = [
            np.mean(amplitude),
            np.std(amplitude),
            np.sqrt(np.mean(power)),
            np.std(power),
            np.percentile(amplitude, 10),
            np.percentile(amplitude, 25),
            np.percentile(amplitude, 50),
            np.percentile(amplitude, 75),
            np.percentile(amplitude, 90),
            np.mean(amplitude ** 2),
            np.mean(amplitude ** 4),
            np.std(i),
            np.std(q),
            np.mean(i ** 2),
            np.mean(q ** 2),
            correlation,
            np.mean(np.cos(phase)),
            np.mean(np.sin(phase)),
            np.std(np.cos(phase)),
            np.std(np.sin(phase)),
        ]

        features.append(row)

    return np.asarray(features, dtype=np.float32)


def load_split(data, name):
    X = data[f"X_{name}"]
    y = data[f"y_{name}"]
    snr = data[f"snr_{name}"]

    mask = np.isin(y, [3, 4])

    X = X[mask].astype(np.float32)
    y = np.where(y[mask] == 3, 0, 1)
    snr = snr[mask]

    return X, y, snr


def main():
    print("=== RANDOM FOREST: QAM16 / QAM64 ===")

    with np.load(DATASET_PATH, allow_pickle=False) as data:
        X_train, y_train, _ = load_split(data, "train")
        X_val, y_val, _ = load_split(data, "val")
        X_test, y_test, snr_test = load_split(data, "test")

    print("\nИзвлечение признаков...")

    F_train = extract_features(X_train)
    F_val = extract_features(X_val)
    F_test = extract_features(X_test)

    print(f"Признаков на сигнал: {F_train.shape[1]}")

    # Проверяем модель на validation перед финальным тестом.
    model = make_pipeline(
        StandardScaler(),
        RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_split=4,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        )
    )

    print("\nОбучение Random Forest...")
    model.fit(F_train, y_train)

    val_predictions = model.predict(F_val)

    print(
        "Validation Accuracy:",
        f"{accuracy_score(y_val, val_predictions) * 100:.2f}%"
    )

    print("\n=== ТЕСТОВАЯ ВЫБОРКА ===")

    predictions = model.predict(F_test)

    accuracy = accuracy_score(y_test, predictions)

    print(f"Test Accuracy: {accuracy * 100:.2f}%")

    report = classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["QAM16", "QAM64"],
        output_dict=True,
        zero_division=0
    )

    for name in ["QAM16", "QAM64"]:
        print(
            f"{name}: "
            f"Precision={report[name]['precision']:.4f}, "
            f"Recall={report[name]['recall']:.4f}, "
            f"F1={report[name]['f1-score']:.4f}"
        )

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(REPORT_PATH, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["class", "precision", "recall", "f1-score", "support"]
        )
        writer.writeheader()

        for name in ["QAM16", "QAM64"]:
            writer.writerow({
                "class": name,
                **report[name]
            })

    matrix = confusion_matrix(y_test, predictions, labels=[0, 1])

    with open(CONFUSION_PATH, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["True / Predicted", "QAM16", "QAM64"])
        writer.writerow(["QAM16", *matrix[0]])
        writer.writerow(["QAM64", *matrix[1]])

    print("\n=== ТОЧНОСТЬ ПО SNR ===")

    snr_results = []

    for value in sorted(np.unique(snr_test)):
        mask = snr_test == value

        row = {
            "snr": int(value),
            "accuracy": float(accuracy_score(
                y_test[mask], predictions[mask]
            ))
        }

        for class_id, class_name in enumerate(["QAM16", "QAM64"]):
            class_mask = mask & (y_test == class_id)

            row[f"{class_name}_accuracy"] = float(
                accuracy_score(
                    y_test[class_mask],
                    predictions[class_mask]
                )
            )

        snr_results.append(row)

        print(
            f"SNR {value:+3} dB | "
            f"Общая: {row['accuracy'] * 100:.2f}% | "
            f"QAM16: {row['QAM16_accuracy'] * 100:.2f}% | "
            f"QAM64: {row['QAM64_accuracy'] * 100:.2f}%"
        )

    with open(SNR_PATH, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=snr_results[0].keys()
        )
        writer.writeheader()
        writer.writerows(snr_results)

    joblib.dump(model, MODEL_PATH)

    print("\n=== ЭКСПЕРИМЕНТ ЗАВЕРШЁН ===")
    print(f"Модель: {MODEL_PATH}")
    print(f"Отчёт: {REPORT_PATH}")
    print(f"Матрица ошибок: {CONFUSION_PATH}")
    print(f"SNR: {SNR_PATH}")


if __name__ == "__main__":
    main()
