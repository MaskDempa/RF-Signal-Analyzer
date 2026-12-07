
import sys
import csv
from pathlib import Path

import joblib
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

DATASET_PATH = PROJECT_ROOT / "data/processed/dataset_split.npz"

MODEL_PATH = PROJECT_ROOT / "models/qam_cumulant_rf_18db.joblib"
REPORT_PATH = PROJECT_ROOT / "logs/qam_cumulant_rf_18db_report.csv"
CONFUSION_PATH = PROJECT_ROOT / "logs/qam_cumulant_rf_18db_confusion.csv"

SNR_TARGET = 18


def extract_one(signal):
    i = signal[0].astype(np.float64)
    q = signal[1].astype(np.float64)

    z = i + 1j * q
    z = z - np.mean(z)

    power = np.mean(np.abs(z) ** 2)

    if power < 1e-12:
        return np.zeros(37, dtype=np.float64)

    z = z / np.sqrt(power)

    amplitude = np.abs(z)
    phase_diff = np.angle(z[1:] * np.conj(z[:-1]))

    m20 = np.mean(z ** 2)
    m40 = np.mean(z ** 4)

    p20 = np.mean(np.abs(z) ** 2)
    p40 = np.mean(np.abs(z) ** 4)

    c40 = m40 - 3 * m20 ** 2
    c42 = p40 - abs(m20) ** 2 - 2 * p20 ** 2

    correlations = []

    for lag in [1, 2, 4, 8]:
        corr = np.mean(z[lag:] * np.conj(z[:-lag]))
        correlations.extend([
            abs(corr),
            corr.real,
            corr.imag
        ])

    phase_features = [
        np.mean(np.cos(phase_diff)),
        np.mean(np.sin(phase_diff)),
        np.std(phase_diff),
        np.mean(np.abs(phase_diff)),
        np.percentile(np.abs(phase_diff), 90)
    ]

    amplitude_features = [
        np.mean(amplitude),
        np.std(amplitude),
        np.std(amplitude) / (np.mean(amplitude) + 1e-12),
        np.percentile(amplitude, 10),
        np.percentile(amplitude, 25),
        np.percentile(amplitude, 50),
        np.percentile(amplitude, 75),
        np.percentile(amplitude, 90),
        p40
    ]

    cumulant_features = [
        abs(m20),
        abs(m40),
        abs(c40),
        abs(c40) / (p20 ** 2),
        c42 / (p20 ** 2),
        abs(m40) / (p20 ** 2),
        abs(m20) ** 2
    ]

    dz = np.abs(z[1:] - z[:-1])

    delta_features = [
        np.mean(dz),
        np.std(dz),
        np.percentile(dz, 50),
        np.percentile(dz, 90)
    ]

    return np.asarray(
        cumulant_features
        + amplitude_features
        + phase_features
        + correlations
        + delta_features,
        dtype=np.float64
    )


def prepare_split(X, y, snr):
    mask = (
        (snr == SNR_TARGET)
        & np.isin(y, [3, 4])
    )

    X = X[mask]
    y = (y[mask] == 4).astype(np.int64)

    features = np.array([
        extract_one(signal) for signal in X
    ])

    return features, y


def main():
    print("=== RANDOM FOREST: QAM +18 dB ONLY ===")

    with np.load(DATASET_PATH, allow_pickle=False) as data:
        X_train, y_train = prepare_split(
            data["X_train"],
            data["y_train"],
            data["snr_train"]
        )

        X_val, y_val = prepare_split(
            data["X_val"],
            data["y_val"],
            data["snr_val"]
        )

        X_test, y_test = prepare_split(
            data["X_test"],
            data["y_test"],
            data["snr_test"]
        )

    print(f"\nTrain: {len(X_train)}")
    print(f"Validation: {len(X_val)}")
    print(f"Test: {len(X_test)}")

    model = RandomForestClassifier(
        n_estimators=500,
        min_samples_split=4,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    print("\nОбучение...")
    model.fit(X_train, y_train)

    val_pred = model.predict(X_val)
    print(
        f"Validation Accuracy: "
        f"{accuracy_score(y_val, val_pred) * 100:.2f}%"
    )

    predictions = model.predict(X_test)

    print("\n=== TEST ===")
    print(
        f"Test Accuracy: "
        f"{accuracy_score(y_test, predictions) * 100:.2f}%"
    )

    report = classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["QAM16", "QAM64"],
        output_dict=True,
        zero_division=0
    )

    for name in ["QAM16", "QAM64"]:
        item = report[name]

        print(
            f"{name}: "
            f"Precision={item['precision']:.4f}, "
            f"Recall={item['recall']:.4f}, "
            f"F1={item['f1-score']:.4f}"
        )

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    print("\nМатрица ошибок:")
    print(matrix)

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(REPORT_PATH, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["class", "precision", "recall", "f1"])

        for name in ["QAM16", "QAM64"]:
            item = report[name]
            writer.writerow([
                name,
                item["precision"],
                item["recall"],
                item["f1-score"]
            ])

    with open(CONFUSION_PATH, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["True / Predicted", "QAM16", "QAM64"])
        writer.writerow(["QAM16", *matrix[0]])
        writer.writerow(["QAM64", *matrix[1]])

    joblib.dump(model, MODEL_PATH)

    print("\n=== ЭКСПЕРИМЕНТ ЗАВЕРШЁН ===")
    print(f"Модель: {MODEL_PATH}")
    print(f"Отчёт: {REPORT_PATH}")
    print(f"Матрица ошибок: {CONFUSION_PATH}")


if __name__ == "__main__":
    main()
