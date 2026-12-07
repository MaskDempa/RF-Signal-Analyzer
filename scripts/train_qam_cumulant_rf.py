
import csv
import sys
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

DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "dataset_split.npz"

MODEL_PATH = PROJECT_ROOT / "models" / "qam_cumulant_rf.joblib"
REPORT_PATH = PROJECT_ROOT / "logs" / "qam_cumulant_rf_report.csv"
SNR_PATH = PROJECT_ROOT / "logs" / "qam_cumulant_rf_snr.csv"
CONFUSION_PATH = PROJECT_ROOT / "logs" / "qam_cumulant_rf_confusion.csv"

CLASS_IDS = [3, 4]
CLASS_NAMES = ["QAM16", "QAM64"]


def extract_one(signal):
    i = signal[0].astype(np.float64)
    q = signal[1].astype(np.float64)

    z = i + 1j * q

    # Убираем постоянное комплексное смещение.
    z = z - np.mean(z)

    power = np.mean(np.abs(z) ** 2)

    if power < 1e-12:
        return np.zeros(35, dtype=np.float64)

    z = z / np.sqrt(power)

    amplitude = np.abs(z)
    phase_diff = np.angle(z[1:] * np.conj(z[:-1]))

    # Моменты.
    m20 = np.mean(z ** 2)
    m40 = np.mean(z ** 4)

    p20 = np.mean(np.abs(z) ** 2)
    p40 = np.mean(np.abs(z) ** 4)

    # Кумулянты.
    c40 = m40 - 3 * m20 ** 2
    c42 = p40 - abs(m20) ** 2 - 2 * p20 ** 2

    # Автокорреляция.
    correlations = []

    for lag in [1, 2, 4, 8]:
        corr = np.mean(z[lag:] * np.conj(z[:-lag]))
        correlations.extend([
            abs(corr),
            corr.real,
            corr.imag
        ])

    # Фазовые характеристики.
    phase_features = [
        np.mean(np.cos(phase_diff)),
        np.mean(np.sin(phase_diff)),
        np.std(phase_diff),
        np.mean(np.abs(phase_diff)),
        np.percentile(np.abs(phase_diff), 90)
    ]

    # Амплитудные характеристики.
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

    # Инвариантные и дополнительные комплексные характеристики.
    cumulant_features = [
        abs(m20),
        abs(m40),
        abs(c40),
        abs(c40) / (p20 ** 2),
        c42 / (p20 ** 2),
        abs(m40) / (p20 ** 2),
        abs(m20) ** 2
    ]

    # Модуль приращений.
    dz = np.abs(z[1:] - z[:-1])

    delta_features = [
        np.mean(dz),
        np.std(dz),
        np.percentile(dz, 50),
        np.percentile(dz, 90)
    ]

    features = (
        cumulant_features
        + amplitude_features
        + phase_features
        + correlations
        + delta_features
    )

    return np.asarray(features, dtype=np.float64)


def extract_dataset(X):
    features = []

    for index, signal in enumerate(X):
        features.append(extract_one(signal))

        if (index + 1) % 5000 == 0:
            print(f"Обработано сигналов: {index + 1}/{len(X)}")

    return np.asarray(features, dtype=np.float64)


def filter_classes(X, y, snr):
    mask = np.isin(y, CLASS_IDS)

    X = X[mask]
    y = y[mask]
    snr = snr[mask]

    # QAM16 -> 0, QAM64 -> 1.
    y = (y == 4).astype(np.int64)

    return X, y, snr


def main():
    print("=== RANDOM FOREST: QAM CUMULANTS ===")

    with np.load(DATASET_PATH, allow_pickle=False) as data:
        X_train, y_train, snr_train = filter_classes(
            data["X_train"],
            data["y_train"],
            data["snr_train"]
        )

        X_val, y_val, snr_val = filter_classes(
            data["X_val"],
            data["y_val"],
            data["snr_val"]
        )

        X_test, y_test, snr_test = filter_classes(
            data["X_test"],
            data["y_test"],
            data["snr_test"]
        )

    print("\nРазмеры выборок:")
    print(f"Train: {len(X_train)}")
    print(f"Validation: {len(X_val)}")
    print(f"Test: {len(X_test)}")

    print("\nИзвлечение признаков Train...")
    F_train = extract_dataset(X_train)

    print("\nИзвлечение признаков Validation...")
    F_val = extract_dataset(X_val)

    print("\nИзвлечение признаков Test...")
    F_test = extract_dataset(X_test)

    print(f"\nПризнаков на сигнал: {F_train.shape[1]}")

    print("\nОбучение Random Forest...")

    model = RandomForestClassifier(
        n_estimators=500,
        max_depth=None,
        min_samples_split=4,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )

    model.fit(F_train, y_train)

    val_predictions = model.predict(F_val)

    print(
        "\nValidation Accuracy: "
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
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0
    )

    print("\nОтчёт по классам:")

    for name in CLASS_NAMES:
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

    with open(
        REPORT_PATH,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:
        writer = csv.writer(file)
        writer.writerow(["class", "precision", "recall", "f1", "support"])

        for name in CLASS_NAMES:
            item = report[name]
            writer.writerow([
                name,
                item["precision"],
                item["recall"],
                item["f1-score"],
                item["support"]
            ])

    with open(
        CONFUSION_PATH,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:
        writer = csv.writer(file)
        writer.writerow(["True / Predicted", "QAM16", "QAM64"])

        for index, name in enumerate(CLASS_NAMES):
            writer.writerow([name, *matrix[index]])

    print("\n=== ТОЧНОСТЬ ПО SNR ===")

    snr_results = []

    for level in sorted(np.unique(snr_test)):
        mask = snr_test == level

        level_true = y_test[mask]
        level_pred = predictions[mask]

        overall = accuracy_score(level_true, level_pred)

        class_accuracies = []

        for class_id in [0, 1]:
            class_mask = level_true == class_id

            class_accuracy = (
                accuracy_score(
                    level_true[class_mask],
                    level_pred[class_mask]
                )
                if np.any(class_mask)
                else 0.0
            )

            class_accuracies.append(class_accuracy)

        print(
            f"SNR {level:+3} dB | "
            f"Общая: {overall * 100:.2f}% | "
            f"QAM16: {class_accuracies[0] * 100:.2f}% | "
            f"QAM64: {class_accuracies[1] * 100:.2f}%"
        )

        snr_results.append([
            int(level),
            overall,
            class_accuracies[0],
            class_accuracies[1]
        ])

    with open(
        SNR_PATH,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:
        writer = csv.writer(file)
        writer.writerow([
            "snr",
            "overall_accuracy",
            "qam16_accuracy",
            "qam64_accuracy"
        ])
        writer.writerows(snr_results)

    joblib.dump(model, MODEL_PATH)

    print("\n=== ЭКСПЕРИМЕНТ ЗАВЕРШЁН ===")
    print(f"Модель: {MODEL_PATH}")
    print(f"Отчёт: {REPORT_PATH}")
    print(f"Матрица ошибок: {CONFUSION_PATH}")
    print(f"SNR: {SNR_PATH}")


if __name__ == "__main__":
    main()
