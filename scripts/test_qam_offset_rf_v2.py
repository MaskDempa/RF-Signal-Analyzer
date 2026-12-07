
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "dataset_split.npz"
)

MODEL_PATH = (
    PROJECT_ROOT
    / "logs"
    / "qam_offset_rf_v2"
    / "qam_offset_rf_v2.joblib"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "logs"
    / "qam_offset_rf_v2_test"
)

QAM16_ID = 3
QAM64_ID = 4

SAMPLES_PER_SYMBOL = 8
EPS = 1e-12


def calculate_features(iq):
    z = (
        iq[0].astype(np.float64)
        + 1j * iq[1].astype(np.float64)
    )

    amplitude = np.abs(z)
    rms = np.sqrt(np.mean(amplitude ** 2)) + EPS

    zn = z / rms
    amp = np.abs(zn)

    amp_mean = np.mean(amp)
    amp_std = np.std(amp)

    centered = zn - np.mean(zn)

    centered_rms = (
        np.sqrt(np.mean(np.abs(centered) ** 2)) + EPS
    )

    zc = centered / centered_rms

    m20 = np.mean(zc ** 2)
    m21 = np.mean(np.abs(zc) ** 2)
    m40 = np.mean(zc ** 4)

    c40 = m40 - 3.0 * m20 ** 2

    c42 = (
        np.mean(np.abs(zc) ** 4)
        - np.abs(m20) ** 2
        - 2.0 * m21 ** 2
    )

    i_values = zc.real
    q_values = zc.imag

    if (
        np.std(i_values) > EPS
        and np.std(q_values) > EPS
    ):
        iq_corr = np.corrcoef(
            i_values,
            q_values,
        )[0, 1]
    else:
        iq_corr = 0.0

    delta = np.diff(zc)
    delta_amp = np.abs(delta)

    phase_unit = zn / (np.abs(zn) + EPS)

    amp_centered = amp - amp_mean

    amp_skew = (
        np.mean(amp_centered ** 3)
        / (amp_std ** 3 + EPS)
    )

    amp_kurtosis = (
        np.mean(amp_centered ** 4)
        / (amp_std ** 4 + EPS)
        - 3.0
    )

    return [
        amp_mean,
        amp_std,
        amp_std / (amp_mean + EPS),
        amp_skew,
        amp_kurtosis,
        np.quantile(amp, 0.25),
        np.quantile(amp, 0.50),
        np.quantile(amp, 0.75),
        np.abs(np.mean(phase_unit)),
        np.abs(m20),
        np.abs(m40),
        np.abs(c40),
        np.real(c42),
        iq_corr,
        np.mean(delta_amp),
        np.std(delta_amp),
    ]


def extract_signal_features(signal):
    features = []

    for offset in range(SAMPLES_PER_SYMBOL):
        iq = signal[:, offset::SAMPLES_PER_SYMBOL]

        if iq.shape[1] != 16:
            raise ValueError(
                f"Offset {offset}: ожидалось 16 точек, "
                f"получено {iq.shape[1]}"
            )

        features.extend(calculate_features(iq))

    return features


def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=== QAM OFFSET RANDOM FOREST V2 TEST ===")

    if not DATASET_PATH.exists():
        raise FileNotFoundError(DATASET_PATH)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    print("\nЗагрузка тестовой выборки...")

    data = np.load(
        DATASET_PATH,
        allow_pickle=False,
    )

    X_test = data["X_test"]
    y_test = data["y_test"]
    snr_test = data["snr_test"]

    mask = np.isin(
        y_test,
        [QAM16_ID, QAM64_ID],
    )

    X_selected = X_test[mask]
    y_selected = y_test[mask]
    selected_snr = snr_test[mask]

    y_binary = (
        y_selected == QAM64_ID
    ).astype(np.int64)

    print(f"Всего сигналов: {len(y_binary)}")
    print(f"QAM16: {np.sum(y_binary == 0)}")
    print(f"QAM64: {np.sum(y_binary == 1)}")

    print("\nРаспределение по SNR:")

    for level in np.sort(np.unique(selected_snr)):
        level_mask = np.isclose(
            selected_snr,
            level,
        )

        print(
            f"{int(level):+3d} dB | "
            f"{np.sum(y_binary[level_mask] == 0):4d} QAM16 | "
            f"{np.sum(y_binary[level_mask] == 1):4d} QAM64"
        )

    print("\nЗагрузка модели...")
    model = joblib.load(MODEL_PATH)

    if model.n_features_in_ != 128:
        raise ValueError(
            f"Модель ожидает {model.n_features_in_} признаков "
            "вместо 128."
        )

    print(f"Деревьев: {model.n_estimators}")
    print(f"Признаков: {model.n_features_in_}")

    print("\nИзвлечение признаков...")

    X_features = []

    for index, signal in enumerate(X_selected):
        X_features.append(
            extract_signal_features(signal)
        )

        if (index + 1) % 500 == 0:
            print(
                f"Обработано: "
                f"{index + 1}/{len(X_selected)}"
            )

    X_features = np.asarray(
        X_features,
        dtype=np.float64,
    )

    if not np.all(np.isfinite(X_features)):
        raise ValueError(
            "Обнаружены NaN или бесконечные значения."
        )

    print(f"\nРазмер признаков: {X_features.shape}")

    print("\nВыполнение предсказаний...")

    predictions = model.predict(X_features)

    probabilities = model.predict_proba(
        X_features
    )[:, 1]

    accuracy = accuracy_score(
        y_binary,
        predictions,
    )

    balanced_accuracy = balanced_accuracy_score(
        y_binary,
        predictions,
    )

    auc = roc_auc_score(
        y_binary,
        probabilities,
    )

    print("\n=== ОБЩИЕ РЕЗУЛЬТАТЫ TEST ===")
    print(f"Accuracy:          {accuracy * 100:.2f}%")
    print(f"Balanced accuracy: {balanced_accuracy * 100:.2f}%")
    print(f"ROC-AUC:           {auc:.4f}")

    print("\nClassification report:")

    print(
        classification_report(
            y_binary,
            predictions,
            labels=[0, 1],
            target_names=["QAM16", "QAM64"],
            digits=4,
            zero_division=0,
        )
    )

    print("Confusion matrix:")

    print(
        confusion_matrix(
            y_binary,
            predictions,
            labels=[0, 1],
        )
    )

    print("\n=== РЕЗУЛЬТАТЫ ПО SNR ===")

    snr_rows = []

    for level in np.sort(np.unique(selected_snr)):
        level_mask = np.isclose(
            selected_snr,
            level,
        )

        y_level = y_binary[level_mask]
        pred_level = predictions[level_mask]
        prob_level = probabilities[level_mask]

        level_accuracy = accuracy_score(
            y_level,
            pred_level,
        )

        level_balanced = balanced_accuracy_score(
            y_level,
            pred_level,
        )

        level_auc = roc_auc_score(
            y_level,
            prob_level,
        )

        cm = confusion_matrix(
            y_level,
            pred_level,
            labels=[0, 1],
        )

        snr_rows.append({
            "snr": int(level),
            "samples": len(y_level),
            "accuracy": level_accuracy,
            "balanced_accuracy": level_balanced,
            "roc_auc": level_auc,
            "qam16_correct": int(cm[0, 0]),
            "qam16_incorrect": int(cm[0, 1]),
            "qam64_incorrect": int(cm[1, 0]),
            "qam64_correct": int(cm[1, 1]),
        })

        print(
            f"SNR {int(level):+3d} dB | "
            f"Accuracy: {level_accuracy * 100:6.2f}% | "
            f"Balanced: {level_balanced * 100:6.2f}% | "
            f"AUC: {level_auc:.4f}"
        )

    snr_df = pd.DataFrame(snr_rows)

    snr_df.to_csv(
        OUTPUT_DIR / "snr_results.csv",
        index=False,
    )

    predictions_df = pd.DataFrame({
        "true_class": [
            "QAM16" if label == 0 else "QAM64"
            for label in y_binary
        ],
        "predicted_class": [
            "QAM16" if label == 0 else "QAM64"
            for label in predictions
        ],
        "probability_qam64": probabilities,
        "snr": selected_snr,
    })

    predictions_df.to_csv(
        OUTPUT_DIR / "predictions.csv",
        index=False,
    )

    metrics_df = pd.DataFrame([{
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "roc_auc": auc,
        "test_samples": len(y_binary),
    }])

    metrics_df.to_csv(
        OUTPUT_DIR / "metrics.csv",
        index=False,
    )

    print("\n=== СОХРАНЕНИЕ ===")
    print(f"Метрики: {OUTPUT_DIR / 'metrics.csv'}")
    print(f"Результаты SNR: {OUTPUT_DIR / 'snr_results.csv'}")
    print(f"Предсказания: {OUTPUT_DIR / 'predictions.csv'}")

    print("\nТестирование V2 завершено.")


if __name__ == "__main__":
    main()
