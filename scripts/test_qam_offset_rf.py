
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
sys.path.insert(0, str(PROJECT_ROOT / "src"))

DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "dataset_split.npz"
MODEL_PATH = PROJECT_ROOT / "logs" / "qam_offset_rf" / "qam_offset_rf.joblib"
OUTPUT_DIR = PROJECT_ROOT / "logs" / "qam_offset_rf_test"

SNR_TARGET = 18
QAM16_ID = 3
QAM64_ID = 4
SAMPLES_PER_SYMBOL = 8

FEATURE_NAMES = [
    "amp_mean",
    "amp_std",
    "amp_cv",
    "amp_skew",
    "amp_kurtosis",
    "amp_q25",
    "amp_q50",
    "amp_q75",
    "phase_coherence",
    "m20_abs",
    "m40_abs",
    "c40_abs",
    "c42_real",
    "iq_correlation",
    "delta_mean",
    "delta_std",
]


def calculate_features(iq):
    eps = 1e-12

    z = (
        iq[0].astype(np.float64)
        + 1j * iq[1].astype(np.float64)
    )

    amplitude = np.abs(z)
    rms = np.sqrt(np.mean(amplitude ** 2)) + eps

    zn = z / rms
    amp = np.abs(zn)

    amp_mean = np.mean(amp)
    amp_std = np.std(amp)

    centered = zn - np.mean(zn)
    centered_rms = np.sqrt(
        np.mean(np.abs(centered) ** 2)
    ) + eps

    zc = centered / centered_rms

    m20 = np.mean(zc ** 2)
    m21 = np.mean(np.abs(zc) ** 2)
    m40 = np.mean(zc ** 4)

    c40 = m40 - 3.0 * (m20 ** 2)

    c42 = (
        np.mean(np.abs(zc) ** 4)
        - np.abs(m20) ** 2
        - 2.0 * (m21 ** 2)
    )

    i_values = zc.real
    q_values = zc.imag

    if np.std(i_values) > eps and np.std(q_values) > eps:
        iq_corr = np.corrcoef(i_values, q_values)[0, 1]
    else:
        iq_corr = 0.0

    delta = np.diff(zc)
    phase_unit = zn / (np.abs(zn) + eps)

    amp_centered = amp - amp_mean

    amp_skew = (
        np.mean(amp_centered ** 3)
        / (amp_std ** 3 + eps)
    )

    amp_kurtosis = (
        np.mean(amp_centered ** 4)
        / (amp_std ** 4 + eps) - 3.0
    )

    return [
        amp_mean,
        amp_std,
        amp_std / (amp_mean + eps),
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
        np.mean(np.abs(delta)),
        np.std(np.abs(delta)),
    ]


def extract_signal_features(signal):
    features = []

    for offset in range(SAMPLES_PER_SYMBOL):
        selected_iq = signal[:, offset::SAMPLES_PER_SYMBOL]

        if selected_iq.shape[1] != 16:
            raise ValueError(
                f"Offset {offset}: ожидалось 16 точек, "
                f"получено {selected_iq.shape[1]}"
            )

        features.extend(calculate_features(selected_iq))

    return features


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=== QAM OFFSET RANDOM FOREST TEST ===")

    if not DATASET_PATH.exists():
        raise FileNotFoundError(DATASET_PATH)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    print("\nЗагрузка тестовой выборки...")
    data = np.load(DATASET_PATH, allow_pickle=False)

    X_test = data["X_test"]
    y_test = data["y_test"]
    snr_test = data["snr_test"]

    class_names = [str(x) for x in data["class_names"]]

    print(f"Размер X_test: {X_test.shape}")
    print(f"Классы: {class_names}")

    mask = (
        (snr_test == SNR_TARGET)
        & np.isin(y_test, [QAM16_ID, QAM64_ID])
    )

    X_selected = X_test[mask]
    y_selected = y_test[mask]

    y_binary = np.where(y_selected == QAM16_ID, 0, 1)

    print(f"\nSNR: +{SNR_TARGET} dB")
    print(f"QAM16: {np.sum(y_binary == 0)}")
    print(f"QAM64: {np.sum(y_binary == 1)}")
    print(f"Всего: {len(y_binary)}")

    if len(y_binary) == 0:
        raise RuntimeError("Тестовая выборка пуста.")

    print("\nЗагрузка Random Forest...")
    model = joblib.load(MODEL_PATH)

    if model.n_features_in_ != 128:
        raise ValueError(
            f"Модель ожидает {model.n_features_in_} признаков "
            "вместо 128."
        )

    print(f"Количество деревьев: {model.n_estimators}")
    print(f"Количество признаков: {model.n_features_in_}")

    print("\nИзвлечение признаков...")

    X_features = []

    for index, signal in enumerate(X_selected):
        X_features.append(extract_signal_features(signal))

        if (index + 1) % 100 == 0:
            print(
                f"Обработано сигналов: "
                f"{index + 1}/{len(X_selected)}"
            )

    X_features = np.asarray(X_features, dtype=np.float64)

    if X_features.shape[1] != 128:
        raise ValueError(
            f"Получено {X_features.shape[1]} признаков вместо 128."
        )

    if not np.all(np.isfinite(X_features)):
        raise ValueError("В признаках обнаружены NaN или Inf.")

    print(f"\nРазмер матрицы признаков: {X_features.shape}")

    print("\nВыполнение предсказаний...")

    predictions = model.predict(X_features)
    probabilities = model.predict_proba(X_features)[:, 1]

    accuracy = accuracy_score(y_binary, predictions)
    balanced_accuracy = balanced_accuracy_score(
        y_binary, predictions
    )
    auc = roc_auc_score(y_binary, probabilities)

    print("\n=== TEST RESULTS ===")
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

    cm = confusion_matrix(
        y_binary,
        predictions,
        labels=[0, 1],
    )

    print("Confusion matrix:")
    print(cm)

    result_df = pd.DataFrame({
        "true_class": [
            "QAM16" if label == 0 else "QAM64"
            for label in y_binary
        ],
        "predicted_class": [
            "QAM16" if label == 0 else "QAM64"
            for label in predictions
        ],
        "probability_qam64": probabilities,
        "snr": np.full(len(y_binary), SNR_TARGET),
    })

    result_path = OUTPUT_DIR / "qam_offset_rf_test_predictions.csv"
    result_df.to_csv(result_path, index=False)

    features_path = OUTPUT_DIR / "qam_offset_rf_test_features.csv"

    feature_df = pd.DataFrame(
        X_features,
        columns=[
            f"offset_{offset}_{name}"
            for offset in range(SAMPLES_PER_SYMBOL)
            for name in FEATURE_NAMES
        ],
    )

    feature_df.to_csv(features_path, index=False)

    print("\n=== SAVED FILES ===")
    print(f"Предсказания: {result_path}")
    print(f"Признаки: {features_path}")

    print("\nТестирование завершено.")


if __name__ == "__main__":
    main()
