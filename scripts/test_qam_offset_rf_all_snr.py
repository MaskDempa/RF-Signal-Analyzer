
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    roc_auc_score,
    confusion_matrix,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "dataset_split.npz"
MODEL_PATH = PROJECT_ROOT / "logs" / "qam_offset_rf" / "qam_offset_rf.joblib"
OUTPUT_DIR = PROJECT_ROOT / "logs" / "qam_offset_rf_all_snr"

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
    centered_rms = (
        np.sqrt(np.mean(np.abs(centered) ** 2)) + eps
    )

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
                f"Offset {offset}: ожидалось 16 точек."
            )

        features.extend(calculate_features(selected_iq))

    return features


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=== QAM OFFSET RF: ALL SNR TEST ===")

    if not DATASET_PATH.exists():
        raise FileNotFoundError(DATASET_PATH)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    data = np.load(DATASET_PATH, allow_pickle=False)

    X_test = data["X_test"]
    y_test = data["y_test"]
    snr_test = data["snr_test"]

    model = joblib.load(MODEL_PATH)

    if model.n_features_in_ != 128:
        raise ValueError("Модель должна принимать 128 признаков.")

    mask = np.isin(y_test, [QAM16_ID, QAM64_ID])

    X_selected = X_test[mask]
    y_selected = y_test[mask]
    snr_selected = snr_test[mask]

    y_binary = np.where(y_selected == QAM16_ID, 0, 1)

    print(f"Всего QAM-сигналов: {len(y_binary)}")
    print(f"Количество уровней SNR: {len(np.unique(snr_selected))}")

    results = []
    predictions_all = []

    for snr_level in sorted(np.unique(snr_selected)):
        level_mask = snr_selected == snr_level

        X_level = X_selected[level_mask]
        y_level = y_binary[level_mask]

        print(f"\nSNR {snr_level:+d} dB")
        print(f"Сигналов: {len(y_level)}")

        features = []

        for index, signal in enumerate(X_level):
            features.append(extract_signal_features(signal))

            if (index + 1) % 100 == 0:
                print(
                    f"  Обработано: {index + 1}/{len(X_level)}"
                )

        X_features = np.asarray(features, dtype=np.float64)

        if X_features.shape != (len(y_level), 128):
            raise ValueError(
                f"Неверная размерность: {X_features.shape}"
            )

        if not np.all(np.isfinite(X_features)):
            raise ValueError("Обнаружены NaN или Inf.")

        predictions = model.predict(X_features)
        probabilities = model.predict_proba(X_features)[:, 1]

        accuracy = accuracy_score(y_level, predictions)
        balanced = balanced_accuracy_score(y_level, predictions)

        auc = roc_auc_score(y_level, probabilities)

        cm = confusion_matrix(
            y_level,
            predictions,
            labels=[0, 1],
        )

        results.append({
            "snr": int(snr_level),
            "samples": len(y_level),
            "accuracy": accuracy,
            "balanced_accuracy": balanced,
            "roc_auc": auc,
            "qam16_recall": cm[0, 0] / max(cm[0].sum(), 1),
            "qam64_recall": cm[1, 1] / max(cm[1].sum(), 1),
            "qam16_as_qam64": int(cm[0, 1]),
            "qam64_as_qam16": int(cm[1, 0]),
        })

        print(f"Accuracy:          {accuracy * 100:.2f}%")
        print(f"Balanced accuracy: {balanced * 100:.2f}%")
        print(f"ROC-AUC:           {auc:.4f}")
        print("Confusion matrix:")
        print(cm)

        for true_label, pred, probability in zip(
            y_level, predictions, probabilities
        ):
            predictions_all.append({
                "snr": int(snr_level),
                "true_class": "QAM16" if true_label == 0 else "QAM64",
                "predicted_class": "QAM16" if pred == 0 else "QAM64",
                "probability_qam64": probability,
            })

    results_df = pd.DataFrame(results)

    results_path = OUTPUT_DIR / "qam_offset_rf_all_snr.csv"
    results_df.to_csv(results_path, index=False)

    predictions_path = OUTPUT_DIR / "qam_offset_rf_all_snr_predictions.csv"
    pd.DataFrame(predictions_all).to_csv(
        predictions_path,
        index=False,
    )

    print("\n=== ОБЩАЯ СВОДКА ===")
    print(
        results_df[
            ["snr", "samples", "accuracy", "balanced_accuracy", "roc_auc"]
        ].to_string(
            index=False,
            formatters={
                "accuracy": lambda x: f"{x * 100:.2f}%",
                "balanced_accuracy": lambda x: f"{x * 100:.2f}%",
                "roc_auc": lambda x: f"{x:.4f}",
            },
        )
    )

    print("\n=== СОХРАНЕНИЕ ===")
    print(f"Метрики: {results_path}")
    print(f"Предсказания: {predictions_path}")

    print("\nЭксперимент завершён.")


if __name__ == "__main__":
    main()
