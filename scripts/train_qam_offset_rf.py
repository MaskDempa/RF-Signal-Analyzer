
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "dataset_split.npz"
OUTPUT_DIR = PROJECT_ROOT / "logs" / "qam_offset_rf"

SNR_TARGET = 18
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
    centered_rms = np.sqrt(
        np.mean(np.abs(centered) ** 2)
    ) + EPS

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

    if np.std(i_values) > EPS and np.std(q_values) > EPS:
        iq_corr = np.corrcoef(i_values, q_values)[0, 1]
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

    return np.array([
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
    ], dtype=np.float64)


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


def extract_dataset(X, y, snr, split_name):
    mask = (
        np.isclose(snr, SNR_TARGET)
        & np.isin(y, [QAM16_ID, QAM64_ID])
    )

    selected_X = X[mask]
    selected_y = y[mask]

    features = []

    print(
        f"\n{split_name}: "
        f"{np.sum(selected_y == QAM16_ID)} QAM16, "
        f"{np.sum(selected_y == QAM64_ID)} QAM64"
    )

    for index, signal in enumerate(selected_X):
        signal_features = []

        for offset in range(SAMPLES_PER_SYMBOL):
            iq = signal[:, offset::SAMPLES_PER_SYMBOL]

            if iq.shape[1] != 16:
                raise ValueError(
                    f"Неверное количество отсчётов: {iq.shape}"
                )

            signal_features.extend(calculate_features(iq))

        features.append(signal_features)

        if (index + 1) % 200 == 0:
            print(
                f"Обработано сигналов: "
                f"{index + 1}/{len(selected_X)}"
            )

    features = np.asarray(features, dtype=np.float64)

    # QAM16 = 0, QAM64 = 1
    binary_labels = (
        selected_y == QAM64_ID
    ).astype(np.int64)

    if not np.all(np.isfinite(features)):
        raise ValueError(
            "В признаках обнаружены NaN или бесконечные значения."
        )

    return features, binary_labels


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=== QAM OFFSET RANDOM FOREST ===")

    if not DATASET_PATH.exists():
        raise FileNotFoundError(DATASET_PATH)

    data = np.load(DATASET_PATH, allow_pickle=False)

    X_train, y_train = extract_dataset(
        data["X_train"],
        data["y_train"],
        data["snr_train"],
        "TRAIN",
    )

    X_val, y_val = extract_dataset(
        data["X_val"],
        data["y_val"],
        data["snr_val"],
        "VALIDATION",
    )

    print("\nРазмерности:")
    print(f"Train: {X_train.shape}")
    print(f"Validation: {X_val.shape}")

    model = RandomForestClassifier(
        n_estimators=500,
        max_features="sqrt",
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )

    print("\nОбучение Random Forest...")
    model.fit(X_train, y_train)

    predictions = model.predict(X_val)
    probabilities = model.predict_proba(X_val)[:, 1]

    accuracy = accuracy_score(y_val, predictions)
    auc = roc_auc_score(y_val, probabilities)

    print("\n=== РЕЗУЛЬТАТЫ ===")
    print(f"Validation accuracy: {accuracy * 100:.2f}%")
    print(f"Validation ROC-AUC: {auc:.4f}")

    print("\nClassification report:")
    print(
        classification_report(
            y_val,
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
            y_val,
            predictions,
            labels=[0, 1],
        )
    )

    # Важность каждого признака.
    importance = model.feature_importances_

    feature_rows = []

    for offset in range(SAMPLES_PER_SYMBOL):
        for feature_index, feature_name in enumerate(FEATURE_NAMES):
            index = (
                offset * len(FEATURE_NAMES)
                + feature_index
            )

            feature_rows.append({
                "offset": offset,
                "feature": feature_name,
                "importance": importance[index],
            })

    importance_df = pd.DataFrame(feature_rows)

    importance_df = importance_df.sort_values(
        "importance",
        ascending=False,
    )

    importance_df.to_csv(
        OUTPUT_DIR / "feature_importance.csv",
        index=False,
    )

    offset_importance = (
        importance_df.groupby("offset")["importance"]
        .sum()
        .sort_values(ascending=False)
    )

    print("\n=== ВАЖНОСТЬ ВРЕМЕННЫХ СМЕЩЕНИЙ ===")

    for offset, value in offset_importance.items():
        print(f"Offset {offset}: {value:.4f}")

    print("\n=== ТОП-20 ПРИЗНАКОВ ===")

    for _, row in importance_df.head(20).iterrows():
        print(
            f"Offset {int(row['offset'])} | "
            f"{row['feature']:<22} | "
            f"{row['importance']:.6f}"
        )

    # Сохраняем модель.
    import joblib

    model_path = OUTPUT_DIR / "qam_offset_rf.joblib"
    joblib.dump(model, model_path)

    print("\n=== СОХРАНЕНИЕ ===")
    print(f"Модель: {model_path}")
    print(
        f"Важность признаков: "
        f"{OUTPUT_DIR / 'feature_importance.csv'}"
    )
    print("\nЭксперимент завершён.")


if __name__ == "__main__":
    main()
