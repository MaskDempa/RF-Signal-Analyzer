
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    roc_auc_score,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "dataset_split.npz"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "logs"
    / "qam_feature_groups"
)

QAM16_ID = 3
QAM64_ID = 4

SAMPLES_PER_SYMBOL = 8
FEATURES_PER_OFFSET = 16
EPS = 1e-12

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

FEATURE_GROUPS = {
    "amplitude": [
        0, 1, 2, 3, 4, 5, 6, 7
    ],
    "moments_cumulants": [
        9, 10, 11, 12
    ],
    "phase": [
        8, 13
    ],
    "delta": [
        14, 15
    ],
    "all": list(range(16)),
}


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


def extract_dataset(X, y, snr, split_name):
    mask = np.isin(y, [QAM16_ID, QAM64_ID])

    X = X[mask]
    y = y[mask]
    snr = snr[mask]

    labels = (y == QAM64_ID).astype(np.int64)

    print(
        f"\n{split_name}: {len(y)} сигналов | "
        f"QAM16: {np.sum(labels == 0)} | "
        f"QAM64: {np.sum(labels == 1)}"
    )

    features = []

    for index, signal in enumerate(X):
        features.append(
            extract_signal_features(signal)
        )

        if (index + 1) % 500 == 0:
            print(
                f"Обработано: {index + 1}/{len(X)}"
            )

    features = np.asarray(
        features,
        dtype=np.float64,
    )

    if features.shape != (len(y), 128):
        raise ValueError(
            f"Неверная размерность: {features.shape}"
        )

    if not np.all(np.isfinite(features)):
        raise ValueError("Обнаружены NaN или Inf.")

    return features, labels, snr


def get_feature_indices(local_indices):
    return [
        offset * FEATURES_PER_OFFSET + feature_index
        for offset in range(SAMPLES_PER_SYMBOL)
        for feature_index in local_indices
    ]


def create_model():
    return RandomForestClassifier(
        n_estimators=500,
        max_features="sqrt",
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )


def evaluate_model(model, X, y, snr, group_name):
    predictions = model.predict(X)
    probabilities = model.predict_proba(X)[:, 1]

    overall = {
        "feature_group": group_name,
        "features": X.shape[1],
        "accuracy": accuracy_score(y, predictions),
        "balanced_accuracy": balanced_accuracy_score(
            y, predictions
        ),
        "roc_auc": roc_auc_score(y, probabilities),
    }

    snr_rows = []

    for level in np.sort(np.unique(snr)):
        mask = snr == level

        level_y = y[mask]
        level_predictions = predictions[mask]
        level_probabilities = probabilities[mask]

        snr_rows.append({
            "feature_group": group_name,
            "snr": int(level),
            "samples": len(level_y),
            "accuracy": accuracy_score(
                level_y,
                level_predictions,
            ),
            "balanced_accuracy": balanced_accuracy_score(
                level_y,
                level_predictions,
            ),
            "roc_auc": roc_auc_score(
                level_y,
                level_probabilities,
            ),
        })

    return overall, snr_rows


def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=== QAM FEATURE GROUP COMPARISON ===")
    print("Сравнение групп признаков Random Forest")

    if not DATASET_PATH.exists():
        raise FileNotFoundError(DATASET_PATH)

    data = np.load(
        DATASET_PATH,
        allow_pickle=False,
    )

    print("\nЗагрузка TRAIN...")
    X_train, y_train, snr_train = extract_dataset(
        data["X_train"],
        data["y_train"],
        data["snr_train"],
        "TRAIN",
    )

    print("\nЗагрузка VALIDATION...")
    X_val, y_val, snr_val = extract_dataset(
        data["X_val"],
        data["y_val"],
        data["snr_val"],
        "VALIDATION",
    )

    overall_rows = []
    snr_rows = []

    for group_name, local_indices in FEATURE_GROUPS.items():
        print("\n" + "=" * 50)
        print(f"ГРУППА: {group_name}")

        indices = get_feature_indices(local_indices)

        X_train_group = X_train[:, indices]
        X_val_group = X_val[:, indices]

        print(f"Количество признаков: {len(indices)}")
        print("\nОбучение модели...")

        model = create_model()

        model.fit(
            X_train_group,
            y_train,
        )

        overall, by_snr = evaluate_model(
            model,
            X_val_group,
            y_val,
            snr_val,
            group_name,
        )

        overall_rows.append(overall)
        snr_rows.extend(by_snr)

        print("\nРезультаты:")
        print(
            f"Accuracy: "
            f"{overall['accuracy'] * 100:.2f}%"
        )
        print(
            f"Balanced accuracy: "
            f"{overall['balanced_accuracy'] * 100:.2f}%"
        )
        print(
            f"ROC-AUC: {overall['roc_auc']:.4f}"
        )

    overall_df = pd.DataFrame(overall_rows)

    overall_df = overall_df.sort_values(
        "accuracy",
        ascending=False,
    )

    snr_df = pd.DataFrame(snr_rows)

    overall_path = (
        OUTPUT_DIR / "feature_group_comparison.csv"
    )

    snr_path = (
        OUTPUT_DIR / "feature_group_snr_comparison.csv"
    )

    overall_df.to_csv(
        overall_path,
        index=False,
    )

    snr_df.to_csv(
        snr_path,
        index=False,
    )

    print("\n=== ИТОГОВОЕ СРАВНЕНИЕ ===")

    for _, row in overall_df.iterrows():
        print(
            f"{row['feature_group']:<22} | "
            f"Features: {int(row['features']):3d} | "
            f"Accuracy: {row['accuracy'] * 100:6.2f}% | "
            f"AUC: {row['roc_auc']:.4f}"
        )

    print("\n=== СОХРАНЕНИЕ ===")
    print(f"Общие результаты: {overall_path}")
    print(f"Результаты по SNR: {snr_path}")

    print("\nСравнение завершено.")


if __name__ == "__main__":
    main()
