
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

DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "dataset_split.npz"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "logs"
    / "qam_compact_amplitude"
)

QAM16_ID = 3
QAM64_ID = 4

# Индексы признаков в исходном наборе из 8 характеристик
GROUPS = {
    "A_40_features": [0, 1, 2, 3, 6],
    "B_32_features": [0, 1, 2, 6],
    "C_24_features": [0, 1, 6],
    "D_16_features": [1, 6],
}

FEATURE_NAMES = [
    "amp_mean",
    "amp_std",
    "amp_cv",
    "amp_skew",
    "amp_kurtosis",
    "amp_q25",
    "amp_q50",
    "amp_q75",
]

EPS = 1e-12


def calculate_features(iq):
    z = (
        iq[0].astype(np.float64)
        + 1j * iq[1].astype(np.float64)
    )

    amplitude = np.abs(z)

    rms = (
        np.sqrt(np.mean(amplitude ** 2))
        + EPS
    )

    amplitude = amplitude / rms

    mean = np.mean(amplitude)
    std = np.std(amplitude)

    centered = amplitude - mean

    skew = (
        np.mean(centered ** 3)
        / (std ** 3 + EPS)
    )

    kurtosis = (
        np.mean(centered ** 4)
        / (std ** 4 + EPS)
        - 3.0
    )

    return [
        mean,
        std,
        std / (mean + EPS),
        skew,
        kurtosis,
        np.quantile(amplitude, 0.25),
        np.quantile(amplitude, 0.50),
        np.quantile(amplitude, 0.75),
    ]


def extract_signal_features(signal):
    result = []

    for offset in range(8):
        iq = signal[:, offset::8]
        result.extend(calculate_features(iq))

    return result


def extract_dataset(X, y, snr, name):
    mask = np.isin(y, [QAM16_ID, QAM64_ID])

    X = X[mask]
    y = y[mask]
    snr = snr[mask]

    labels = (y == QAM64_ID).astype(np.int64)

    print(
        f"\n{name}: {len(X)} сигналов"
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

    if not np.all(np.isfinite(features)):
        raise ValueError("Обнаружены NaN или Inf.")

    return features, labels, snr


def select_features(X, selected_indices):
    indices = [
        offset * 8 + feature
        for offset in range(8)
        for feature in selected_indices
    ]

    return X[:, indices]


def create_model():
    return RandomForestClassifier(
        n_estimators=500,
        max_features="sqrt",
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )


def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=== COMPACT QAM AMPLITUDE MODELS ===")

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

    results = []
    snr_results = []

    for group_name, selected in GROUPS.items():
        print("\n" + "=" * 50)
        print(f"МОДЕЛЬ: {group_name}")

        X_train_group = select_features(
            X_train,
            selected,
        )

        X_val_group = select_features(
            X_val,
            selected,
        )

        print(
            f"Количество признаков: "
            f"{X_train_group.shape[1]}"
        )

        model = create_model()

        print("Обучение...")

        model.fit(
            X_train_group,
            y_train,
        )

        predictions = model.predict(
            X_val_group
        )

        probabilities = model.predict_proba(
            X_val_group
        )[:, 1]

        accuracy = accuracy_score(
            y_val,
            predictions,
        )

        balanced = balanced_accuracy_score(
            y_val,
            predictions,
        )

        auc = roc_auc_score(
            y_val,
            probabilities,
        )

        results.append({
            "model": group_name,
            "features": X_train_group.shape[1],
            "accuracy": accuracy,
            "balanced_accuracy": balanced,
            "roc_auc": auc,
        })

        print(
            f"Accuracy: {accuracy * 100:.2f}%"
        )

        print(
            f"Balanced accuracy: {balanced * 100:.2f}%"
        )

        print(f"ROC-AUC: {auc:.4f}")

        for level in sorted(np.unique(snr_val)):
            mask = snr_val == level

            level_auc = roc_auc_score(
                y_val[mask],
                probabilities[mask],
            )

            level_accuracy = accuracy_score(
                y_val[mask],
                predictions[mask],
            )

            snr_results.append({
                "model": group_name,
                "snr": int(level),
                "accuracy": level_accuracy,
                "roc_auc": level_auc,
            })

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        "accuracy",
        ascending=False,
    )

    snr_df = pd.DataFrame(snr_results)

    results_df.to_csv(
        OUTPUT_DIR / "compact_models.csv",
        index=False,
    )

    snr_df.to_csv(
        OUTPUT_DIR / "compact_models_by_snr.csv",
        index=False,
    )

    print("\n=== ИТОГОВОЕ СРАВНЕНИЕ ===")

    for _, row in results_df.iterrows():
        print(
            f"{row['model']:<20} | "
            f"{int(row['features']):2d} признаков | "
            f"Accuracy: {row['accuracy'] * 100:.2f}% | "
            f"AUC: {row['roc_auc']:.4f}"
        )

    print("\nРезультаты сохранены:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
