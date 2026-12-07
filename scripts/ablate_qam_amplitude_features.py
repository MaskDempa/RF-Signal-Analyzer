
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
    / "qam_amplitude_ablation"
)

QAM16_ID = 3
QAM64_ID = 4

FEATURES = [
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

    print(f"\n{name}: {len(X)} сигналов")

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


def select_features(X, excluded_feature=None):
    indices = []

    for offset in range(8):
        for feature_index in range(8):
            if feature_index != excluded_feature:
                indices.append(offset * 8 + feature_index)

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

    print("=== QAM AMPLITUDE FEATURE ABLATION ===")
    print("Контролируемое исключение признаков")

    data = np.load(
        DATASET_PATH,
        allow_pickle=False,
    )

    print("\nЗагрузка TRAIN...")

    X_train, y_train, _ = extract_dataset(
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

    experiments = [
        ("baseline_all_64", None),
    ]

    for index, feature_name in enumerate(FEATURES):
        experiments.append((
            f"without_{feature_name}",
            index,
        ))

    results = []
    snr_results = []

    for experiment_name, excluded_index in experiments:
        print("\n" + "=" * 55)
        print(f"МОДЕЛЬ: {experiment_name}")

        X_train_selected = select_features(
            X_train,
            excluded_index,
        )

        X_val_selected = select_features(
            X_val,
            excluded_index,
        )

        print(
            f"Количество признаков: "
            f"{X_train_selected.shape[1]}"
        )

        model = create_model()

        print("Обучение...")

        model.fit(
            X_train_selected,
            y_train,
        )

        predictions = model.predict(
            X_val_selected
        )

        probabilities = model.predict_proba(
            X_val_selected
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
            "model": experiment_name,
            "excluded_feature": (
                FEATURES[excluded_index]
                if excluded_index is not None
                else "none"
            ),
            "features": X_train_selected.shape[1],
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

            snr_results.append({
                "model": experiment_name,
                "snr": int(level),
                "accuracy": accuracy_score(
                    y_val[mask],
                    predictions[mask],
                ),
                "roc_auc": roc_auc_score(
                    y_val[mask],
                    probabilities[mask],
                ),
            })

    results_df = pd.DataFrame(results)

    baseline = results_df[
        results_df["model"] == "baseline_all_64"
    ].iloc[0]

    results_df["accuracy_change_pp"] = (
        results_df["accuracy"] - baseline["accuracy"]
    ) * 100

    results_df["auc_change"] = (
        results_df["roc_auc"] - baseline["roc_auc"]
    )

    results_df = results_df.sort_values(
        "accuracy",
        ascending=False,
    )

    snr_df = pd.DataFrame(snr_results)

    results_df.to_csv(
        OUTPUT_DIR / "ablation_results.csv",
        index=False,
    )

    snr_df.to_csv(
        OUTPUT_DIR / "ablation_by_snr.csv",
        index=False,
    )

    print("\n=== ИТОГОВОЕ СРАВНЕНИЕ ===")

    for _, row in results_df.iterrows():
        print(
            f"{row['model']:<27} | "
            f"{int(row['features']):2d} признаков | "
            f"Accuracy: {row['accuracy'] * 100:.2f}% | "
            f"AUC: {row['roc_auc']:.4f} | "
            f"Изменение: {row['accuracy_change_pp']:+.2f} п.п."
        )

    print("\nРезультаты сохранены:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
