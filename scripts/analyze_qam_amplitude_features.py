
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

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
    / "qam_amplitude_analysis"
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


def calculate_amplitude_features(iq):
    z = (
        iq[0].astype(np.float64)
        + 1j * iq[1].astype(np.float64)
    )

    amplitude = np.abs(z)

    rms = np.sqrt(
        np.mean(amplitude ** 2)
    ) + EPS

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


def extract_features(signal):
    result = []

    for offset in range(8):
        iq = signal[:, offset::8]

        result.extend(
            calculate_amplitude_features(iq)
        )

    return result


def cohens_d(a, b):
    variance = (
        (len(a) - 1) * np.var(a, ddof=1)
        + (len(b) - 1) * np.var(b, ddof=1)
    ) / (len(a) + len(b) - 2)

    return (
        (np.mean(b) - np.mean(a))
        / (np.sqrt(variance) + EPS)
    )


def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=== QAM AMPLITUDE FEATURE ANALYSIS ===")
    print("Используется только VALIDATION.")

    data = np.load(
        DATASET_PATH,
        allow_pickle=False,
    )

    X = data["X_val"]
    y = data["y_val"]
    snr = data["snr_val"]

    mask = np.isin(
        y,
        [QAM16_ID, QAM64_ID],
    )

    X = X[mask]
    y = y[mask]
    snr = snr[mask]

    labels = (y == QAM64_ID).astype(int)

    print(f"\nВсего сигналов: {len(X)}")

    rows = []

    for index, signal in enumerate(X):
        features = extract_features(signal)

        for offset in range(8):
            for feature_index, feature_name in enumerate(FEATURES):
                rows.append({
                    "snr": int(snr[index]),
                    "class": int(labels[index]),
                    "offset": offset,
                    "feature": feature_name,
                    "value": features[
                        offset * 8 + feature_index
                    ],
                })

        if (index + 1) % 500 == 0:
            print(
                f"Обработано: {index + 1}/{len(X)}"
            )

    df = pd.DataFrame(rows)

    results = []

    for level in sorted(df["snr"].unique()):
        level_df = df[df["snr"] == level]

        for feature in FEATURES:
            for offset in range(8):
                subset = level_df[
                    (level_df["feature"] == feature)
                    & (level_df["offset"] == offset)
                ]

                a = subset[
                    subset["class"] == 0
                ]["value"].to_numpy()

                b = subset[
                    subset["class"] == 1
                ]["value"].to_numpy()

                values = np.concatenate([a, b])
                target = np.concatenate([
                    np.zeros(len(a)),
                    np.ones(len(b)),
                ])

                auc = roc_auc_score(
                    target,
                    values,
                )

                results.append({
                    "snr": int(level),
                    "feature": feature,
                    "offset": offset,
                    "mean_qam16": np.mean(a),
                    "mean_qam64": np.mean(b),
                    "cohens_d": cohens_d(a, b),
                    "abs_d": abs(cohens_d(a, b)),
                    "auc": auc,
                    "adjusted_auc": max(auc, 1 - auc),
                })

    result_df = pd.DataFrame(results)

    summary = (
        result_df
        .groupby("feature")
        .agg(
            mean_abs_d=("abs_d", "mean"),
            mean_auc=("adjusted_auc", "mean"),
            max_abs_d=("abs_d", "max"),
            mean_qam16=("mean_qam16", "mean"),
            mean_qam64=("mean_qam64", "mean"),
        )
        .sort_values(
            "mean_auc",
            ascending=False,
        )
    )

    print("\n=== РЕЙТИНГ ПРИЗНАКОВ ===")
    print(summary.to_string())

    print("\n=== ЛУЧШИЕ ПРИЗНАКИ ПО SNR ===")

    for level in sorted(result_df["snr"].unique()):
        subset = (
            result_df[result_df["snr"] == level]
            .groupby("feature")["adjusted_auc"]
            .mean()
            .sort_values(ascending=False)
        )

        print(f"\nSNR {level:+d} dB")

        for name, value in subset.head(3).items():
            print(f"{name:<18} AUC: {value:.4f}")

    result_df.to_csv(
        OUTPUT_DIR / "amplitude_features_by_snr.csv",
        index=False,
    )

    summary.to_csv(
        OUTPUT_DIR / "amplitude_features_summary.csv"
    )

    print("\nАнализ завершён.")
    print(f"Результаты: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
