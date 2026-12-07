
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
    / "qam_feature_analysis_v2"
)

QAM16_ID = 3
QAM64_ID = 4

SAMPLES_PER_SYMBOL = 8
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


def cohen_d(class_a, class_b):
    mean_a = np.mean(class_a)
    mean_b = np.mean(class_b)

    var_a = np.var(class_a, ddof=1)
    var_b = np.var(class_b, ddof=1)

    n_a = len(class_a)
    n_b = len(class_b)

    pooled_var = (
        ((n_a - 1) * var_a + (n_b - 1) * var_b)
        / (n_a + n_b - 2)
    )

    pooled_std = np.sqrt(pooled_var)

    if pooled_std < EPS:
        return 0.0

    return (mean_b - mean_a) / pooled_std


def analyze_feature(values_16, values_64):
    d = cohen_d(values_16, values_64)

    labels = np.concatenate([
        np.zeros(len(values_16), dtype=np.int64),
        np.ones(len(values_64), dtype=np.int64),
    ])

    values = np.concatenate([
        values_16,
        values_64,
    ])

    auc = roc_auc_score(labels, values)

    # Учитываем возможность обратного направления признака.
    adjusted_auc = max(auc, 1.0 - auc)

    return {
        "mean_qam16": np.mean(values_16),
        "mean_qam64": np.mean(values_64),
        "median_qam16": np.median(values_16),
        "median_qam64": np.median(values_64),
        "std_qam16": np.std(values_16, ddof=1),
        "std_qam64": np.std(values_64, ddof=1),
        "cohen_d": d,
        "abs_cohen_d": abs(d),
        "auc": auc,
        "adjusted_auc": adjusted_auc,
    }


def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=== QAM FEATURE ANALYSIS V2 ===")
    print("Анализ признаков на VALIDATION")
    print("Тестовая выборка не используется.")

    if not DATASET_PATH.exists():
        raise FileNotFoundError(DATASET_PATH)

    data = np.load(
        DATASET_PATH,
        allow_pickle=False,
    )

    X = data["X_val"]
    y = data["y_val"]
    snr = data["snr_val"]

    mask = np.isin(y, [QAM16_ID, QAM64_ID])

    X = X[mask]
    y = y[mask]
    snr = snr[mask]

    binary_labels = (
        y == QAM64_ID
    ).astype(np.int64)

    print("\nРазмер выборки:")
    print(f"Всего: {len(y)}")
    print(f"QAM16: {np.sum(binary_labels == 0)}")
    print(f"QAM64: {np.sum(binary_labels == 1)}")

    print("\nИзвлечение 128 признаков...")

    feature_rows = []

    for index, signal in enumerate(X):
        feature_rows.append(
            extract_signal_features(signal)
        )

        if (index + 1) % 500 == 0:
            print(
                f"Обработано: {index + 1}/{len(X)}"
            )

    features = np.asarray(
        feature_rows,
        dtype=np.float64,
    )

    if features.shape != (len(y), 128):
        raise ValueError(
            f"Неверная размерность: {features.shape}"
        )

    if not np.all(np.isfinite(features)):
        raise ValueError(
            "Обнаружены NaN или Inf."
        )

    print("\nИзвлечение завершено.")

    detailed_rows = []

    levels = np.sort(np.unique(snr))

    for level in levels:
        level_mask = snr == level

        level_features = features[level_mask]
        level_labels = binary_labels[level_mask]

        class_16 = level_features[level_labels == 0]
        class_64 = level_features[level_labels == 1]

        print(
            f"\nSNR {int(level):+3d} dB | "
            f"QAM16: {len(class_16)} | "
            f"QAM64: {len(class_64)}"
        )

        for offset in range(SAMPLES_PER_SYMBOL):
            for feature_index, feature_name in enumerate(
                FEATURE_NAMES
            ):
                index = (
                    offset * len(FEATURE_NAMES)
                    + feature_index
                )

                result = analyze_feature(
                    class_16[:, index],
                    class_64[:, index],
                )

                detailed_rows.append({
                    "snr": int(level),
                    "offset": offset,
                    "feature": feature_name,
                    **result,
                })

    detailed_df = pd.DataFrame(detailed_rows)

    detailed_path = (
        OUTPUT_DIR / "feature_effects_by_snr.csv"
    )

    detailed_df.to_csv(
        detailed_path,
        index=False,
    )

    # Сводка по каждому типу признака.
    summary_df = (
        detailed_df
        .groupby("feature")
        .agg(
            mean_abs_cohen_d=("abs_cohen_d", "mean"),
            max_abs_cohen_d=("abs_cohen_d", "max"),
            mean_adjusted_auc=("adjusted_auc", "mean"),
            min_adjusted_auc=("adjusted_auc", "min"),
            max_adjusted_auc=("adjusted_auc", "max"),
        )
        .reset_index()
        .sort_values(
            "mean_abs_cohen_d",
            ascending=False,
        )
    )

    summary_path = (
        OUTPUT_DIR / "feature_effects_summary.csv"
    )

    summary_df.to_csv(
        summary_path,
        index=False,
    )

    # Отдельная таблица для главного признака amp_q25.
    amp_q25_df = detailed_df[
        detailed_df["feature"] == "amp_q25"
    ].copy()

    amp_q25_df.to_csv(
        OUTPUT_DIR / "amp_q25_analysis.csv",
        index=False,
    )

    # Усреднение эффекта по всем смещениям.
    offset_summary = (
        detailed_df
        .groupby(["feature", "offset"])
        .agg(
            mean_abs_cohen_d=("abs_cohen_d", "mean"),
            mean_adjusted_auc=("adjusted_auc", "mean"),
        )
        .reset_index()
    )

    offset_summary.to_csv(
        OUTPUT_DIR / "feature_offset_summary.csv",
        index=False,
    )

    print("\n=== ТОП-15 ПРИЗНАКОВ ===")

    for _, row in summary_df.head(15).iterrows():
        print(
            f"{row['feature']:<22} | "
            f"Mean |d|: {row['mean_abs_cohen_d']:.4f} | "
            f"Mean AUC: {row['mean_adjusted_auc']:.4f}"
        )

    print("\n=== AMP_Q25 ПО SNR ===")

    for level in levels:
        subset = amp_q25_df[
            amp_q25_df["snr"] == level
        ]

        mean_d = subset["abs_cohen_d"].mean()
        mean_auc = subset["adjusted_auc"].mean()

        print(
            f"SNR {int(level):+3d} dB | "
            f"Mean |d|: {mean_d:.4f} | "
            f"Mean AUC: {mean_auc:.4f}"
        )

    print("\n=== СОХРАНЕНИЕ ===")
    print(f"Все признаки: {detailed_path}")
    print(f"Сводка: {summary_path}")
    print(
        f"AMP_Q25: "
        f"{OUTPUT_DIR / 'amp_q25_analysis.csv'}"
    )
    print(
        f"Смещения: "
        f"{OUTPUT_DIR / 'feature_offset_summary.csv'}"
    )

    print("\nАнализ завершён.")


if __name__ == "__main__":
    main()
