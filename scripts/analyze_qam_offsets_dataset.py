
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "dataset_split.npz"
OUTPUT_DIR = PROJECT_ROOT / "logs" / "qam_offset_analysis"

SNR_TARGET = 18
QAM16_ID = 3
QAM64_ID = 4
SAMPLES_PER_SYMBOL = 8
EXPECTED_POINTS = 16


def calculate_features(iq):
    """Вычисляет признаки для одного набора IQ-отсчётов."""

    eps = 1e-12
    z = iq[0].astype(np.float64) + 1j * iq[1].astype(np.float64)

    amplitude = np.abs(z)
    rms = np.sqrt(np.mean(amplitude ** 2)) + eps

    # Нормализация уменьшает влияние различий общей мощности.
    zn = z / rms
    amp = np.abs(zn)

    amp_mean = np.mean(amp)
    amp_std = np.std(amp)

    centered = zn - np.mean(zn)
    centered_rms = np.sqrt(np.mean(np.abs(centered) ** 2)) + eps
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

    # Последовательные разности между выбранными отсчётами.
    delta = np.diff(zc)

    phase_unit = zn / (np.abs(zn) + eps)

    # Центральные моменты амплитуды.
    amp_centered = amp - amp_mean
    amp_skew = np.mean(amp_centered ** 3) / (amp_std ** 3 + eps)
    amp_kurtosis = (
        np.mean(amp_centered ** 4) / (amp_std ** 4 + eps) - 3.0
    )

    return {
        "amp_mean": amp_mean,
        "amp_std": amp_std,
        "amp_cv": amp_std / (amp_mean + eps),
        "amp_skew": amp_skew,
        "amp_kurtosis": amp_kurtosis,
        "amp_q25": np.quantile(amp, 0.25),
        "amp_q50": np.quantile(amp, 0.50),
        "amp_q75": np.quantile(amp, 0.75),
        "phase_coherence": np.abs(np.mean(phase_unit)),
        "m20_abs": np.abs(m20),
        "m40_abs": np.abs(m40),
        "c40_abs": np.abs(c40),
        "c42_real": np.real(c42),
        "iq_correlation": iq_corr,
        "delta_mean": np.mean(np.abs(delta)),
        "delta_std": np.std(np.abs(delta)),
    }


def cohens_d(class_a, class_b):
    """Абсолютная величина стандартизированного различия средних."""

    a = np.asarray(class_a, dtype=np.float64)
    b = np.asarray(class_b, dtype=np.float64)

    pooled_variance = (
        (len(a) - 1) * np.var(a, ddof=1)
        + (len(b) - 1) * np.var(b, ddof=1)
    ) / (len(a) + len(b) - 2)

    pooled_std = np.sqrt(pooled_variance)

    if pooled_std < 1e-12:
        return 0.0

    return (np.mean(b) - np.mean(a)) / pooled_std


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=== QAM OFFSET ANALYSIS ON VALIDATION DATA ===")
    print(f"Загрузка: {DATASET_PATH}")

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Не найден файл датасета: {DATASET_PATH}"
        )

    data = np.load(DATASET_PATH, allow_pickle=False)

    X = data["X_val"]
    y = data["y_val"]
    snr = data["snr_val"]

    class_names = [str(x) for x in data["class_names"]]

    print(f"Размер X_val: {X.shape}")
    print(f"Классы: {class_names}")

    mask = (
        (snr == SNR_TARGET)
        & np.isin(y, [QAM16_ID, QAM64_ID])
    )

    X_selected = X[mask]
    y_selected = y[mask]

    count_16 = int(np.sum(y_selected == QAM16_ID))
    count_64 = int(np.sum(y_selected == QAM64_ID))

    print(f"\nSNR: {SNR_TARGET} dB")
    print(f"QAM16: {count_16}")
    print(f"QAM64: {count_64}")
    print(f"Всего: {len(y_selected)}")

    if count_16 < 2 or count_64 < 2:
        raise RuntimeError(
            "Недостаточно сигналов одного из классов."
        )

    if X_selected.shape[1:] != (2, 128):
        raise ValueError(
            f"Неожиданная форма сигнала: {X_selected.shape[1:]}"
        )

    all_results = []

    for offset in range(SAMPLES_PER_SYMBOL):
        print(f"\nОбработка Offset {offset}...")

        for index, (signal, label) in enumerate(
            zip(X_selected, y_selected)
        ):
            selected_iq = signal[:, offset::SAMPLES_PER_SYMBOL]

            if selected_iq.shape[1] != EXPECTED_POINTS:
                raise ValueError(
                    f"Offset {offset}: получено "
                    f"{selected_iq.shape[1]} точек вместо "
                    f"{EXPECTED_POINTS}"
                )

            features = calculate_features(selected_iq)

            row = {
                "offset": offset,
                "class_id": int(label),
                "class_name": class_names[int(label)],
                "signal_index": index,
            }
            row.update(features)
            all_results.append(row)

    features_df = pd.DataFrame(all_results)

    features_path = OUTPUT_DIR / "qam_offset_features.csv"
    features_df.to_csv(features_path, index=False)

    print(f"\nПризнаки сохранены: {features_path}")

    feature_columns = [
        column
        for column in features_df.columns
        if column not in {
            "offset",
            "class_id",
            "class_name",
            "signal_index",
        }
    ]

    results = []

    for offset in range(SAMPLES_PER_SYMBOL):
        offset_df = features_df[
            features_df["offset"] == offset
        ]

        class_16 = offset_df[
            offset_df["class_id"] == QAM16_ID
        ]
        class_64 = offset_df[
            offset_df["class_id"] == QAM64_ID
        ]

        for feature in feature_columns:
            values_16 = class_16[feature].to_numpy()
            values_64 = class_64[feature].to_numpy()

            combined = np.concatenate([values_16, values_64])
            labels = np.concatenate([
                np.zeros(len(values_16), dtype=int),
                np.ones(len(values_64), dtype=int),
            ])

            valid = np.isfinite(combined)
            combined = combined[valid]
            labels = labels[valid]

            if len(np.unique(labels)) < 2:
                auc = 0.5
            else:
                auc = roc_auc_score(labels, combined)

            d = cohens_d(values_16, values_64)

            results.append({
                "offset": offset,
                "feature": feature,
                "mean_qam16": np.nanmean(values_16),
                "mean_qam64": np.nanmean(values_64),
                "cohens_d": d,
                "abs_cohens_d": abs(d),
                "auc": auc,
                "auc_separation": abs(auc - 0.5),
            })

    results_df = pd.DataFrame(results)

    results_path = OUTPUT_DIR / "qam_offset_comparison.csv"
    results_df.to_csv(results_path, index=False)

    summary = (
        results_df.groupby("offset")
        .agg(
            mean_abs_d=("abs_cohens_d", "mean"),
            median_abs_d=("abs_cohens_d", "median"),
            max_abs_d=("abs_cohens_d", "max"),
            mean_auc_separation=("auc_separation", "mean"),
        )
        .reset_index()
        .sort_values("mean_abs_d", ascending=False)
    )

    summary_path = OUTPUT_DIR / "qam_offset_summary.csv"
    summary.to_csv(summary_path, index=False)

    print("\n=== СРАВНЕНИЕ ВРЕМЕННЫХ СМЕЩЕНИЙ ===")
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n=== ПЯТЬ ЛУЧШИХ ПРИЗНАКОВ ДЛЯ КАЖДОГО OFFSET ===")

    for offset in range(SAMPLES_PER_SYMBOL):
        top = (
            results_df[results_df["offset"] == offset]
            .sort_values("abs_cohens_d", ascending=False)
            .head(5)
        )

        print(f"\nOffset {offset}:")
        for _, row in top.iterrows():
            print(
                f"  {row['feature']:<22} "
                f"| d={row['cohens_d']:+.4f} "
                f"| AUC={row['auc']:.4f}"
            )

    # Тепловая карта абсолютных размеров эффекта.
    heatmap = results_df.pivot(
        index="feature",
        columns="offset",
        values="abs_cohens_d",
    )

    plt.figure(figsize=(12, 9))
    plt.imshow(
        heatmap.values,
        aspect="auto",
        interpolation="nearest",
    )
    plt.colorbar(label="Абсолютный Cohen's d")

    plt.xticks(
        range(len(heatmap.columns)),
        heatmap.columns,
    )
    plt.yticks(
        range(len(heatmap.index)),
        heatmap.index,
    )

    plt.xlabel("Временное смещение (Offset)")
    plt.ylabel("Признак")
    plt.title(
        "Различимость QAM16 и QAM64 "
        "по признакам при разных Offset (SNR +18 dB)"
    )

    plt.tight_layout()

    plot_path = OUTPUT_DIR / "qam_offset_heatmap.png"
    plt.savefig(plot_path, dpi=160)
    plt.close()

    print("\n=== ГОТОВО ===")
    print(f"Сводка: {summary_path}")
    print(f"Подробные результаты: {results_path}")
    print(f"Тепловая карта: {plot_path}")


if __name__ == "__main__":
    main()
