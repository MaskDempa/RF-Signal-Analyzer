
import csv
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "dataset_split.npz"
OUTPUT_PATH = PROJECT_ROOT / "logs" / "qam_phase_analysis.csv"

SNR_TARGET = 18

CLASSES = {
    3: "QAM16",
    4: "QAM64"
}


def extract_features(signals):
    """
    Извлекает амплитудные, фазовые и комплексные
    характеристики каждого IQ-сигнала.
    """

    results = []

    for signal in signals:
        i = signal[0].astype(np.float64)
        q = signal[1].astype(np.float64)

        z = i + 1j * q

        # Нормализация для анализа формы сигнала.
        rms = np.sqrt(np.mean(np.abs(z) ** 2)) + 1e-12
        zn = z / rms

        amplitude = np.abs(zn)

        # Фазовые переходы между соседними отсчётами.
        phase_diff = np.angle(
            zn[1:] * np.conj(zn[:-1])
        )

        abs_phase_diff = np.abs(phase_diff)

        # Комплексные приращения.
        dz = zn[1:] - zn[:-1]
        dz_abs = np.abs(dz)

        # Нормированные автокорреляции.
        autocorrelation = {}

        for lag in [1, 2, 4, 8]:
            correlation = np.mean(
                zn[lag:] * np.conj(zn[:-lag])
            )

            autocorrelation[f"corr_{lag}_real"] = correlation.real
            autocorrelation[f"corr_{lag}_imag"] = correlation.imag
            autocorrelation[f"corr_{lag}_abs"] = abs(correlation)

        # Комплексные моменты.
        moment_2 = np.mean(zn ** 2)
        moment_4 = np.mean(zn ** 4)

        features = {
            "amplitude_mean": np.mean(amplitude),
            "amplitude_std": np.std(amplitude),
            "amplitude_cv": np.std(amplitude) / (
                np.mean(amplitude) + 1e-12
            ),

            "phase_diff_mean": np.mean(phase_diff),
            "phase_diff_std": np.std(phase_diff),
            "phase_diff_abs_mean": np.mean(abs_phase_diff),
            "phase_diff_abs_std": np.std(abs_phase_diff),
            "phase_diff_p50": np.percentile(abs_phase_diff, 50),
            "phase_diff_p75": np.percentile(abs_phase_diff, 75),
            "phase_diff_p90": np.percentile(abs_phase_diff, 90),

            "phase_cos_mean": np.mean(np.cos(phase_diff)),
            "phase_sin_mean": np.mean(np.sin(phase_diff)),

            "delta_mean": np.mean(dz_abs),
            "delta_std": np.std(dz_abs),
            "delta_cv": np.std(dz_abs) / (
                np.mean(dz_abs) + 1e-12
            ),
            "delta_p50": np.percentile(dz_abs, 50),
            "delta_p75": np.percentile(dz_abs, 75),
            "delta_p90": np.percentile(dz_abs, 90),

            "moment_2_abs": abs(moment_2),
            "moment_4_abs": abs(moment_4),
            "moment_4_real": moment_4.real,
            "moment_4_imag": moment_4.imag,

            "amplitude_fourth_moment": np.mean(amplitude ** 4),
            "amplitude_kurtosis": (
                np.mean((amplitude - np.mean(amplitude)) ** 4)
                / (np.var(amplitude) ** 2 + 1e-12) - 3
            )
        }

        features.update(autocorrelation)

        results.append(features)

    return results


def cohens_d(a, b):
    variance_a = np.var(a, ddof=1)
    variance_b = np.var(b, ddof=1)

    pooled = np.sqrt((variance_a + variance_b) / 2)

    if pooled < 1e-12:
        return 0.0

    return (np.mean(a) - np.mean(b)) / pooled


def main():
    print("=== ФАЗОВЫЙ И КОМПЛЕКСНЫЙ АНАЛИЗ QAM ===")
    print(f"SNR: +{SNR_TARGET} dB")

    with np.load(DATASET_PATH, allow_pickle=False) as data:
        X = data["X_test"]
        y = data["y_test"]
        snr = data["snr_test"]

    mask = (
        (snr == SNR_TARGET)
        & np.isin(y, list(CLASSES.keys()))
    )

    X = X[mask]
    y = y[mask]

    print(f"\nВсего сигналов: {len(X)}")

    class_features = {}

    for class_id, class_name in CLASSES.items():
        signals = X[y == class_id]

        print(f"\nИзвлечение признаков: {class_name}")
        print(f"Количество сигналов: {len(signals)}")

        class_features[class_id] = extract_features(signals)

    feature_names = list(class_features[3][0].keys())

    results = []

    print("\n=== СРАВНЕНИЕ ПРИЗНАКОВ ===")

    for name in feature_names:
        a = np.array([
            item[name] for item in class_features[3]
        ])

        b = np.array([
            item[name] for item in class_features[4]
        ])

        d = cohens_d(a, b)

        results.append({
            "feature": name,
            "qam16_mean": float(np.mean(a)),
            "qam64_mean": float(np.mean(b)),
            "cohens_d": float(d),
            "abs_cohens_d": float(abs(d))
        })

        print(
            f"{name:28} "
            f"QAM16={np.mean(a): .6f} "
            f"QAM64={np.mean(b): .6f} "
            f"d={d: .4f}"
        )

    results.sort(
        key=lambda item: item["abs_cohens_d"],
        reverse=True
    )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(
        OUTPUT_PATH,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys()
        )
        writer.writeheader()
        writer.writerows(results)

    print("\n=== 10 НАИБОЛЕЕ РАЗЛИЧАЮЩИХ ПРИЗНАКОВ ===")

    for item in results[:10]:
        print(
            f"{item['feature']:28} "
            f"Cohen's d={item['cohens_d']:.4f}"
        )

    print("\n=== АНАЛИЗ ЗАВЕРШЁН ===")
    print(f"Результаты сохранены: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
