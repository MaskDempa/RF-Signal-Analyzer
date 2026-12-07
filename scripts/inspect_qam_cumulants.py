
import csv
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "dataset_split.npz"
OUTPUT_PATH = PROJECT_ROOT / "logs" / "qam_cumulant_analysis.csv"

SNR_TARGET = 18


def extract_features(signal):
    i = signal[0].astype(np.float64)
    q = signal[1].astype(np.float64)

    z = i + 1j * q

    # Нормировка по средней мощности.
    power = np.mean(np.abs(z) ** 2)

    if power < 1e-12:
        raise ValueError("Обнаружен сигнал с нулевой мощностью")

    z = z / np.sqrt(power)

    m20 = np.mean(z ** 2)
    m40 = np.mean(z ** 4)

    p20 = np.mean(np.abs(z) ** 2)
    p40 = np.mean(np.abs(z) ** 4)

    # Кумулянты четвёртого порядка.
    c40 = m40 - 3 * (m20 ** 2)
    c42 = p40 - abs(m20) ** 2 - 2 * (p20 ** 2)

    # Дополнительные нормированные моменты.
    features = {
        "m20_abs": abs(m20),
        "m40_abs": abs(m40),
        "m40_real": m40.real,
        "m40_imag": m40.imag,

        "c40_abs": abs(c40),
        "c40_real": c40.real,
        "c40_imag": c40.imag,

        "c42": c42,

        "p40": p40,
        "normalized_amplitude_kurtosis": p40 / (p20 ** 2),

        "c40_normalized": abs(c40) / (p20 ** 2),
        "c42_normalized": c42 / (p20 ** 2)
    }

    return features


def cohens_d(a, b):
    variance_a = np.var(a, ddof=1)
    variance_b = np.var(b, ddof=1)

    pooled = np.sqrt((variance_a + variance_b) / 2)

    if pooled < 1e-12:
        return 0.0

    return (np.mean(a) - np.mean(b)) / pooled


def main():
    print("=== АНАЛИЗ КУМУЛЯНТОВ QAM16 / QAM64 ===")
    print(f"SNR: +{SNR_TARGET} dB")

    with np.load(DATASET_PATH, allow_pickle=False) as data:
        X = data["X_test"]
        y = data["y_test"]
        snr = data["snr_test"]

    mask = (
        (snr == SNR_TARGET)
        & np.isin(y, [3, 4])
    )

    X = X[mask]
    y = y[mask]

    print(f"\nВсего сигналов: {len(X)}")

    class_features = {}

    for class_id, class_name in [(3, "QAM16"), (4, "QAM64")]:
        signals = X[y == class_id]

        class_features[class_id] = [
            extract_features(signal)
            for signal in signals
        ]

        print(
            f"{class_name}: "
            f"{len(class_features[class_id])} сигналов"
        )

    feature_names = list(class_features[3][0].keys())

    results = []

    print("\n=== СРАВНЕНИЕ КУМУЛЯНТОВ ===")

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
            f"{name:32} "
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

    print("\n=== РЕЙТИНГ ПРИЗНАКОВ ===")

    for item in results:
        print(
            f"{item['feature']:32} "
            f"Cohen's d={item['cohens_d']:.4f}"
        )

    print("\n=== ПРОВЕРКА ФАЗОВОЙ ИНВАРИАНТНОСТИ ===")

    test_signal = X[0]
    z = test_signal[0] + 1j * test_signal[1]

    z = z / (np.sqrt(np.mean(np.abs(z) ** 2)) + 1e-12)

    original_m40 = np.mean(z ** 4)
    original_c40 = original_m40 - 3 * np.mean(z ** 2) ** 2

    for angle in [0, 30, 60, 90, 120]:
        rotated = z * np.exp(1j * np.deg2rad(angle))

        m40 = np.mean(rotated ** 4)
        c40 = m40 - 3 * np.mean(rotated ** 2) ** 2

        print(
            f"Поворот {angle:3}° | "
            f"|M40|={abs(m40):.8f} | "
            f"|C40|={abs(c40):.8f}"
        )

    print("\n=== АНАЛИЗ ЗАВЕРШЁН ===")
    print(f"Результаты: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
