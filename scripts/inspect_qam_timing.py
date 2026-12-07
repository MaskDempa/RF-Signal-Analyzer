
import csv
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "dataset_split.npz"
OUTPUT_PATH = PROJECT_ROOT / "logs" / "qam_timing_analysis.csv"

SNR_TARGET = 18
SAMPLES_PER_SYMBOL = 8

CLASSES = {
    3: "QAM16",
    4: "QAM64"
}


def extract_features(signals, offset):
    sampled = signals[:, :, offset::SAMPLES_PER_SYMBOL]

    i = sampled[:, 0, :]
    q = sampled[:, 1, :]

    amplitude = np.sqrt(i ** 2 + q ** 2)

    mean_amp = np.mean(amplitude, axis=1)
    std_amp = np.std(amplitude, axis=1)

    centered = amplitude - mean_amp[:, None]
    variance = np.mean(centered ** 2, axis=1)
    fourth = np.mean(centered ** 4, axis=1)

    kurtosis = fourth / (variance ** 2 + 1e-12) - 3

    return {
        "mean_amplitude": mean_amp,
        "std_amplitude": std_amp,
        "amplitude_cv": std_amp / (mean_amp + 1e-12),
        "p10": np.percentile(amplitude, 10, axis=1),
        "p25": np.percentile(amplitude, 25, axis=1),
        "p50": np.percentile(amplitude, 50, axis=1),
        "p75": np.percentile(amplitude, 75, axis=1),
        "p90": np.percentile(amplitude, 90, axis=1),
        "kurtosis": kurtosis
    }


def cohens_d(a, b):
    variance_a = np.var(a, ddof=1)
    variance_b = np.var(b, ddof=1)

    pooled = np.sqrt((variance_a + variance_b) / 2)

    if pooled < 1e-12:
        return 0.0

    return (np.mean(a) - np.mean(b)) / pooled


def main():
    print("=== АНАЛИЗ ВРЕМЕННОГО СМЕЩЕНИЯ QAM ===")
    print(f"SNR: +{SNR_TARGET} dB")
    print(f"Отсчётов на символ: {SAMPLES_PER_SYMBOL}")

    with np.load(DATASET_PATH, allow_pickle=False) as data:
        X = data["X_test"]
        y = data["y_test"]
        snr = data["snr_test"]

    mask = (snr == SNR_TARGET) & np.isin(y, [3, 4])

    X = X[mask].astype(np.float32)
    y = y[mask]

    print(f"\nВсего сигналов: {len(X)}")

    results = []

    for offset in range(SAMPLES_PER_SYMBOL):
        print(f"\n{'=' * 55}")
        print(f"ВРЕМЕННОЕ СМЕЩЕНИЕ: {offset}")
        print(f"{'=' * 55}")

        class_features = {}

        for class_id, class_name in CLASSES.items():
            class_signals = X[y == class_id]

            features = extract_features(
                class_signals,
                offset
            )

            class_features[class_id] = features

            print(f"\n{class_name}: {len(class_signals)} сигналов")

            for name, values in features.items():
                print(
                    f"{name:20} "
                    f"mean={np.mean(values):.8f} "
                    f"std={np.std(values):.8f}"
                )

        for feature_name in class_features[3]:
            a = class_features[3][feature_name]
            b = class_features[4][feature_name]

            d = cohens_d(a, b)

            results.append({
                "offset": offset,
                "feature": feature_name,
                "qam16_mean": float(np.mean(a)),
                "qam64_mean": float(np.mean(b)),
                "cohens_d": float(d),
                "abs_cohens_d": float(abs(d))
            })

            print(
                f"\nРазличие {feature_name}: "
                f"Cohen's d = {d:.4f}"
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

    ranked = sorted(
        results,
        key=lambda item: item["abs_cohens_d"],
        reverse=True
    )

    print("\n=== ПЯТЬ НАИБОЛЕЕ РАЗЛИЧАЮЩИХ ПРИЗНАКОВ ===")

    for item in ranked[:5]:
        print(
            f"Смещение {item['offset']} | "
            f"{item['feature']} | "
            f"Cohen's d={item['cohens_d']:.4f}"
        )

    print("\n=== АНАЛИЗ ЗАВЕРШЁН ===")
    print(f"Результаты: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
