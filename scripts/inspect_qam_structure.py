
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "dataset_split.npz"
)

LOG_DIR = PROJECT_ROOT / "logs"

CLASSES = {
    3: "QAM16",
    4: "QAM64",
}

TARGET_SNR = 18


def calculate_features(signals):
    i_values = signals[:, 0, :]
    q_values = signals[:, 1, :]

    amplitudes = np.sqrt(
        i_values**2 + q_values**2
    )

    phases = np.arctan2(
        q_values,
        i_values,
    )

    power = amplitudes**2

    centered_amp = (
        amplitudes
        - np.mean(amplitudes, axis=1, keepdims=True)
    )

    variance = np.mean(
        centered_amp**2,
        axis=1,
    )

    fourth_moment = np.mean(
        centered_amp**4,
        axis=1,
    )

    kurtosis = (
        fourth_moment
        / (variance**2 + 1e-12)
    ) - 3

    correlation = []

    for i, q in zip(i_values, q_values):
        if np.std(i) < 1e-12 or np.std(q) < 1e-12:
            correlation.append(0.0)
        else:
            correlation.append(
                np.corrcoef(i, q)[0, 1]
            )

    return {
        "rms": np.sqrt(np.mean(power, axis=1)),
        "mean_amplitude": np.mean(amplitudes, axis=1),
        "std_amplitude": np.std(amplitudes, axis=1),
        "p10": np.percentile(amplitudes, 10, axis=1),
        "p25": np.percentile(amplitudes, 25, axis=1),
        "p50": np.percentile(amplitudes, 50, axis=1),
        "p75": np.percentile(amplitudes, 75, axis=1),
        "p90": np.percentile(amplitudes, 90, axis=1),
        "amplitude_cv": (
            np.std(amplitudes, axis=1)
            / (np.mean(amplitudes, axis=1) + 1e-12)
        ),
        "amplitude_kurtosis": kurtosis,
        "mean_power": np.mean(power, axis=1),
        "std_power": np.std(power, axis=1),
        "mean_i": np.mean(i_values, axis=1),
        "mean_q": np.mean(q_values, axis=1),
        "std_i": np.std(i_values, axis=1),
        "std_q": np.std(q_values, axis=1),
        "iq_correlation": np.asarray(correlation),
        "mean_abs_phase": np.mean(np.abs(phases), axis=1),
    }


def analyze_class(X, y, snr, class_id, class_name, split_name):
    mask = (
        (y == class_id)
        & (snr == TARGET_SNR)
    )

    signals = X[mask]

    if len(signals) == 0:
        print(f"{class_name}: данные не найдены")
        return None

    features = calculate_features(signals)

    print(f"\n{class_name} | {split_name}")
    print(f"Количество сигналов: {len(signals)}")
    print(f"IQ-отсчётов: {signals.shape[0] * signals.shape[2]}")

    result = {
        "split": split_name,
        "class": class_name,
        "snr": TARGET_SNR,
        "signals": len(signals),
    }

    for name, values in features.items():
        mean = float(np.mean(values))
        std = float(np.std(values))

        result[f"{name}_mean"] = mean
        result[f"{name}_std"] = std

        print(
            f"{name:25} "
            f"mean={mean:.8f} "
            f"std={std:.8f}"
        )

    # Количество уникальных IQ-точек после округления.
    # Это вспомогательная характеристика, не число символов.
    rounded = np.round(
        signals.transpose(0, 2, 1).reshape(-1, 2),
        decimals=3,
    )

    unique_points = np.unique(
        rounded,
        axis=0,
    )

    result["unique_iq_points_rounded"] = len(unique_points)

    print(
        "Уникальных IQ-точек после округления: "
        f"{len(unique_points)}"
    )

    return result


def main():
    print("=== РАСШИРЕННЫЙ АНАЛИЗ QAM16 И QAM64 ===")
    print(f"Уровень SNR: +{TARGET_SNR} dB")

    if not DATASET_PATH.exists():
        raise FileNotFoundError(DATASET_PATH)

    LOG_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    all_results = []

    with np.load(
        DATASET_PATH,
        allow_pickle=False,
    ) as data:

        for split_name in ["train", "val", "test"]:
            X = data[f"X_{split_name}"]
            y = data[f"y_{split_name}"]
            snr = data[f"snr_{split_name}"]

            for class_id, class_name in CLASSES.items():
                result = analyze_class(
                    X,
                    y,
                    snr,
                    class_id,
                    class_name,
                    split_name,
                )

                if result is not None:
                    all_results.append(result)

    if all_results:
        output_path = (
            LOG_DIR / "qam_structure_analysis.csv"
        )

        columns = list(all_results[0].keys())

        with open(
            output_path,
            "w",
            encoding="utf-8",
        ) as file:
            file.write(",".join(columns) + "\n")

            for result in all_results:
                file.write(
                    ",".join(
                        str(result[column])
                        for column in columns
                    ) + "\n"
                )

        print(f"\nРезультаты сохранены: {output_path}")

    print("\n=== АНАЛИЗ ЗАВЕРШЁН ===")


if __name__ == "__main__":
    main()
