
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "dataset_split.npz"
)

TARGET_SNR = 18

CLASS_IDS = {
    "QAM16": 3,
    "QAM64": 4,
}


def calculate_statistics(signals):
    """Вычисляет характеристики IQ-сигналов."""

    signals = signals.astype(np.float64)

    i_values = signals[:, 0, :]
    q_values = signals[:, 1, :]

    amplitudes = np.sqrt(i_values**2 + q_values**2)

    # Характеристики каждого отдельного сигнала
    signal_power = np.mean(
        i_values**2 + q_values**2,
        axis=1
    )

    signal_rms = np.sqrt(signal_power)

    return {
        "I mean": np.mean(i_values),
        "Q mean": np.mean(q_values),

        "I std": np.std(i_values),
        "Q std": np.std(q_values),

        "I min": np.min(i_values),
        "I max": np.max(i_values),

        "Q min": np.min(q_values),
        "Q max": np.max(q_values),

        "Amplitude mean": np.mean(amplitudes),
        "Amplitude std": np.std(amplitudes),

        "Amplitude P10": np.percentile(amplitudes, 10),
        "Amplitude P25": np.percentile(amplitudes, 25),
        "Amplitude P50": np.percentile(amplitudes, 50),
        "Amplitude P75": np.percentile(amplitudes, 75),
        "Amplitude P90": np.percentile(amplitudes, 90),

        "Power mean": np.mean(signal_power),
        "Power std": np.std(signal_power),

        "RMS mean": np.mean(signal_rms),
        "RMS std": np.std(signal_rms),

        "Signal count": len(signals),
        "Non-finite values": np.count_nonzero(
            ~np.isfinite(signals)
        ),
    }


def print_statistics(title, signals):
    stats = calculate_statistics(signals)

    print(f"\n{title}")
    print("-" * 55)

    for name, value in stats.items():
        if isinstance(value, (int, np.integer)):
            print(f"{name:25}: {value}")
        else:
            print(f"{name:25}: {value:.10f}")


def inspect_split(data, split_name):
    print("\n" + "=" * 65)
    print(f"ПРОВЕРКА: {split_name.upper()}")
    print("=" * 65)

    signals = data[f"X_{split_name}"]
    labels = data[f"y_{split_name}"]
    snr_values = data[f"snr_{split_name}"]

    print(f"Форма массива: {signals.shape}")
    print(f"Тип данных: {signals.dtype}")
    print(f"Целевой SNR: {TARGET_SNR} dB")

    for class_name, class_id in CLASS_IDS.items():

        mask = (
            (labels == class_id)
            & (snr_values == TARGET_SNR)
        )

        class_signals = signals[mask]

        if len(class_signals) == 0:
            print(
                f"\nВНИМАНИЕ: {class_name} "
                f"при SNR={TARGET_SNR} не найден."
            )
            continue

        print_statistics(
            f"{class_name} | SNR={TARGET_SNR} dB",
            class_signals
        )


def main():
    print("=== ДИАГНОСТИКА ВХОДНЫХ ДАННЫХ QAM ===")

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Датасет не найден: {DATASET_PATH}"
        )

    with np.load(DATASET_PATH, allow_pickle=False) as data:

        print("\nКлассы:", data["class_names"].tolist())

        inspect_split(data, "train")
        inspect_split(data, "val")

    print("\n=== ДИАГНОСТИКА ЗАВЕРШЕНА ===")


if __name__ == "__main__":
    main()
