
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
TARGET_MEAN_AMPLITUDE = 1.0 / 128.0

CLASS_IDS = {
    "QAM16": 3,
    "QAM64": 4,
}


def describe(name, values):
    values = np.asarray(values, dtype=np.float64)

    print(f"\n{name}")
    print(f"  Min:    {np.min(values):.12f}")
    print(f"  P10:    {np.percentile(values, 10):.12f}")
    print(f"  P25:    {np.percentile(values, 25):.12f}")
    print(f"  Median: {np.median(values):.12f}")
    print(f"  P75:    {np.percentile(values, 75):.12f}")
    print(f"  P90:    {np.percentile(values, 90):.12f}")
    print(f"  Max:    {np.max(values):.12f}")
    print(f"  Mean:   {np.mean(values):.12f}")
    print(f"  Std:    {np.std(values):.12f}")


def inspect_class(signals, class_name):
    print("\n" + "=" * 60)
    print(class_name)
    print("=" * 60)

    signals = signals.astype(np.float64)

    i_values = signals[:, 0, :]
    q_values = signals[:, 1, :]

    amplitudes = np.sqrt(
        i_values**2 + q_values**2
    )

    # Характеристики каждого сигнала отдельно
    mean_amplitude = np.mean(amplitudes, axis=1)
    rms = np.sqrt(np.mean(amplitudes**2, axis=1))
    mean_power = np.mean(amplitudes**2, axis=1)
    peak_amplitude = np.max(amplitudes, axis=1)

    describe("Средняя амплитуда каждого сигнала", mean_amplitude)
    describe("RMS каждого сигнала", rms)
    describe("Средняя мощность каждого сигнала", mean_power)
    describe("Пиковая амплитуда каждого сигнала", peak_amplitude)

    close_count = np.count_nonzero(
        np.isclose(
            mean_amplitude,
            TARGET_MEAN_AMPLITUDE,
            atol=1e-7,
            rtol=0
        )
    )

    print("\nПроверка возможной нормализации:")
    print(
        f"Сигналов с mean amplitude около 1/128: "
        f"{close_count} из {len(signals)}"
    )

    print(
        f"Доля таких сигналов: "
        f"{close_count / len(signals) * 100:.2f}%"
    )


def main():
    print("=== ПРОВЕРКА НОРМАЛИЗАЦИИ ОТДЕЛЬНЫХ СИГНАЛОВ ===")

    if not DATASET_PATH.exists():
        raise FileNotFoundError(DATASET_PATH)

    with np.load(DATASET_PATH, allow_pickle=False) as data:

        for class_name, class_id in CLASS_IDS.items():

            for split_name in ("train", "val"):

                signals = data[f"X_{split_name}"]
                labels = data[f"y_{split_name}"]
                snr_values = data[f"snr_{split_name}"]

                mask = (
                    (labels == class_id)
                    & (snr_values == TARGET_SNR)
                )

                selected = signals[mask]

                print(
                    f"\nВыборка: {split_name}, "
                    f"класс: {class_name}, "
                    f"сигналов: {len(selected)}"
                )

                if len(selected) == 0:
                    print("Нет данных для проверки.")
                    continue

                inspect_class(selected, class_name)

    print("\n=== ПРОВЕРКА ЗАВЕРШЕНА ===")


if __name__ == "__main__":
    main()
