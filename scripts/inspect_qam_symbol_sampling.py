
import sys
import csv
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "data/processed/dataset_split.npz"

OUTPUT_PATH = PROJECT_ROOT / "logs/qam_symbol_sampling.csv"

SNR_TARGET = 18
SAMPLES_PER_SYMBOL = 8
SAMPLES_PER_CLASS = 150


def estimate_rotation(z):
    """
    Оценивает фазовый поворот квадратного QAM-созвездия
    по четвертому моменту.
    """
    m40 = np.mean(z ** 4)

    if abs(m40) < 1e-12:
        return 0.0

    return np.angle(m40) / 4.0


def constellation_error(z, order):
    """
    Оценивает ошибку соответствия точек идеальному
    квадратному QAM-созвездию.

    order: 16 или 64.
    """
    side = int(np.sqrt(order))

    levels = np.arange(-(side - 1), side, 2, dtype=np.float64)

    rotation = estimate_rotation(z)
    rotated = z * np.exp(-1j * rotation)

    i_values = rotated.real
    q_values = rotated.imag

    def calculate_error(scale):
        i_nearest = levels[
            np.argmin(
                np.abs(i_values[:, None] - scale * levels[None, :]),
                axis=1
            )
        ]

        q_nearest = levels[
            np.argmin(
                np.abs(q_values[:, None] - scale * levels[None, :]),
                axis=1
            )
        ]

        error = (
            (i_values - scale * i_nearest) ** 2
            + (q_values - scale * q_nearest) ** 2
        )

        return np.mean(error)

    result = minimize_scalar(
        calculate_error,
        bounds=(0.005, 1.5),
        method="bounded"
    )

    return float(result.fun)


def analyze_offset(signal, offset):
    i = signal[0].astype(np.float64)
    q = signal[1].astype(np.float64)

    z = i + 1j * q

    # Предполагаемая символьная выборка
    symbols = z[offset::SAMPLES_PER_SYMBOL]

    if len(symbols) < 4:
        return None

    # Удаляем постоянную составляющую
    symbols = symbols - np.mean(symbols)

    power = np.mean(np.abs(symbols) ** 2)

    if power < 1e-12:
        return None

    # Нормализация
    symbols = symbols / np.sqrt(power)

    amplitude = np.abs(symbols)

    m20 = np.mean(symbols ** 2)
    m40 = np.mean(symbols ** 4)

    error16 = constellation_error(symbols, 16)
    error64 = constellation_error(symbols, 64)

    return {
        "offset": offset,
        "symbol_count": len(symbols),
        "amplitude_mean": float(np.mean(amplitude)),
        "amplitude_std": float(np.std(amplitude)),
        "amplitude_cv": float(
            np.std(amplitude) / (np.mean(amplitude) + 1e-12)
        ),
        "m20_abs": float(abs(m20)),
        "m40_abs": float(abs(m40)),
        "m40_real": float(m40.real),
        "qam16_error": error16,
        "qam64_error": error64,
        "error_difference": error16 - error64
    }


def main():
    print("=== QAM SYMBOL SAMPLING ANALYSIS ===")
    print(f"SNR: +{SNR_TARGET} dB")
    print(f"Samples per symbol hypothesis: {SAMPLES_PER_SYMBOL}")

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

    rng = np.random.default_rng(42)

    selected = []

    for class_id in [3, 4]:
        indices = np.where(y == class_id)[0]

        count = min(SAMPLES_PER_CLASS, len(indices))
        chosen = rng.choice(indices, size=count, replace=False)

        selected.extend(chosen.tolist())

    rows = []

    print("\nАнализ сигналов...")

    for number, index in enumerate(selected, start=1):
        signal = X[index]
        class_name = "QAM16" if y[index] == 3 else "QAM64"

        for offset in range(SAMPLES_PER_SYMBOL):
            result = analyze_offset(signal, offset)

            if result is None:
                continue

            result["class"] = class_name
            result["signal_index"] = int(index)

            rows.append(result)

        if number % 50 == 0:
            print(f"Обработано сигналов: {number}/{len(selected)}")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "class",
        "signal_index",
        "offset",
        "symbol_count",
        "amplitude_mean",
        "amplitude_std",
        "amplitude_cv",
        "m20_abs",
        "m40_abs",
        "m40_real",
        "qam16_error",
        "qam64_error",
        "error_difference"
    ]

    with open(
        OUTPUT_PATH,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print("\n=== СРЕДНИЕ РЕЗУЛЬТАТЫ ПО СМЕЩЕНИЯМ ===")

    for class_name in ["QAM16", "QAM64"]:
        print(f"\n{class_name}")

        class_rows = [
            row for row in rows
            if row["class"] == class_name
        ]

        for offset in range(SAMPLES_PER_SYMBOL):
            offset_rows = [
                row for row in class_rows
                if row["offset"] == offset
            ]

            if not offset_rows:
                continue

            error16 = np.mean([
                row["qam16_error"] for row in offset_rows
            ])

            error64 = np.mean([
                row["qam64_error"] for row in offset_rows
            ])

            amplitude_cv = np.mean([
                row["amplitude_cv"] for row in offset_rows
            ])

            print(
                f"Offset {offset} | "
                f"QAM16 error: {error16:.5f} | "
                f"QAM64 error: {error64:.5f} | "
                f"Amplitude CV: {amplitude_cv:.5f}"
            )

    print("\n=== АНАЛИЗ ЗАВЕРШЁН ===")
    print(f"Всего строк: {len(rows)}")
    print(f"Результаты: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
