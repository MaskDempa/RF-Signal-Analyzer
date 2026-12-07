
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "dataset_split.npz"

CLASSES = {
    3: "QAM16",
    4: "QAM64"
}


def calculate_autocorrelation(signal, max_lag=32):
    signal = signal - np.mean(signal)

    result = []

    for lag in range(max_lag + 1):
        first = signal[:len(signal) - lag] if lag else signal
        second = signal[lag:] if lag else signal

        correlation = np.mean(
            first * np.conj(second)
        )

        result.append(correlation)

    result = np.asarray(result)

    if abs(result[0]) > 0:
        result = result / result[0]

    return result


def analyze_class(X, y, snr, class_id, class_name):
    mask = (y == class_id) & (snr == 18)
    signals = X[mask]

    iq = (
        signals[:, 0, :]
        + 1j * signals[:, 1, :]
    )

    correlations = []

    for signal in iq:
        correlations.append(
            calculate_autocorrelation(signal)
        )

    correlations = np.asarray(correlations)

    mean_real = np.mean(correlations.real, axis=0)
    mean_imag = np.mean(correlations.imag, axis=0)
    mean_abs = np.mean(np.abs(correlations), axis=0)

    print(f"\n{'=' * 45}")
    print(class_name)

    print("\nСредняя нормированная автокорреляция:")

    for lag in range(len(mean_abs)):
        print(
            f"Lag {lag:2}: "
            f"Real={mean_real[lag]: .6f} "
            f"Imag={mean_imag[lag]: .6f} "
            f"Abs={mean_abs[lag]: .6f}"
        )


def main():
    print("=== АВТОКОРРЕЛЯЦИЯ QAM16 И QAM64 ===")
    print("SNR = +18 dB")

    with np.load(DATASET_PATH, allow_pickle=False) as data:
        X = data["X_val"]
        y = data["y_val"]
        snr = data["snr_val"]

    for class_id, class_name in CLASSES.items():
        analyze_class(
            X,
            y,
            snr,
            class_id,
            class_name
        )

    print("\n=== АНАЛИЗ ЗАВЕРШЁН ===")


if __name__ == "__main__":
    main()
