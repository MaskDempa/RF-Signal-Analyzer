
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "dataset_split.npz"

CLASSES = {
    3: "QAM16",
    4: "QAM64"
}


def analyze_symbols(X, y, snr, class_id, class_name):
    mask = (y == class_id) & (snr == 18)
    signals = X[mask]

    # Комплексные IQ-сигналы
    iq = signals[:, 0, :] + 1j * signals[:, 1, :]

    # Предварительная оценка мощности
    power = np.mean(np.abs(iq) ** 2, axis=1)

    print(f"\n{'=' * 45}")
    print(class_name)
    print(f"Количество сигналов: {len(iq)}")
    print(f"Средняя мощность: {power.mean():.8f}")

    # Проверяем разные смещения выборки
    for offset in range(8):
        sampled = iq[:, offset::8].reshape(-1)

        amplitude = np.abs(sampled)

        print(f"\nСмещение {offset}:")
        print(f"Количество отсчётов: {len(sampled)}")
        print(
            f"Средняя амплитуда: "
            f"{amplitude.mean():.8f}"
        )
        print(
            f"Стандартное отклонение: "
            f"{amplitude.std():.8f}"
        )
        print(
            f"Медиана: "
            f"{np.median(amplitude):.8f}"
        )

        percentiles = np.percentile(
            amplitude,
            [10, 25, 50, 75, 90]
        )

        print(
            "Перцентили: "
            + ", ".join(
                f"{value:.6f}"
                for value in percentiles
            )
        )


def main():
    print("=== АНАЛИЗ ВЫБОРКИ QAM-СИМВОЛОВ ===")
    print("Проверка 8 возможных смещений")
    print("SNR = +18 dB")

    with np.load(DATASET_PATH, allow_pickle=False) as data:
        X = data["X_val"]
        y = data["y_val"]
        snr = data["snr_val"]

    for class_id, class_name in CLASSES.items():
        analyze_symbols(
            X,
            y,
            snr,
            class_id,
            class_name
        )

    print("\n=== АНАЛИЗ ЗАВЕРШЁН ===")


if __name__ == "__main__":
    main()
