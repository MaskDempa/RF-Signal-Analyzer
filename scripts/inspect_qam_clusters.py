
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "dataset_split.npz"

CLASSES = {
    3: "QAM16",
    4: "QAM64"
}


def analyze_class(X, y, snr, class_id, class_name):
    mask = (y == class_id) & (snr == 18)
    signals = X[mask]

    # Объединяем IQ-отсчёты
    i_values = signals[:, 0, :].reshape(-1)
    q_values = signals[:, 1, :].reshape(-1)

    print(f"\n{'=' * 45}")
    print(class_name)
    print(f"Количество IQ-отсчётов: {len(i_values)}")

    # Координаты IQ
    points = np.column_stack((i_values, q_values))

    # Квантуем координаты для поиска повторяющихся областей
    rounded = np.round(points, decimals=3)

    unique, counts = np.unique(
        rounded,
        axis=0,
        return_counts=True
    )

    order = np.argsort(counts)[::-1]

    print("\n15 наиболее часто встречающихся областей IQ:")

    for index in order[:15]:
        print(
            f"I={unique[index, 0]: .4f} "
            f"Q={unique[index, 1]: .4f} "
            f"Количество={counts[index]}"
        )

    # Количество уникальных координат
    print(
        f"\nУникальных координат после округления: "
        f"{len(unique)}"
    )

    # Распределение по осям
    print("\nСтатистика координат:")

    for name, values in [
        ("I", i_values),
        ("Q", q_values)
    ]:
        print(
            f"{name}: "
            f"min={values.min():.6f}, "
            f"max={values.max():.6f}, "
            f"std={values.std():.6f}"
        )


def main():
    print("=== АНАЛИЗ IQ-СТРУКТУРЫ QAM ===")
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
