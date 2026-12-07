
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rf_analyzer.ml.dataset import load_dataset


def main():
    print("=== СРАВНЕНИЕ QAM16 И QAM64 ===")

    signals, labels, snr_values, class_names = load_dataset()

    target_snr = 18

    for class_name in ["QAM16", "QAM64"]:
        class_id = class_names.index(class_name)

        mask = (
            (labels == class_id)
            & (snr_values == target_snr)
        )

        selected = signals[mask]

        # Амплитуда каждого IQ-отсчёта
        amplitude = np.sqrt(
            selected[:, 0, :] ** 2
            + selected[:, 1, :] ** 2
        )

        # Мощность каждого отдельного сигнала
        power = np.mean(
            selected[:, 0, :] ** 2
            + selected[:, 1, :] ** 2,
            axis=1
        )

        print(f"\n{class_name}")
        print(f"Количество сигналов: {len(selected)}")

        print(
            "Средняя мощность: "
            f"{np.mean(power):.8f}"
        )

        print(
            "Медианная мощность: "
            f"{np.median(power):.8f}"
        )

        print(
            "Средняя амплитуда: "
            f"{np.mean(amplitude):.8f}"
        )

        print(
            "Амплитуда (10-й процентиль): "
            f"{np.percentile(amplitude, 10):.8f}"
        )

        print(
            "Амплитуда (50-й процентиль): "
            f"{np.percentile(amplitude, 50):.8f}"
        )

        print(
            "Амплитуда (90-й процентиль): "
            f"{np.percentile(amplitude, 90):.8f}"
        )

        print(
            "Максимальная амплитуда: "
            f"{np.max(amplitude):.8f}"
        )

    print("\n=== ПРОВЕРКА ЗАВЕРШЕНА ===")


if __name__ == "__main__":
    main()
