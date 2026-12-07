
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "dataset_split.npz"

SAMPLES_PER_CLASS = 100
SNR_TARGET = 18

CLASSES = {
    3: "QAM16",
    4: "QAM64"
}


def main():
    print("=== СОЗВЕЗДИЯ QAM16 И QAM64 ===")

    with np.load(DATASET_PATH, allow_pickle=False) as data:
        X = data["X_val"]
        y = data["y_val"]
        snr = data["snr_val"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    rng = np.random.default_rng(42)

    for ax, (class_id, class_name) in zip(
        axes, CLASSES.items()
    ):
        mask = (y == class_id) & (snr == SNR_TARGET)
        signals = X[mask]

        if len(signals) == 0:
            print(f"{class_name}: данные не найдены")
            continue

        count = min(SAMPLES_PER_CLASS, len(signals))
        indices = rng.choice(
            len(signals),
            size=count,
            replace=False
        )

        selected = signals[indices]

        i_values = selected[:, 0, :].reshape(-1)
        q_values = selected[:, 1, :].reshape(-1)

        ax.scatter(
            i_values,
            q_values,
            s=5,
            alpha=0.25
        )

        ax.set_title(
            f"{class_name}, SNR = +18 dB"
        )
        ax.set_xlabel("I")
        ax.set_ylabel("Q")
        ax.grid(True)
        ax.axis("equal")

        print(
            f"{class_name}: отображено "
            f"{count} сигналов, "
            f"{count * 128} IQ-отсчётов"
        )

    plt.tight_layout()

    output_path = (
        PROJECT_ROOT / "logs" / "qam_constellation.png"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    plt.savefig(
        output_path,
        dpi=150,
        bbox_inches="tight"
    )

    print(f"\nГрафик сохранён: {output_path}")

    plt.show()


if __name__ == "__main__":
    main()
