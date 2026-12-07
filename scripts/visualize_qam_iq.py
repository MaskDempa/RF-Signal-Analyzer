
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "data/processed/dataset_split.npz"

OUTPUT_DIR = PROJECT_ROOT / "logs/qam_visualizations"

SNR_LEVELS = [18, -10]
CLASSES = {
    3: "QAM16",
    4: "QAM64"
}


def main():
    print("=== QAM IQ VISUALIZATION ===")

    with np.load(DATASET_PATH, allow_pickle=False) as data:
        X = data["X_test"]
        y = data["y_test"]
        snr = data["snr_test"]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)

    fig, axes = plt.subplots(
        2, 2,
        figsize=(13, 11)
    )

    for row, snr_value in enumerate(SNR_LEVELS):
        for column, class_id in enumerate([3, 4]):
            ax = axes[row, column]

            mask = (
                (y == class_id)
                & (snr == snr_value)
            )

            indices = np.where(mask)[0]

            if len(indices) == 0:
                print(
                    f"Нет данных: {CLASSES[class_id]}, "
                    f"SNR={snr_value}"
                )
                continue

            index = rng.choice(indices)

            signal = X[index]

            i = signal[0].astype(np.float64)
            q = signal[1].astype(np.float64)

            z = i + 1j * q

            z = z - np.mean(z)

            power = np.mean(np.abs(z) ** 2)

            if power > 1e-12:
                z = z / np.sqrt(power)

            ax.scatter(
                z.real,
                z.imag,
                s=12,
                alpha=0.55
            )

            ax.set_title(
                f"{CLASSES[class_id]} | SNR={snr_value} dB"
            )

            ax.set_xlabel("I")
            ax.set_ylabel("Q")
            ax.grid(True)
            ax.set_aspect("equal", adjustable="datalim")

            print(
                f"{CLASSES[class_id]} | "
                f"SNR={snr_value} dB | "
                f"IQ samples={len(z)}"
            )

    fig.suptitle(
        "QAM16 vs QAM64 — IQ Constellations",
        fontsize=15
    )

    fig.tight_layout()

    output_path = OUTPUT_DIR / "qam_constellations.png"

    fig.savefig(
        output_path,
        dpi=180,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("\nГрафик сохранён:")
    print(output_path)


if __name__ == "__main__":
    main()
