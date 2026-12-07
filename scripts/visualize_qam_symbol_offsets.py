
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "data/processed/dataset_split.npz"

OUTPUT_DIR = PROJECT_ROOT / "logs/qam_visualizations"

SNR_TARGET = 18
SAMPLES_PER_SYMBOL = 8

CLASS_NAMES = {
    3: "QAM16",
    4: "QAM64"
}


def main():
    print("=== QAM SYMBOL OFFSETS VISUALIZATION ===")

    with np.load(DATASET_PATH, allow_pickle=False) as data:
        X = data["X_test"]
        y = data["y_test"]
        snr = data["snr_test"]

    rng = np.random.default_rng(42)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 2 строки и 8 столбцов
    fig, axes = plt.subplots(
        2, 8,
        figsize=(20, 8)
    )

    for row, class_id in enumerate([3, 4]):

        mask = (
            (y == class_id)
            & (snr == SNR_TARGET)
        )

        indices = np.where(mask)[0]

        if len(indices) == 0:
            print(f"Нет данных для {CLASS_NAMES[class_id]}")
            continue

        index = rng.choice(indices)

        signal = X[index]

        z = (
            signal[0].astype(np.float64)
            + 1j * signal[1].astype(np.float64)
        )

        rms = np.sqrt(np.mean(np.abs(z) ** 2))

        if rms > 1e-12:
            z = z / rms

        print(
            f"{CLASS_NAMES[class_id]}: "
            f"128 исходных отсчётов"
        )

        for offset in range(SAMPLES_PER_SYMBOL):

            ax = axes[row, offset]

            symbols = z[offset::SAMPLES_PER_SYMBOL]

            ax.scatter(
                symbols.real,
                symbols.imag,
                s=45,
                alpha=0.8
            )

            ax.axhline(0, linewidth=0.6)
            ax.axvline(0, linewidth=0.6)

            ax.set_title(
                f"{CLASS_NAMES[class_id]} | Offset {offset}"
            )

            ax.set_xlabel("I")
            ax.set_ylabel("Q")

            ax.grid(True)
            ax.set_aspect("equal", adjustable="datalim")

            print(
                f"  Offset {offset}: "
                f"{len(symbols)} точек"
            )

    fig.suptitle(
        "QAM16 / QAM64 — Symbol Sampling at +18 dB",
        fontsize=15
    )

    fig.tight_layout()

    output_path = OUTPUT_DIR / "qam_symbol_offsets.png"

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
