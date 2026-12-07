
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rf_analyzer.ml.model import RFSignalCNN


DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "dataset_split.npz"
MODEL_PATH = PROJECT_ROOT / "models" / "best_model.pt"
OUTPUT_PATH = PROJECT_ROOT / "logs" / "class_snr_accuracy.csv"


def main():
    print("=== ТОЧНОСТЬ КЛАССИФИКАЦИИ ПО КЛАССАМ И SNR ===")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    with np.load(DATASET_PATH, allow_pickle=False) as data:
        X_test = data["X_test"]
        y_test = data["y_test"]
        snr_test = data["snr_test"]
        class_names = data["class_names"].tolist()

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=True
    )

    model = RFSignalCNN(
        num_classes=len(class_names)
    ).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    predictions = []

    with torch.no_grad():
        for start in range(0, len(X_test), 256):
            batch = torch.from_numpy(
                X_test[start:start + 256]
            ).float().to(device)

            outputs = model(batch)
            predictions.extend(
                outputs.argmax(dim=1).cpu().numpy()
            )

    predictions = np.asarray(predictions)
    snr_levels = sorted(np.unique(snr_test))

    matrix = np.zeros(
        (len(class_names), len(snr_levels)),
        dtype=np.float64
    )

    print("\nТочность по классам и SNR (%):\n")

    header = f"{'Класс':>8} | " + " | ".join(
        f"{snr:>4}" for snr in snr_levels
    )

    print(header)
    print("-" * len(header))

    for class_id, class_name in enumerate(class_names):
        values = []

        for column, snr in enumerate(snr_levels):
            mask = (
                (y_test == class_id)
                & (snr_test == snr)
            )

            accuracy = np.mean(
                predictions[mask] == y_test[mask]
            ) * 100

            matrix[class_id, column] = accuracy
            values.append(f"{accuracy:4.0f}")

        print(
            f"{class_name:>8} | "
            + " | ".join(values)
        )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(OUTPUT_PATH, "w", encoding="utf-8-sig") as file:
        file.write("Class," + ",".join(map(str, snr_levels)) + "\n")

        for class_name, row in zip(class_names, matrix):
            file.write(
                class_name + ","
                + ",".join(f"{value:.2f}" for value in row)
                + "\n"
            )

    print(f"\nТаблица сохранена: {OUTPUT_PATH}")
    print("\n=== АНАЛИЗ ЗАВЕРШЁН ===")


if __name__ == "__main__":
    main()
