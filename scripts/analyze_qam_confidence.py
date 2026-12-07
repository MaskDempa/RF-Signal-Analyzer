
import sys
import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rf_analyzer.ml.model import RFSignalCNN


DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "dataset_split.npz"
MODEL_PATH = PROJECT_ROOT / "models" / "qam_binary_best.pt"
OUTPUT_PATH = PROJECT_ROOT / "logs" / "qam_binary_confidence.csv"

CLASS_NAMES = ["QAM16", "QAM64"]
BATCH_SIZE = 512


def main():
    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=== АНАЛИЗ УВЕРЕННОСТИ QAM-МОДЕЛИ ===")
    print(f"Устройство: {device}")

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=device,
        weights_only=True
    )

    model = RFSignalCNN(num_classes=2).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    with np.load(DATASET_PATH, allow_pickle=False) as data:
        X = data["X_test"]
        y = data["y_test"]
        snr = data["snr_test"]

    mask = np.isin(y, [3, 4])

    X = X[mask].astype(np.float32)
    y = np.where(y[mask] == 3, 0, 1)
    snr = snr[mask]

    probabilities = []

    with torch.no_grad():
        for start in range(0, len(X), BATCH_SIZE):
            batch = torch.from_numpy(
                X[start:start + BATCH_SIZE]
            ).to(device)

            logits = model(batch)
            probs = F.softmax(logits, dim=1)

            probabilities.append(probs.cpu().numpy())

    probabilities = np.concatenate(probabilities)

    predictions = probabilities.argmax(axis=1)
    confidence = probabilities.max(axis=1)

    correct = predictions == y

    print("\n=== ОБЩИЕ РЕЗУЛЬТАТЫ ===")

    for class_id, class_name in enumerate(CLASS_NAMES):
        class_mask = y == class_id

        print(f"\n{class_name}")
        print(
            "Средняя вероятность своего класса:",
            f"{probabilities[class_mask, class_id].mean():.4f}"
        )
        print(
            "Средняя уверенность модели:",
            f"{confidence[class_mask].mean():.4f}"
        )
        print(
            "Точность:",
            f"{correct[class_mask].mean() * 100:.2f}%"
        )

    print("\n=== АНАЛИЗ ПО SNR ===")

    results = []

    for snr_value in sorted(np.unique(snr)):
        snr_mask = snr == snr_value

        print(f"\nSNR {snr_value:+} dB")

        row = {
            "snr": int(snr_value),
            "accuracy": float(correct[snr_mask].mean()),
        }

        for class_id, class_name in enumerate(CLASS_NAMES):
            class_mask = snr_mask & (y == class_id)

            own_probability = probabilities[
                class_mask, class_id
            ]

            predicted_confidence = confidence[class_mask]
            class_correct = correct[class_mask]

            mean_probability = float(
                own_probability.mean()
            )

            mean_confidence = float(
                predicted_confidence.mean()
            )

            class_accuracy = float(
                class_correct.mean()
            )

            wrong_mask = ~class_correct

            if wrong_mask.any():
                wrong_confidence = float(
                    predicted_confidence[wrong_mask].mean()
                )
            else:
                wrong_confidence = 0.0

            row[f"{class_name}_accuracy"] = class_accuracy
            row[f"{class_name}_own_probability"] = mean_probability
            row[f"{class_name}_confidence"] = mean_confidence
            row[f"{class_name}_wrong_confidence"] = wrong_confidence

            print(
                f"{class_name}: "
                f"Accuracy={class_accuracy * 100:.2f}% | "
                f"Вероятность своего класса={mean_probability:.4f} | "
                f"Уверенность={mean_confidence:.4f} | "
                f"Уверенность ошибок={wrong_confidence:.4f}"
            )

        results.append(row)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(
        OUTPUT_PATH,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=results[0].keys()
        )
        writer.writeheader()
        writer.writerows(results)

    print("\n=== АНАЛИЗ ЗАВЕРШЁН ===")
    print(f"Результаты: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
