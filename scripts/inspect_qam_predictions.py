
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rf_analyzer.ml.model import RFSignalCNN


DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "dataset_split.npz"
MODEL_PATH = PROJECT_ROOT / "models" / "best_model.pt"


def main():
    print("=== ПРОВЕРКА ПРЕДСКАЗАНИЙ QAM16 И QAM64 ===")

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    with np.load(DATASET_PATH, allow_pickle=False) as data:
        X = data["X_val"]
        y = data["y_val"]
        snr = data["snr_val"]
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

    qam16_id = class_names.index("QAM16")
    qam64_id = class_names.index("QAM64")

    mask = (
        (snr == 18)
        & np.isin(y, [qam16_id, qam64_id])
    )

    X_selected = X[mask]
    y_selected = y[mask]

    with torch.no_grad():
        inputs = torch.from_numpy(X_selected).float().to(device)
        predictions = model(inputs).argmax(dim=1).cpu().numpy()

    for class_id, class_name in [
        (qam16_id, "QAM16"),
        (qam64_id, "QAM64")
    ]:
        class_mask = y_selected == class_id
        class_predictions = predictions[class_mask]

        print(f"\nНастоящий класс: {class_name}")
        print(f"Количество сигналов: {len(class_predictions)}")
        print(
            "Правильно распознано:",
            np.sum(class_predictions == class_id)
        )

        print("Распределение предсказаний:")

        for predicted_id, predicted_name in enumerate(class_names):
            count = np.sum(class_predictions == predicted_id)

            if count > 0:
                percentage = count / len(class_predictions) * 100

                print(
                    f"  {predicted_name:8} "
                    f"{count:4} сигналов "
                    f"({percentage:5.1f}%)"
                )

    print("\n=== ПРОВЕРКА ЗАВЕРШЕНА ===")


if __name__ == "__main__":
    main()
