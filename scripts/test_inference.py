
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rf_analyzer.ml.inference import RFSignalPredictor


DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "dataset_split.npz"
)


def main():
    print("=== RF SIGNAL ANALYZER: INFERENCE TEST ===")

    predictor = RFSignalPredictor()

    print("\nИнформация о модели:")
    for key, value in predictor.get_model_info().items():
        print(f"{key}: {value}")

    # Берём несколько сигналов из validation,
    # не используя тестовую выборку для проверки модуля.
    data = np.load(
        DATASET_PATH,
        allow_pickle=False,
    )

    signals = data["X_val"][:5]
    labels = data["y_val"][:5]
    class_names = data["class_names"].tolist()

    print("\nПроверка одиночного сигнала:")

    result = predictor.predict(signals[0])

    print(f"Истинный класс: {class_names[int(labels[0])]}")
    print(f"Предсказание: {result['predicted_class']}")
    print(f"Уверенность: {result['confidence'] * 100:.2f}%")

    print("\nТри наиболее вероятных класса:")
    for item in result["top_predictions"]:
        print(
            f"{item['class_name']:8s} "
            f"{item['probability'] * 100:.2f}%"
        )

    print("\nПроверка пакетной классификации:")

    batch_results = predictor.predict_batch(signals)

    for index, prediction in enumerate(batch_results):
        true_class = class_names[int(labels[index])]

        print(
            f"Сигнал {index + 1}: "
            f"истина={true_class:8s} | "
            f"прогноз={prediction['predicted_class']:8s} | "
            f"уверенность={prediction['confidence'] * 100:.2f}%"
        )

    print("\n=== ПРОВЕРКА ЗАВЕРШЕНА ===")


if __name__ == "__main__":
    main()
