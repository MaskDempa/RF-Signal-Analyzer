
import sys
from pathlib import Path

import numpy as np
import torch

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rf_analyzer.ml.data_loader import create_data_loaders
from rf_analyzer.ml.model import RFSignalCNN


MODEL_PATHS = {
    "V1": PROJECT_ROOT / "models" / "best_model.pt",
    "V2": PROJECT_ROOT / "models" / "best_model_v2.pt",
}

LOG_DIR = PROJECT_ROOT / "logs"

CLASS_IDS = {
    "QAM16": 3,
    "QAM64": 4,
}


def load_model(model_path, class_names, device):
    checkpoint = torch.load(
        model_path,
        map_location=device,
        weights_only=True,
    )

    model = RFSignalCNN(
        num_classes=len(class_names)
    ).to(device)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    return model, checkpoint


@torch.no_grad()
def predict(model, test_loader, device):
    all_predictions = []
    all_labels = []

    for signals, labels in test_loader:
        signals = signals.to(
            device,
            non_blocking=True,
        )

        outputs = model(signals)
        predictions = outputs.argmax(dim=1)

        all_predictions.extend(
            predictions.cpu().numpy()
        )

        all_labels.extend(
            labels.numpy()
        )

    return (
        np.asarray(all_labels),
        np.asarray(all_predictions),
    )


def evaluate_model(
    version,
    model_path,
    test_loader,
    class_names,
    device,
):
    print("\n" + "=" * 65)
    print(f"ОЦЕНКА МОДЕЛИ {version}")
    print("=" * 65)

    if not model_path.exists():
        print(f"Модель не найдена: {model_path}")
        return None

    model, checkpoint = load_model(
        model_path,
        class_names,
        device,
    )

    print(f"Файл: {model_path.name}")
    print(f"Эпоха обучения: {checkpoint['epoch']}")
    print(f"Validation Loss: {checkpoint['val_loss']:.4f}")
    print(
        f"Validation Accuracy: "
        f"{checkpoint['val_accuracy'] * 100:.2f}%"
    )

    all_labels, all_predictions = predict(
        model,
        test_loader,
        device,
    )

    accuracy = np.mean(
        all_predictions == all_labels
    )

    print("\nОбщая тестовая точность:")
    print(f"{accuracy * 100:.2f}%")
    print(f"Количество сигналов: {len(all_labels)}")

    print("\nОтчёт по классам:")

    report = classification_report(
        all_labels,
        all_predictions,
        labels=list(range(len(class_names))),
        target_names=class_names,
        digits=4,
        zero_division=0,
        output_dict=True,
    )

    print(
        classification_report(
            all_labels,
            all_predictions,
            labels=list(range(len(class_names))),
            target_names=class_names,
            digits=4,
            zero_division=0,
        )
    )

    matrix = confusion_matrix(
        all_labels,
        all_predictions,
        labels=list(range(len(class_names))),
    )

    print("Матрица ошибок:")
    print("Порядок классов:", class_names)
    print(matrix)

    # Сохранение матрицы ошибок отдельно для каждой модели
    matrix_path = LOG_DIR / f"confusion_matrix_{version.lower()}.csv"

    np.savetxt(
        matrix_path,
        matrix,
        delimiter=",",
        fmt="%d",
    )

    # Сохранение подробного отчёта
    report_path = LOG_DIR / f"classification_report_{version.lower()}.csv"

    with open(
        report_path,
        "w",
        encoding="utf-8",
    ) as file:
        file.write(
            "class,precision,recall,f1_score,support\n"
        )

        for class_name in class_names:
            values = report[class_name]

            file.write(
                f"{class_name},"
                f"{values['precision']:.6f},"
                f"{values['recall']:.6f},"
                f"{values['f1-score']:.6f},"
                f"{int(values['support'])}\n"
            )

    print(f"\nМатрица сохранена: {matrix_path}")
    print(f"Отчёт сохранён: {report_path}")

    return {
        "version": version,
        "accuracy": accuracy,
        "report": report,
        "matrix": matrix,
    }


def main():
    print("=== СРАВНЕНИЕ RF SIGNAL ANALYZER V1 И V2 ===")

    LOG_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Устройство: {device}")

    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # Один и тот же тестовый набор для обеих моделей
    _, _, test_loader, class_names = create_data_loaders(
        batch_size=256,
        num_workers=0,
    )

    results = []

    for version, model_path in MODEL_PATHS.items():
        result = evaluate_model(
            version,
            model_path,
            test_loader,
            class_names,
            device,
        )

        if result is not None:
            results.append(result)

    if len(results) == 2:
        print("\n" + "=" * 65)
        print("СРАВНЕНИЕ V1 И V2")
        print("=" * 65)

        for result in results:
            print(
                f"{result['version']}: "
                f"{result['accuracy'] * 100:.2f}%"
            )

        difference = (
            results[1]["accuracy"]
            - results[0]["accuracy"]
        ) * 100

        print(
            f"\nИзменение точности: "
            f"{difference:+.2f} процентных пункта"
        )

        print("\nСравнение QAM-классов:")

        for class_name in CLASS_IDS:
            print(f"\n{class_name}:")

            for result in results:
                metrics = result["report"][class_name]

                print(
                    f"  {result['version']}: "
                    f"Recall={metrics['recall'] * 100:.2f}% | "
                    f"F1={metrics['f1-score'] * 100:.2f}%"
                )

        # Сохранение сводной таблицы
        summary_path = LOG_DIR / "model_comparison.csv"

        with open(
            summary_path,
            "w",
            encoding="utf-8",
        ) as file:
            file.write(
                "version,accuracy,accuracy_percent\n"
            )

            for result in results:
                file.write(
                    f"{result['version']},"
                    f"{result['accuracy']:.6f},"
                    f"{result['accuracy'] * 100:.4f}\n"
                )

        print(f"\nСводка сохранена: {summary_path}")

    print("\n=== СРАВНЕНИЕ ЗАВЕРШЕНО ===")


if __name__ == "__main__":
    main()
