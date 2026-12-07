
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rf_analyzer.ml.model import RFSignalCNN


DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "dataset_split.npz"
)

MODEL_PATHS = {
    "V1": PROJECT_ROOT / "models" / "best_model.pt",
    "V2": PROJECT_ROOT / "models" / "best_model_v2.pt",
}

LOG_DIR = PROJECT_ROOT / "logs"

QAM_CLASSES = {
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
def get_predictions(model, loader, device):
    predictions_all = []
    labels_all = []
    snr_all = []

    for signals, labels, snr in loader:
        signals = signals.to(
            device,
            non_blocking=True,
        )

        outputs = model(signals)
        predictions = outputs.argmax(dim=1)

        predictions_all.extend(
            predictions.cpu().numpy()
        )

        labels_all.extend(labels.numpy())
        snr_all.extend(snr.numpy())

    return (
        np.asarray(predictions_all),
        np.asarray(labels_all),
        np.asarray(snr_all),
    )


def evaluate_model(
    version,
    model_path,
    loader,
    class_names,
    device,
):
    print("\n" + "=" * 65)
    print(f"АНАЛИЗ МОДЕЛИ {version}")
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
    print(f"Лучшая эпоха: {checkpoint['epoch']}")

    predictions, labels, snr_values = get_predictions(
        model,
        loader,
        device,
    )

    overall_accuracy = np.mean(
        predictions == labels
    )

    print(
        f"Общая точность: "
        f"{overall_accuracy * 100:.2f}%"
    )

    # Таблица точности по SNR
    print("\nТочность для каждого уровня SNR:")
    print("-" * 65)

    snr_results = []

    for snr in sorted(np.unique(snr_values)):
        mask = snr_values == snr

        accuracy = np.mean(
            predictions[mask] == labels[mask]
        )

        snr_results.append({
            "snr": int(snr),
            "accuracy": float(accuracy),
            "count": int(np.sum(mask)),
        })

        print(
            f"SNR {snr:>3} dB | "
            f"{accuracy * 100:6.2f}% | "
            f"Сигналов: {np.sum(mask)}"
        )

    # Общая точность по классам
    print("\nТочность по классам:")
    print("-" * 65)

    for class_id, class_name in enumerate(class_names):
        mask = labels == class_id

        accuracy = np.mean(
            predictions[mask] == labels[mask]
        )

        print(
            f"{class_name:>6} | "
            f"{accuracy * 100:6.2f}%"
        )

    # Отдельный анализ QAM16 и QAM64 по SNR
    print("\nQAM16 И QAM64 ПО УРОВНЯМ SNR:")
    print("-" * 65)
    print(
        f"{'SNR':>6} | "
        f"{'QAM16':>10} | "
        f"{'QAM64':>10} | "
        f"{'QAM16→64':>10} | "
        f"{'QAM64→16':>10}"
    )
    print("-" * 65)

    qam_results = []

    for snr in sorted(np.unique(snr_values)):
        row = {"snr": int(snr)}

        for class_name, class_id in QAM_CLASSES.items():
            mask = (
                (labels == class_id)
                & (snr_values == snr)
            )

            if np.sum(mask) == 0:
                row[class_name] = None
                continue

            accuracy = np.mean(
                predictions[mask] == class_id
            )

            row[class_name] = float(accuracy)

        # Доля QAM16, ошибочно принятой за QAM64
        mask_16 = (
            (labels == QAM_CLASSES["QAM16"])
            & (snr_values == snr)
        )

        qam16_to_64 = (
            np.mean(
                predictions[mask_16]
                == QAM_CLASSES["QAM64"]
            )
            if np.sum(mask_16) > 0
            else 0.0
        )

        # Доля QAM64, ошибочно принятой за QAM16
        mask_64 = (
            (labels == QAM_CLASSES["QAM64"])
            & (snr_values == snr)
        )

        qam64_to_16 = (
            np.mean(
                predictions[mask_64]
                == QAM_CLASSES["QAM16"]
            )
            if np.sum(mask_64) > 0
            else 0.0
        )

        row["qam16_to_64"] = float(qam16_to_64)
        row["qam64_to_16"] = float(qam64_to_16)

        qam_results.append(row)

        qam16_accuracy = row["QAM16"]
        qam64_accuracy = row["QAM64"]

        qam16_text = (
            f"{qam16_accuracy * 100:9.2f}%"
            if qam16_accuracy is not None
            else "      N/A"
        )

        qam64_text = (
            f"{qam64_accuracy * 100:9.2f}%"
            if qam64_accuracy is not None
            else "      N/A"
        )

        print(
            f"{snr:>6} | "
            f"{qam16_text} | "
            f"{qam64_text} | "
            f"{qam16_to_64 * 100:9.2f}% | "
            f"{qam64_to_16 * 100:9.2f}%"
        )

    # Сохранение результатов
    snr_path = (
        LOG_DIR
        / f"snr_accuracy_{version.lower()}.csv"
    )

    with open(
        snr_path,
        "w",
        encoding="utf-8",
    ) as file:
        file.write("snr,accuracy,count\n")

        for row in snr_results:
            file.write(
                f"{row['snr']},"
                f"{row['accuracy']:.6f},"
                f"{row['count']}\n"
            )

    qam_path = (
        LOG_DIR
        / f"qam_snr_analysis_{version.lower()}.csv"
    )

    with open(
        qam_path,
        "w",
        encoding="utf-8",
    ) as file:
        file.write(
            "snr,qam16_accuracy,qam64_accuracy,"
            "qam16_to_qam64,qam64_to_qam16\n"
        )

        for row in qam_results:
            file.write(
                f"{row['snr']},"
                f"{row['QAM16'] if row['QAM16'] is not None else ''},"
                f"{row['QAM64'] if row['QAM64'] is not None else ''},"
                f"{row['qam16_to_64']:.6f},"
                f"{row['qam64_to_16']:.6f}\n"
            )

    print(f"\nРезультаты SNR: {snr_path}")
    print(f"Анализ QAM: {qam_path}")

    return {
        "version": version,
        "accuracy": overall_accuracy,
        "snr_results": snr_results,
        "qam_results": qam_results,
    }


def main():
    print("=== СРАВНИТЕЛЬНЫЙ АНАЛИЗ SNR: V1 И V2 ===")

    LOG_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Датасет не найден: {DATASET_PATH}"
        )

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Устройство: {device}")

    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    with np.load(
        DATASET_PATH,
        allow_pickle=False,
    ) as data:
        X_test = data["X_test"]
        y_test = data["y_test"]
        snr_test = data["snr_test"]
        class_names = data["class_names"].tolist()

    print(f"Тестовых сигналов: {len(y_test)}")
    print(f"Классы: {class_names}")

    dataset = TensorDataset(
        torch.from_numpy(X_test).float(),
        torch.from_numpy(y_test).long(),
        torch.from_numpy(snr_test).long(),
    )

    loader = DataLoader(
        dataset,
        batch_size=256,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    results = []

    for version, model_path in MODEL_PATHS.items():
        result = evaluate_model(
            version,
            model_path,
            loader,
            class_names,
            device,
        )

        if result is not None:
            results.append(result)

    if len(results) == 2:
        print("\n" + "=" * 65)
        print("ИТОГОВОЕ СРАВНЕНИЕ V1 И V2")
        print("=" * 65)

        for result in results:
            print(
                f"{result['version']}: "
                f"{result['accuracy'] * 100:.2f}%"
            )

        print("\nИзменение точности V2 относительно V1:")

        difference = (
            results[1]["accuracy"]
            - results[0]["accuracy"]
        ) * 100

        print(f"{difference:+.2f} процентных пункта")

    print("\n=== АНАЛИЗ ЗАВЕРШЁН ===")


if __name__ == "__main__":
    main()
