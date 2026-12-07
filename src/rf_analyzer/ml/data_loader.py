
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset


PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "dataset_split.npz"
)


def create_data_loaders(
    batch_size: int = 256,
    num_workers: int = 0,
):
    """
    Создаёт загрузчики обучающей, валидационной
    и тестовой выборок.

    Возвращает:
        train_loader
        val_loader
        test_loader
        class_names
    """

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Файл датасета не найден: {DATASET_PATH}"
        )

    if batch_size <= 0:
        raise ValueError("Размер пакета должен быть положительным.")

    if num_workers < 0:
        raise ValueError("num_workers не может быть отрицательным.")

    print("Загрузка подготовленного датасета...")

    with np.load(DATASET_PATH, allow_pickle=False) as data:
        X_train = data["X_train"]
        y_train = data["y_train"]

        X_val = data["X_val"]
        y_val = data["y_val"]

        X_test = data["X_test"]
        y_test = data["y_test"]

        class_names = data["class_names"].tolist()

    # Преобразуем массивы NumPy в тензоры PyTorch
    train_dataset = TensorDataset(
        torch.from_numpy(X_train).float(),
        torch.from_numpy(y_train).long(),
    )

    val_dataset = TensorDataset(
        torch.from_numpy(X_val).float(),
        torch.from_numpy(y_val).long(),
    )

    test_dataset = TensorDataset(
        torch.from_numpy(X_test).float(),
        torch.from_numpy(y_test).long(),
    )

    use_pin_memory = torch.cuda.is_available()

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=use_pin_memory,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_pin_memory,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_pin_memory,
    )

    print("\n=== ЗАГРУЗЧИКИ СОЗДАНЫ ===")
    print(f"Обучающих сигналов: {len(train_dataset)}")
    print(f"Валидационных сигналов: {len(val_dataset)}")
    print(f"Тестовых сигналов: {len(test_dataset)}")
    print(f"Размер пакета: {batch_size}")
    print(f"CUDA доступна: {torch.cuda.is_available()}")

    return train_loader, val_loader, test_loader, class_names
