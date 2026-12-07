import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rf_analyzer.ml.dataset import load_dataset


# Настройки разделения
RANDOM_STATE = 42

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15

PROJECT_ROOT = Path(__file__).resolve().parents[1]

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "dataset_split.npz"
)


def main():
    print("=== РАЗДЕЛЕНИЕ ДАТАСЕТА ===")

    # Загружаем исходные данные
    signals, labels, snr_values, class_names = load_dataset()

    print("\nИсходные данные:")
    print(f"Сигналы: {signals.shape}")
    print(f"Метки: {labels.shape}")

    # Создаём группы для стратификации:
    # каждый класс при каждом уровне SNR
    unique_snr = np.sort(np.unique(snr_values))

    snr_to_id = {
        snr: index
        for index, snr in enumerate(unique_snr)
    }

    strata = np.array([
        label * len(unique_snr) + snr_to_id[snr]
        for label, snr in zip(labels, snr_values)
    ])

    indices = np.arange(len(labels))

    # Первый этап: 70% обучение, 30% временная выборка
    train_idx, temp_idx = train_test_split(
        indices,
        test_size=1.0 - TRAIN_RATIO,
        random_state=RANDOM_STATE,
        stratify=strata,
    )

    # Второй этап: временную выборку делим пополам
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=0.5,
        random_state=RANDOM_STATE,
        stratify=strata[temp_idx],
    )

    # Формируем итоговые выборки
    X_train = signals[train_idx]
    y_train = labels[train_idx]
    snr_train = snr_values[train_idx]

    X_val = signals[val_idx]
    y_val = labels[val_idx]
    snr_val = snr_values[val_idx]

    X_test = signals[test_idx]
    y_test = labels[test_idx]
    snr_test = snr_values[test_idx]

    # Создаём папку, если её ещё нет
    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # Сохраняем все выборки в один файл
    np.savez(
        OUTPUT_PATH,
        X_train=X_train,
        y_train=y_train,
        snr_train=snr_train,
        X_val=X_val,
        y_val=y_val,
        snr_val=snr_val,
        X_test=X_test,
        y_test=y_test,
        snr_test=snr_test,
        class_names=np.asarray(class_names),
    )

    print("\n=== РЕЗУЛЬТАТ РАЗДЕЛЕНИЯ ===")

    print(f"Обучающая выборка: {len(X_train)}")
    print(f"Валидационная выборка: {len(X_val)}")
    print(f"Тестовая выборка: {len(X_test)}")

    print(f"\nВсего: {len(X_train) + len(X_val) + len(X_test)}")

    print("\nКоличество примеров каждого класса:")

    for class_id, class_name in enumerate(class_names):
        train_count = np.sum(y_train == class_id)
        val_count = np.sum(y_val == class_id)
        test_count = np.sum(y_test == class_id)

        print(
            f"{class_name}: "
            f"train={train_count}, "
            f"val={val_count}, "
            f"test={test_count}"
        )

    print(f"\nФайл сохранён: {OUTPUT_PATH}")
    print("\n=== РАЗДЕЛЕНИЕ ЗАВЕРШЕНО ===")


if __name__ == "__main__":
    main()
