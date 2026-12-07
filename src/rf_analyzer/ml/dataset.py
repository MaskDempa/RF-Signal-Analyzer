
import pickle
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "RML2016.10a_dict_optimized.pkl"
)

CLASS_NAMES = [
    "BPSK",
    "QPSK",
    "8PSK",
    "QAM16",
    "QAM64",
    "CPFSK",
    "GFSK",
    "PAM4",
]


def load_dataset():
    """Загружает и фильтрует RadioML 2016.10A."""

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Датасет не найден: {DATASET_PATH}"
        )

    print("Загрузка RadioML 2016.10A...")

    with open(DATASET_PATH, "rb") as file:
        dataset = pickle.load(file, encoding="latin1")

    signals_list = []
    labels_list = []
    snr_list = []

    for class_id, class_name in enumerate(CLASS_NAMES):

        class_signals = []
        class_snr = []

        for (modulation, snr), samples in dataset.items():

            if modulation != class_name:
                continue

            samples = np.asarray(samples)

            if samples.ndim != 3 or samples.shape[1:] != (2, 128):
                raise ValueError(
                    f"Некорректная форма данных: "
                    f"{class_name}, {samples.shape}"
                )

            class_signals.append(samples)
            class_snr.extend([snr] * len(samples))

        if not class_signals:
            raise ValueError(
                f"Класс {class_name} отсутствует в датасете."
            )

        class_signals = np.concatenate(class_signals, axis=0)

        signals_list.append(class_signals)

        labels_list.append(
            np.full(
                len(class_signals),
                class_id,
                dtype=np.int64
            )
        )

        snr_list.extend(class_snr)

        print(
            f"{class_name}: "
            f"{len(class_signals)} примеров"
        )

    signals = np.concatenate(signals_list, axis=0)
    labels = np.concatenate(labels_list, axis=0)
    snr_values = np.asarray(snr_list, dtype=np.int64)

    print("\n=== РЕЗУЛЬТАТ ЗАГРУЗКИ ===")
    print(f"Всего сигналов: {len(signals)}")
    print(f"Форма массива: {signals.shape}")
    print(f"Тип данных: {signals.dtype}")
    print(f"Количество классов: {len(CLASS_NAMES)}")

    return signals, labels, snr_values, CLASS_NAMES
