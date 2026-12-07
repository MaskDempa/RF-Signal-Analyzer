
import numpy as np

from src.rf_analyzer.ml.dataset import (
    load_dataset,
    CLASS_NAMES,
)


def test_load_dataset():
    signals, labels, snr_values, class_names = load_dataset()

    # Проверяем количество классов
    assert len(class_names) == 8

    # Проверяем форму массива сигналов
    assert signals.shape == (160000, 2, 128)

    # Проверяем тип данных
    assert signals.dtype == np.float32

    # Проверяем количество меток
    assert labels.shape == (160000,)

    # Проверяем уровни SNR
    assert snr_values.shape == (160000,)
    assert set(np.unique(snr_values)) == {
        -20, -18, -16, -14, -12,
        -10, -8, -6, -4, -2,
        0, 2, 4, 6, 8, 10, 12,
        14, 16, 18
    }

    # Проверяем наличие всех восьми классов
    assert set(np.unique(labels)) == set(range(8))

    # Проверяем количество примеров каждого класса
    for class_id, class_name in enumerate(CLASS_NAMES):
        count = np.sum(labels == class_id)

        assert count == 20000, (
            f"Ошибка класса {class_name}: "
            f"получено {count} примеров"
        )

    # Проверяем отсутствие NaN и бесконечных значений
    assert np.all(np.isfinite(signals))


def test_class_names():
    assert CLASS_NAMES == [
        "BPSK",
        "QPSK",
        "8PSK",
        "QAM16",
        "QAM64",
        "CPFSK",
        "GFSK",
        "PAM4",
    ]
