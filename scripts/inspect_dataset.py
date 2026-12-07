
import pickle
from pathlib import Path

import numpy as np


# Путь к датасету
DATASET_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "raw"
    / "RML2016.10a_dict_optimized.pkl"
)


def main():
    print("=== RF SIGNAL ANALYZER ===")
    print("Диагностика датасета RadioML 2016.10A\n")

    # Проверяем наличие файла
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Датасет не найден: {DATASET_PATH}"
        )

    print(f"Файл: {DATASET_PATH}")
    print(f"Размер файла: {DATASET_PATH.stat().st_size / (1024 ** 2):.2f} MB")

    # Загружаем проверенный датасет
    print("\nЗагрузка датасета...")

    with open(DATASET_PATH, "rb") as file:
        dataset = pickle.load(file, encoding="latin1")

    # Проверяем структуру
    if not isinstance(dataset, dict):
        raise TypeError("Ожидался словарь с данными.")

    print("\nДатасет успешно загружен.")
    print(f"Тип объекта: {type(dataset)}")
    print(f"Количество записей: {len(dataset)}")

    # Выводим ВСЕ исходные ключи
    print("\n=== СЫРЫЕ КЛЮЧИ ДАТАСЕТА ===")

    for key in dataset.keys():
        print(repr(key))

    # Собираем статистику
    classes = {}

    print("\n=== АНАЛИЗ ДАННЫХ ===")

    for key, signals in dataset.items():

        if not isinstance(key, tuple) or len(key) != 2:
            print(f"Неизвестный формат ключа: {key!r}")
            continue

        modulation, snr = key

        if isinstance(modulation, bytes):
            modulation = modulation.decode("utf-8")

        signals = np.asarray(signals)

        if modulation not in classes:
            classes[modulation] = {
                "samples": 0,
                "snr_values": set(),
                "shapes": set(),
                "dtypes": set(),
            }

        classes[modulation]["samples"] += len(signals)
        classes[modulation]["snr_values"].add(snr)
        classes[modulation]["shapes"].add(
            tuple(signals.shape[1:])
        )
        classes[modulation]["dtypes"].add(
            str(signals.dtype)
        )

    # Выводим итоговую статистику
    print("\n=== ОБНАРУЖЕННЫЕ КЛАССЫ ===")

    for modulation in sorted(classes):

        info = classes[modulation]

        print(f"\nМодуляция: {modulation}")
        print(f"Примеров: {info['samples']}")
        print(f"SNR: {sorted(info['snr_values'])}")
        print(f"Форма сигнала: {info['shapes']}")
        print(f"Тип данных: {info['dtypes']}")

    print("\n=== ИТОГОВАЯ СТАТИСТИКА ===")
    print(f"Всего классов: {len(classes)}")
    print(f"Всего примеров: {sum(item['samples'] for item in classes.values())}")

    print("\n=== ДИАГНОСТИКА ЗАВЕРШЕНА ===")


if __name__ == "__main__":
    main()
