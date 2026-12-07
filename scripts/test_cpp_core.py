
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rf_analyzer.dsp import _rf_core


def main():
    print("=" * 55)
    print("RF SIGNAL ANALYZER — C++ CORE TEST")
    print("=" * 55)

    # Загружаем тестовый IQ-сигнал
    signal_path = (
        PROJECT_ROOT
        / "data"
        / "samples"
        / "swagger_signal.json"
    )

    with open(signal_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    signal = np.asarray(data["signal"], dtype=np.float32)

    print(f"\nРазмер сигнала: {signal.shape}")

    # Вычисления на C++
    cpp_result = _rf_core.analyze_iq(signal)

    # Эталонные вычисления на NumPy
    i_channel = signal[0].astype(np.float64)
    q_channel = signal[1].astype(np.float64)

    complex_signal = i_channel + 1j * q_channel

    numpy_result = {
        "rms": np.sqrt(np.mean(np.abs(complex_signal) ** 2)),
        "mean_i": np.mean(i_channel),
        "mean_q": np.mean(q_channel),
        "rms_i": np.sqrt(np.mean(i_channel ** 2)),
        "rms_q": np.sqrt(np.mean(q_channel ** 2)),
        "peak_amplitude": np.max(np.abs(complex_signal)),
        "average_power": np.mean(np.abs(complex_signal) ** 2),
        "dc_offset": abs(np.mean(complex_signal)),
    }

    print("\nСРАВНЕНИЕ РЕЗУЛЬТАТОВ")
    print("-" * 75)
    print(
        f"{'Признак':<22}"
        f"{'C++':>18}"
        f"{'NumPy':>18}"
        f"{'Разница':>15}"
    )

    all_passed = True

    for name, numpy_value in numpy_result.items():
        cpp_value = cpp_result[name]
        difference = abs(cpp_value - numpy_value)

        passed = np.isclose(
            cpp_value,
            numpy_value,
            rtol=1e-5,
            atol=1e-7,
        )

        all_passed &= passed

        print(
            f"{name:<22}"
            f"{cpp_value:>18.8f}"
            f"{numpy_value:>18.8f}"
            f"{difference:>15.8f}"
        )

    print("\n" + "=" * 55)

    if all_passed:
        print("РЕЗУЛЬТАТ: ВСЕ ПРОВЕРКИ ПРОЙДЕНЫ")
    else:
        print("РЕЗУЛЬТАТ: ОБНАРУЖЕНЫ РАСХОЖДЕНИЯ")

    print("=" * 55)

    # Проверяем обработку некорректной формы
    print("\nПроверка некорректной формы сигнала:")

    try:
        _rf_core.analyze_iq(
            np.zeros((128, 2), dtype=np.float32)
        )
        print("ОШИБКА: некорректная форма не была отклонена.")
        all_passed = False

    except ValueError:
        print("OK: некорректная форма отклонена.")

    if not all_passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
