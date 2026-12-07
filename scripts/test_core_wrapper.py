
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rf_analyzer.dsp.core import (
    analyze_signal,
    get_backend_info,
)


def main():
    print("=" * 55)
    print("RF SIGNAL ANALYZER — CORE WRAPPER TEST")
    print("=" * 55)

    rng = np.random.default_rng(42)
    signal = rng.normal(0, 0.01, (2, 128)).astype(np.float32)

    info = get_backend_info()
    result = analyze_signal(signal)

    print("\nАктивное ядро:", info["active_backend"])
    print("C++ доступен:", info["cpp_available"])

    print("\nХарактеристики сигнала:")

    for name, value in result.items():
        print(f"{name:20}: {value}")

    assert result["rms"] > 0
    assert result["average_power"] > 0
    assert result["peak_amplitude"] > 0

    print("\nВСЕ ПРОВЕРКИ ПРОЙДЕНЫ")


if __name__ == "__main__":
    main()
