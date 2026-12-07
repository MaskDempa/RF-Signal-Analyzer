
import numpy as np

try:
    from rf_analyzer.dsp import _rf_core
    CPP_AVAILABLE = True
except ImportError:
    _rf_core = None
    CPP_AVAILABLE = False


def analyze_signal(signal: np.ndarray) -> dict:
    """
    Анализ IQ-сигнала через C++ или Python.

    Ожидаемая форма: (2, N).
    """

    signal = np.asarray(signal, dtype=np.float32)

    if signal.ndim != 2 or signal.shape[0] != 2:
        raise ValueError("Ожидается IQ-сигнал формы (2, N).")

    if signal.shape[1] == 0:
        raise ValueError("Сигнал пуст.")

    if not np.isfinite(signal).all():
        raise ValueError("Сигнал содержит NaN или Inf.")

    if CPP_AVAILABLE:
        result = _rf_core.analyze_iq(signal)
        result["backend"] = "C++"
        return result

    i_channel = signal[0].astype(np.float64)
    q_channel = signal[1].astype(np.float64)

    mean_i = float(np.mean(i_channel))
    mean_q = float(np.mean(q_channel))

    power = i_channel ** 2 + q_channel ** 2

    result = {
        "rms": float(np.sqrt(np.mean(power))),
        "mean_i": mean_i,
        "mean_q": mean_q,
        "rms_i": float(np.sqrt(np.mean(i_channel ** 2))),
        "rms_q": float(np.sqrt(np.mean(q_channel ** 2))),
        "peak_amplitude": float(np.sqrt(np.max(power))),
        "average_power": float(np.mean(power)),
        "dc_offset": float(np.sqrt(mean_i ** 2 + mean_q ** 2)),
        "backend": "Python",
    }

    return result


def get_backend_info() -> dict:
    return {
        "cpp_available": CPP_AVAILABLE,
        "active_backend": "C++" if CPP_AVAILABLE else "Python",
    }
