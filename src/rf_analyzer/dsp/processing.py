
import numpy as np
from scipy.signal import welch


def validate_iq(signal: np.ndarray) -> np.ndarray:
    """Проверяет входной комплексный IQ-сигнал."""

    signal = np.asarray(signal)

    if signal.ndim != 1:
        raise ValueError("IQ-сигнал должен быть одномерным массивом.")

    if signal.size == 0:
        raise ValueError("IQ-сигнал пуст.")

    if not np.iscomplexobj(signal):
        raise TypeError("Ожидается комплексный IQ-сигнал.")

    if not np.all(np.isfinite(signal)):
        raise ValueError("Сигнал содержит NaN или бесконечные значения.")

    return signal.astype(np.complex64, copy=False)


def normalize_iq(signal: np.ndarray) -> np.ndarray:
    """Нормализует IQ-сигнал по среднеквадратичной мощности."""

    signal = validate_iq(signal)

    power = np.mean(np.abs(signal) ** 2)

    if power <= 0:
        raise ValueError("Нельзя нормализовать сигнал с нулевой мощностью.")

    return signal / np.sqrt(power)


def calculate_spectrum(
    signal: np.ndarray,
    sample_rate: float,
    nperseg: int = 1024
) -> tuple[np.ndarray, np.ndarray]:
    """Рассчитывает спектральную плотность мощности IQ-сигнала."""

    signal = validate_iq(signal)

    if sample_rate <= 0:
        raise ValueError("Частота дискретизации должна быть положительной.")

    if nperseg <= 0:
        raise ValueError("nperseg должен быть положительным.")

    nperseg = min(nperseg, signal.size)

    frequencies, power = welch(
        signal,
        fs=sample_rate,
        nperseg=nperseg,
        return_onesided=False,
        scaling="density"
    )

    frequencies = np.fft.fftshift(frequencies)
    power = np.fft.fftshift(power)

    power_db = 10 * np.log10(np.maximum(power, 1e-20))

    return frequencies, power_db


def get_signal_info(signal: np.ndarray) -> dict:
    """Возвращает основные характеристики IQ-сигнала."""

    signal = validate_iq(signal)

    return {
        "samples": int(signal.size),
        "mean_power": float(np.mean(np.abs(signal) ** 2)),
        "rms": float(np.sqrt(np.mean(np.abs(signal) ** 2))),
        "peak_amplitude": float(np.max(np.abs(signal))),
        "iq_dtype": str(signal.dtype)
    }
