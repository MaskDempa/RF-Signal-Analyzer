
import numpy as np
import pytest

from src.rf_analyzer.dsp.processing import (
    validate_iq,
    normalize_iq,
    calculate_spectrum,
    get_signal_info,
)


def create_test_signal(size=4096):
    rng = np.random.default_rng(42)

    return (
        rng.standard_normal(size)
        + 1j * rng.standard_normal(size)
    ).astype(np.complex64)


def test_validate_iq():
    signal = create_test_signal()

    result = validate_iq(signal)

    assert result.dtype == np.complex64
    assert result.size == 4096


def test_validate_iq_rejects_empty_signal():
    with pytest.raises(ValueError):
        validate_iq(np.array([], dtype=np.complex64))


def test_validate_iq_rejects_real_signal():
    with pytest.raises(TypeError):
        validate_iq(np.ones(100))


def test_normalize_iq():
    signal = create_test_signal()

    result = normalize_iq(signal)

    power = np.mean(np.abs(result) ** 2)

    assert np.isclose(power, 1.0, atol=1e-5)


def test_normalize_iq_rejects_zero_signal():
    signal = np.zeros(100, dtype=np.complex64)

    with pytest.raises(ValueError):
        normalize_iq(signal)


def test_calculate_spectrum():
    signal = create_test_signal()

    frequencies, power = calculate_spectrum(
        signal,
        sample_rate=1_000_000,
        nperseg=1024
    )

    assert len(frequencies) == 1024
    assert len(power) == 1024
    assert np.all(np.isfinite(power))


def test_get_signal_info():
    signal = create_test_signal()

    info = get_signal_info(signal)

    assert info["samples"] == 4096
    assert info["iq_dtype"] == "complex64"
    assert info["mean_power"] > 0
