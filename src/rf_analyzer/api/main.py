from contextlib import asynccontextmanager
import json
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from rf_analyzer.ml.inference import RFSignalPredictor
from rf_analyzer.dsp.core import analyze_signal, get_backend_info


# ---------------------------------------------------------
# PATHS
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[3]
WEB_INDEX = Path(__file__).resolve().parents[1] / "web" / "index.html"
SAMPLES_DIR = PROJECT_ROOT / "data" / "samples"

HIGH_SNR_MANIFEST = SAMPLES_DIR / "demo_manifest.json"
LOW_SNR_MANIFEST = SAMPLES_DIR / "low_snr_manifest.json"


# ---------------------------------------------------------
# REQUEST MODELS
# ---------------------------------------------------------

class SignalRequest(BaseModel):
    signal: list[list[float]]


class BatchSignalRequest(BaseModel):
    signals: list[list[list[float]]]


# ---------------------------------------------------------
# DEMONSTRATION SAMPLE HELPERS
# ---------------------------------------------------------

def load_manifest(path: Path, list_key: str) -> list[dict]:
    """Загружает манифест и возвращает список демонстрационных сигналов."""

    if not path.exists():
        return []

    try:
        with path.open("r", encoding="utf-8") as file:
            manifest = json.load(file)

        samples = manifest.get(list_key, [])

        if not isinstance(samples, list):
            return []

        return samples

    except (OSError, json.JSONDecodeError):
        return []


def get_demo_samples() -> list[dict]:
    """Объединяет примеры с высоким и низким SNR."""

    high_samples = load_manifest(
        HIGH_SNR_MANIFEST,
        "signals"
    )

    low_samples = load_manifest(
        LOW_SNR_MANIFEST,
        "samples"
    )

    result = []

    for sample in high_samples:
        if not isinstance(sample, dict):
            continue

        item = dict(sample)
        item["snr_group"] = "high"
        item["status"] = (
            "correct"
            if item.get("true_class") == item.get("predicted_class")
            else "incorrect"
        )

        result.append(item)

    for sample in low_samples:
        if not isinstance(sample, dict):
            continue

        item = dict(sample)
        item["snr_group"] = "low"

        if item.get("status") not in ("correct", "incorrect"):
            item["status"] = (
                "correct"
                if item.get("true_class") == item.get("predicted_class")
                else "incorrect"
            )

        result.append(item)

    return result


def get_allowed_demo_files() -> set[str]:
    """Возвращает список разрешённых файлов из манифестов."""

    allowed_files = set()

    for sample in get_demo_samples():
        filename = sample.get("file")

        if not isinstance(filename, str):
            continue

        # Разрешаем только имена JSON-файлов без директорий.
        if (
            Path(filename).name == filename
            and filename.lower().endswith(".json")
        ):
            allowed_files.add(filename)

    return allowed_files


# ---------------------------------------------------------
# APPLICATION LIFESPAN
# ---------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Загрузка RF Signal Analyzer...")

    app.state.predictor = RFSignalPredictor()

    print("Нейросетевая модель загружена.")

    yield

    print("RF Signal Analyzer остановлен.")


# ---------------------------------------------------------
# FASTAPI APPLICATION
# ---------------------------------------------------------

app = FastAPI(
    title="RF Signal Analyzer API",
    description="Анализатор радиосигналов с CNN и C++ DSP Core",
    version="2.1.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------
# ROOT
# ---------------------------------------------------------

@app.get("/")
async def root():
    if not WEB_INDEX.exists():
        raise HTTPException(
            status_code=404,
            detail="Web-интерфейс не найден."
        )

    return FileResponse(WEB_INDEX)


# ---------------------------------------------------------
# DEMONSTRATION SAMPLES
# ---------------------------------------------------------

@app.get("/demo-samples")
async def demo_samples():
    """
    Возвращает каталог демонстрационных сигналов.

    В ответе присутствуют:
    - high_snr: примеры с высоким SNR;
    - low_snr: примеры с низким SNR.
    """

    if not HIGH_SNR_MANIFEST.exists() and not LOW_SNR_MANIFEST.exists():
        raise HTTPException(
            status_code=404,
            detail="Манифесты демонстрационных сигналов не найдены."
        )

    samples = get_demo_samples()

    return {
        "status": "success",
        "total": len(samples),
        "high_snr": [
            sample
            for sample in samples
            if sample.get("snr_group") == "high"
        ],
        "low_snr": [
            sample
            for sample in samples
            if sample.get("snr_group") == "low"
        ],
    }


@app.get("/demo-samples/{filename}")
async def get_demo_sample(filename: str):
    """Возвращает JSON выбранного демонстрационного сигнала."""

    allowed_files = get_allowed_demo_files()

    if filename not in allowed_files:
        raise HTTPException(
            status_code=404,
            detail="Демонстрационный сигнал не найден в манифестах."
        )

    sample_path = (SAMPLES_DIR / filename).resolve()

    # Дополнительная проверка, что файл находится внутри data/samples.
    try:
        sample_path.relative_to(SAMPLES_DIR.resolve())
    except ValueError:
        raise HTTPException(
            status_code=403,
            detail="Доступ к указанному файлу запрещён."
        )

    if not sample_path.is_file():
        raise HTTPException(
            status_code=404,
            detail="Файл демонстрационного сигнала не найден."
        )

    return FileResponse(
        sample_path,
        media_type="application/json",
        filename=filename,
    )


# ---------------------------------------------------------
# HEALTH
# ---------------------------------------------------------

@app.get("/health")
async def health():
    predictor = getattr(app.state, "predictor", None)

    return {
        "status": "healthy" if predictor is not None else "unavailable",
        "model_loaded": predictor is not None,
        "dsp_backend": get_backend_info(),
    }


# ---------------------------------------------------------
# MODEL INFORMATION
# ---------------------------------------------------------

@app.get("/model")
async def model_info():
    predictor = getattr(app.state, "predictor", None)

    if predictor is None:
        raise HTTPException(
            status_code=503,
            detail="Модель не загружена."
        )

    return {
        "model": "best_model_v2.pt",
        "device": str(getattr(predictor, "device", "auto")),
        "classes": [
            "BPSK",
            "QPSK",
            "8PSK",
            "QAM16",
            "QAM64",
            "CPFSK",
            "GFSK",
            "PAM4",
        ],
        "num_classes": 8,
    }


# ---------------------------------------------------------
# DSP BACKEND INFORMATION
# ---------------------------------------------------------

@app.get("/dsp/backend")
async def dsp_backend():
    return {
        "status": "success",
        "backend_info": get_backend_info(),
    }


# ---------------------------------------------------------
# DSP SIGNAL FEATURES
# ---------------------------------------------------------

@app.post("/signal/features")
async def signal_features(request: SignalRequest):
    try:
        signal = np.asarray(
            request.signal,
            dtype=np.float32
        )

        features = analyze_signal(signal)

        return {
            "status": "success",
            "features": features,
        }

    except (ValueError, TypeError) as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Ошибка анализа сигнала: {error}"
        )


# ---------------------------------------------------------
# SINGLE SIGNAL PREDICTION
# ---------------------------------------------------------

@app.post("/predict")
async def predict(request: SignalRequest):
    predictor = getattr(app.state, "predictor", None)

    if predictor is None:
        raise HTTPException(
            status_code=503,
            detail="Модель не загружена."
        )

    try:
        signal = np.asarray(
            request.signal,
            dtype=np.float32
        )

        if signal.shape != (2, 128):
            raise ValueError(
                f"IQ-сигнал должен иметь форму (2, 128). "
                f"Получена форма: {signal.shape}"
            )

        result = predictor.predict(signal)

        return result

    except (ValueError, TypeError) as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Ошибка распознавания: {error}"
        )


# ---------------------------------------------------------
# BATCH SIGNAL PREDICTION
# ---------------------------------------------------------

@app.post("/predict/batch")
async def predict_batch(request: BatchSignalRequest):
    predictor = getattr(app.state, "predictor", None)

    if predictor is None:
        raise HTTPException(
            status_code=503,
            detail="Модель не загружена."
        )

    try:
        signals = np.asarray(
            request.signals,
            dtype=np.float32
        )

        if signals.ndim != 3 or signals.shape[1:] != (2, 128):
            raise ValueError(
                "Пакет сигналов должен иметь форму (N, 2, 128). "
                f"Получена форма: {signals.shape}"
            )

        result = predictor.predict_batch(signals)

        return result

    except (ValueError, TypeError) as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Ошибка пакетного распознавания: {error}"
        )