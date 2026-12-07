
from contextlib import asynccontextmanager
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


# ---------------------------------------------------------
# REQUEST MODELS
# ---------------------------------------------------------

class SignalRequest(BaseModel):
    signal: list[list[float]]


class BatchSignalRequest(BaseModel):
    signals: list[list[list[float]]]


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
    version="2.0.0",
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
