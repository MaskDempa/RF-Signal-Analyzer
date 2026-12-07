
from pathlib import Path
from typing import Any

import numpy as np
import torch

from rf_analyzer.ml.model import RFSignalCNN


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "best_model_v2.pt"


class RFSignalPredictor:
    """
    Модуль загрузки обученной CNN и классификации IQ-сигналов.

    Поддерживаемые форматы одного сигнала:
        (2, 128) — отдельные каналы I и Q;
        (128,)   — комплексный IQ-сигнал.

    Для пакета сигналов:
        (N, 2, 128);
        (N, 128) — комплексные сигналы.
    """

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        device: str = "auto",
    ):
        self.model_path = Path(model_path)

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Файл модели не найден: {self.model_path}"
            )

        if device == "auto":
            self.device = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        else:
            self.device = torch.device(device)

        if (
            self.device.type == "cuda"
            and not torch.cuda.is_available()
        ):
            raise RuntimeError(
                "CUDA выбрана, но недоступна."
            )

        self.checkpoint = torch.load(
            self.model_path,
            map_location=self.device,
            weights_only=True,
        )

        self.class_names = list(
            self.checkpoint["class_names"]
        )

        self.num_classes = int(
            self.checkpoint["num_classes"]
        )

        if len(self.class_names) != self.num_classes:
            raise ValueError(
                "Количество классов в checkpoint не совпадает."
            )

        self.model = RFSignalCNN(
            num_classes=self.num_classes
        ).to(self.device)

        self.model.load_state_dict(
            self.checkpoint["model_state_dict"]
        )

        self.model.eval()

    @staticmethod
    def _prepare_signal(signal: Any) -> np.ndarray:
        """
        Проверяет и приводит один IQ-сигнал к формату (2, 128).
        """

        signal = np.asarray(signal)

        if signal.ndim == 1:
            if signal.shape[0] != 128:
                raise ValueError(
                    "Комплексный сигнал должен содержать "
                    "ровно 128 отсчётов."
                )

            if not np.iscomplexobj(signal):
                raise ValueError(
                    "Одномерный сигнал должен иметь "
                    "комплексный тип данных."
                )

            signal = np.stack(
                [signal.real, signal.imag],
                axis=0,
            )

        elif signal.ndim == 2:
            if signal.shape != (2, 128):
                raise ValueError(
                    "IQ-сигнал должен иметь форму (2, 128). "
                    f"Получена форма: {signal.shape}"
                )

            if np.iscomplexobj(signal):
                raise ValueError(
                    "Для двумерного сигнала ожидаются "
                    "два вещественных канала I и Q."
                )

        else:
            raise ValueError(
                "Неподдерживаемая размерность сигнала."
            )

        signal = signal.astype(
            np.float32,
            copy=False,
        )

        if not np.isfinite(signal).all():
            raise ValueError(
                "Сигнал содержит NaN или бесконечные значения."
            )

        return signal

    def predict(self, signal: Any) -> dict:
        """
        Классифицирует один IQ-сигнал.
        """

        prepared = self._prepare_signal(signal)

        batch = torch.from_numpy(
            prepared
        ).unsqueeze(0).to(self.device)

        with torch.inference_mode():
            logits = self.model(batch)
            probabilities = torch.softmax(
                logits,
                dim=1,
            )[0]

        probabilities_np = (
            probabilities.cpu().numpy()
        )

        predicted_index = int(
            np.argmax(probabilities_np)
        )

        predicted_class = self.class_names[
            predicted_index
        ]

        confidence = float(
            probabilities_np[predicted_index]
        )

        probability_dict = {
            name: float(probability)
            for name, probability in zip(
                self.class_names,
                probabilities_np,
            )
        }

        ranked_indices = np.argsort(
            probabilities_np
        )[::-1]

        top_predictions = [
            {
                "class_name": self.class_names[index],
                "probability": float(
                    probabilities_np[index]
                ),
            }
            for index in ranked_indices[:3]
        ]

        return {
            "predicted_class": predicted_class,
            "confidence": confidence,
            "probabilities": probability_dict,
            "top_predictions": top_predictions,
            "model": self.model_path.name,
        }

    def predict_batch(self, signals: Any) -> list[dict]:
        """
        Классифицирует пакет сигналов.

        Форматы:
            (N, 2, 128) — вещественные IQ;
            (N, 128)    — комплексные IQ.
        """

        signals = np.asarray(signals)

        if signals.ndim == 2 and signals.shape[1] == 128:
            if not np.iscomplexobj(signals):
                raise ValueError(
                    "Для формы (N, 128) ожидаются "
                    "комплексные сигналы."
                )

            signals = np.stack(
                [signals.real, signals.imag],
                axis=1,
            )

        if signals.ndim != 3 or signals.shape[1:] != (2, 128):
            raise ValueError(
                "Пакет должен иметь форму (N, 2, 128). "
                f"Получена форма: {signals.shape}"
            )

        signals = signals.astype(
            np.float32,
            copy=False,
        )

        if not np.isfinite(signals).all():
            raise ValueError(
                "Пакет содержит NaN или бесконечные значения."
            )

        batch = torch.from_numpy(
            signals
        ).to(self.device)

        with torch.inference_mode():
            logits = self.model(batch)
            probabilities = torch.softmax(
                logits,
                dim=1,
            ).cpu().numpy()

        results = []

        for row in probabilities:
            predicted_index = int(np.argmax(row))

            ranked_indices = np.argsort(row)[::-1]

            results.append({
                "predicted_class": self.class_names[
                    predicted_index
                ],
                "confidence": float(row[predicted_index]),
                "probabilities": {
                    name: float(value)
                    for name, value in zip(
                        self.class_names,
                        row,
                    )
                },
                "top_predictions": [
                    {
                        "class_name": self.class_names[index],
                        "probability": float(row[index]),
                    }
                    for index in ranked_indices[:3]
                ],
                "model": self.model_path.name,
            })

        return results

    def get_model_info(self) -> dict:
        """
        Возвращает информацию о загруженной модели.
        """

        return {
            "model": self.model_path.name,
            "device": str(self.device),
            "classes": self.class_names,
            "num_classes": self.num_classes,
            "epoch": self.checkpoint.get("epoch"),
            "validation_accuracy": self.checkpoint.get(
                "val_accuracy"
            ),
            "validation_loss": self.checkpoint.get(
                "val_loss"
            ),
        }
