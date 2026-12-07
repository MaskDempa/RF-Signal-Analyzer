
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "dataset_split.npz"
OUTPUT_PATH = PROJECT_ROOT / "data" / "samples" / "swagger_signal.json"

data = np.load(DATASET_PATH, allow_pickle=False)

signal = data["X_val"][0]
true_class = str(data["class_names"][data["y_val"][0]])
snr = int(data["snr_val"][0])

result = {
    "signal": signal.tolist()
}

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
    json.dump(result, file, ensure_ascii=False)

print("Сигнал подготовлен!")
print(f"Настоящий класс: {true_class}")
print(f"SNR: {snr} dB")
print(f"Файл: {OUTPUT_PATH}")
