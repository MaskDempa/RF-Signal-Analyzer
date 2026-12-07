import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from rf_analyzer.ml.model import RFSignalCNN


def main():
    print("=== ПРОВЕРКА GPU ===")

    if not torch.cuda.is_available():
        print("CUDA недоступна. Будет использоваться CPU.")
        return

    device = torch.device("cuda")

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"CUDA: {torch.version.cuda}")

    model = RFSignalCNN(num_classes=8).to(device)

    signals = torch.randn(256, 2, 128).to(device)

    with torch.no_grad():
        outputs = model(signals)

    print(f"\nУстройство модели: {next(model.parameters()).device}")
    print(f"Устройство входных данных: {signals.device}")
    print(f"Размер выходных данных: {outputs.shape}")
    print(f"Пиковая выделенная память: "
          f"{torch.cuda.max_memory_allocated() / 1024**2:.2f} MB")

    assert outputs.shape == (256, 8)
    assert outputs.device.type == "cuda"

    print("\nGPU успешно проверен!")


if __name__ == "__main__":
    main()
