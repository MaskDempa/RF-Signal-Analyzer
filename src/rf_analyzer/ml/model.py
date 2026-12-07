
import torch
import torch.nn as nn


class RFSignalCNN(nn.Module):
    """
    Свёрточная нейронная сеть для классификации IQ-сигналов.

    Вход:
        Tensor размером (batch, 2, 128)

    Выход:
        Tensor размером (batch, 8)
    """

    def __init__(self, num_classes: int = 8):
        super().__init__()

        self.features = nn.Sequential(
            # Первый свёрточный блок
            nn.Conv1d(
                in_channels=2,
                out_channels=64,
                kernel_size=7,
                padding=3
            ),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),

            # Второй свёрточный блок
            nn.Conv1d(
                in_channels=64,
                out_channels=128,
                kernel_size=5,
                padding=2
            ),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),

            # Третий свёрточный блок
            nn.Conv1d(
                in_channels=128,
                out_channels=256,
                kernel_size=3,
                padding=1
            ),
            nn.BatchNorm1d(256),
            nn.ReLU(),

            # Сведение временной размерности
            nn.AdaptiveAvgPool1d(1)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),

            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(p=0.3),

            nn.Linear(128, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.classifier(x)
        return x
