
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CSV_PATH = (
    PROJECT_ROOT
    / "logs"
    / "qam_feature_groups"
    / "feature_group_snr_comparison.csv"
)

df = pd.read_csv(CSV_PATH)

accuracy = df.pivot(
    index="snr",
    columns="feature_group",
    values="accuracy",
)

auc = df.pivot(
    index="snr",
    columns="feature_group",
    values="roc_auc",
)

print("=== ACCURACY ПО УРОВНЯМ SNR ===")
print((accuracy * 100).round(2).to_string())

print("\n=== ROC-AUC ПО УРОВНЯМ SNR ===")
print(auc.round(4).to_string())

print("\n=== СРЕДНЯЯ ACCURACY ПО ДИАПАЗОНАМ ===")

ranges = {
    "-20...-10 dB": (-20, -10),
    "-8...-2 dB": (-8, -2),
    "0...+8 dB": (0, 8),
    "+10...+18 dB": (10, 18),
}

for name, (low, high) in ranges.items():
    subset = accuracy.loc[
        (accuracy.index >= low)
        & (accuracy.index <= high)
    ]

    print(f"\n{name}")

    for column in subset.columns:
        print(
            f"{column:<22}: "
            f"{subset[column].mean() * 100:.2f}%"
        )

print("\n=== СРЕДНИЙ ROC-AUC ПО ДИАПАЗОНАМ ===")

for name, (low, high) in ranges.items():
    subset = auc.loc[
        (auc.index >= low)
        & (auc.index <= high)
    ]

    print(f"\n{name}")

    for column in subset.columns:
        print(
            f"{column:<22}: "
            f"{subset[column].mean():.4f}"
        )
