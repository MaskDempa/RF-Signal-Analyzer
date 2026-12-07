
import csv
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = PROJECT_ROOT / "logs/qam_symbol_sampling.csv"
OUTPUT_PATH = PROJECT_ROOT / "logs/qam_sampling_effects.csv"

FEATURES = [
    "amplitude_mean",
    "amplitude_std",
    "amplitude_cv",
    "m20_abs",
    "m40_abs",
    "m40_real",
    "qam16_error",
    "qam64_error",
    "error_difference"
]


def cohens_d(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)

    if len(a) < 2 or len(b) < 2:
        return 0.0

    var_a = np.var(a, ddof=1)
    var_b = np.var(b, ddof=1)

    pooled = np.sqrt(
        (
            (len(a) - 1) * var_a
            + (len(b) - 1) * var_b
        )
        / (len(a) + len(b) - 2)
    )

    if pooled < 1e-12:
        return 0.0

    return float((np.mean(b) - np.mean(a)) / pooled)


def main():
    if not INPUT_PATH.exists():
        print(f"Файл не найден: {INPUT_PATH}")
        return

    with open(INPUT_PATH, encoding="utf-8-sig") as file:
        rows = list(csv.DictReader(file))

    results = []

    for offset in range(8):
        offset_rows = [
            row for row in rows
            if int(row["offset"]) == offset
        ]

        qam16 = [
            row for row in offset_rows
            if row["class"] == "QAM16"
        ]

        qam64 = [
            row for row in offset_rows
            if row["class"] == "QAM64"
        ]

        print(
            f"\nOffset {offset}: "
            f"QAM16={len(qam16)}, QAM64={len(qam64)}"
        )

        for feature in FEATURES:
            a = [float(row[feature]) for row in qam16]
            b = [float(row[feature]) for row in qam64]

            d = cohens_d(a, b)

            results.append({
                "offset": offset,
                "feature": feature,
                "qam16_mean": np.mean(a),
                "qam64_mean": np.mean(b),
                "cohens_d": d,
                "abs_d": abs(d)
            })

    results.sort(
        key=lambda item: item["abs_d"],
        reverse=True
    )

    print("\n=== TOP-15 РАЗЛИЧИЙ ===")

    for item in results[:15]:
        print(
            f"Offset {item['offset']} | "
            f"{item['feature']:20s} | "
            f"d={item['cohens_d']:+.4f} | "
            f"QAM16={item['qam16_mean']:.5f} | "
            f"QAM64={item['qam64_mean']:.5f}"
        )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(
        OUTPUT_PATH,
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "offset",
                "feature",
                "qam16_mean",
                "qam64_mean",
                "cohens_d",
                "abs_d"
            ]
        )

        writer.writeheader()
        writer.writerows(results)

    print("\n=== АНАЛИЗ ЗАВЕРШЁН ===")
    print(f"Результаты: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
