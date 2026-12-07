
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    roc_auc_score,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "dataset_split.npz"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "logs"
    / "qam_compact_amplitude_v2"
)

QAM16_ID = 3
QAM64_ID = 4

EPS = 1e-12

FEATURES = [
    "amp_mean",
    "amp_std",
    "amp_cv",
    "amp_skew",
    "amp_kurtosis",
    "amp_q25",
    "amp_q50",
    "amp_q75",
]

CONFIGURATIONS = {
    "compact_16": [
        "amp_q25",
        "amp_kurtosis",
    ],
    "compact_24": [
        "amp_q25",
        "amp_q50",
        "amp_kurtosis",
    ],
    "compact_32": [
        "amp_mean",
        "amp_q25",
        "amp_q50",
        "amp_kurtosis",
    ],
    "baseline_64": FEATURES,
}


def load_split(name):
    data = np.load(
        DATASET_PATH,
        allow_pickle=False,
    )

    X = data[f"X_{name}"]
    y = data[f"y_{name}"]
    snr = data[f"snr_{name}"]

    mask = np.isin(
        y,
        [QAM16_ID, QAM64_ID],
    )

    X = X[mask]
    y = y[mask]
    snr = snr[mask]

    y_binary = (
        y == QAM64_ID
    ).astype(np.int64)

    return X, y_binary, snr


def extract_features(X):
    """
    Извлечение 64 амплитудных признаков.

    ВАЖНО:
    Нормализация выполняется отдельно
    для каждого временного смещения.

    Это соответствует методике
    compare_qam_feature_groups.py.
    """

    result = np.zeros(
        (len(X), 8 * len(FEATURES)),
        dtype=np.float64,
    )

    for i, signal in enumerate(X):

        z = (
            signal[0].astype(np.float64)
            + 1j * signal[1].astype(np.float64)
        )

        for offset in range(8):

            samples = z[offset::8]

            amplitude = np.abs(samples)

            rms = (
                np.sqrt(
                    np.mean(amplitude ** 2)
                )
                + EPS
            )

            normalized = samples / rms
            amp = np.abs(normalized)

            amp_mean = np.mean(amp)
            amp_std = np.std(amp)

            centered = amp - amp_mean

            values = {
                "amp_mean": amp_mean,

                "amp_std": amp_std,

                "amp_cv": (
                    amp_std / (amp_mean + EPS)
                ),

                "amp_skew": (
                    np.mean(centered ** 3)
                    / (amp_std ** 3 + EPS)
                ),

                "amp_kurtosis": (
                    np.mean(centered ** 4)
                    / (amp_std ** 4 + EPS)
                    - 3.0
                ),

                "amp_q25": np.quantile(
                    amp,
                    0.25,
                ),

                "amp_q50": np.quantile(
                    amp,
                    0.50,
                ),

                "amp_q75": np.quantile(
                    amp,
                    0.75,
                ),
            }

            for j, feature in enumerate(FEATURES):

                result[
                    i,
                    offset * len(FEATURES) + j
                ] = values[feature]

        if (i + 1) % 500 == 0:
            print(
                f"Обработано: {i + 1}/{len(X)}"
            )

    return result


def select_features(X, selected_names):

    indices = [
        offset * len(FEATURES) + j
        for offset in range(8)
        for j, feature in enumerate(FEATURES)
        if feature in selected_names
    ]

    return X[:, indices]


def create_model():

    return RandomForestClassifier(
        n_estimators=500,
        max_features="sqrt",
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )


def main():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 60)
    print("QAM COMPACT AMPLITUDE RF V2")
    print("Нормализация отдельно для каждого смещения")
    print("=" * 60)

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Датасет не найден: {DATASET_PATH}"
        )

    print("\nЗагрузка TRAIN...")

    X_train, y_train, snr_train = load_split(
        "train"
    )

    print(
        f"TRAIN: {len(X_train)} сигналов"
    )

    print(
        f"QAM16: {np.sum(y_train == 0)}"
    )

    print(
        f"QAM64: {np.sum(y_train == 1)}"
    )

    print("\nЗагрузка VALIDATION...")

    X_val, y_val, snr_val = load_split(
        "val"
    )

    print(
        f"VALIDATION: {len(X_val)} сигналов"
    )

    print(
        f"QAM16: {np.sum(y_val == 0)}"
    )

    print(
        f"QAM64: {np.sum(y_val == 1)}"
    )

    print("\nИзвлечение признаков TRAIN...")

    train_features = extract_features(
        X_train
    )

    print("\nИзвлечение признаков VALIDATION...")

    val_features = extract_features(
        X_val
    )

    summary = []
    snr_results = []

    for model_name, selected_names in CONFIGURATIONS.items():

        print("\n" + "=" * 60)

        print(
            f"МОДЕЛЬ: {model_name}"
        )

        Xtr = select_features(
            train_features,
            selected_names,
        )

        Xv = select_features(
            val_features,
            selected_names,
        )

        print(
            f"Количество признаков: {Xtr.shape[1]}"
        )

        print("Обучение...")

        model = create_model()

        model.fit(
            Xtr,
            y_train,
        )

        predictions = model.predict(
            Xv
        )

        probabilities = model.predict_proba(
            Xv
        )[:, 1]

        accuracy = accuracy_score(
            y_val,
            predictions,
        )

        balanced = balanced_accuracy_score(
            y_val,
            predictions,
        )

        auc = roc_auc_score(
            y_val,
            probabilities,
        )

        print(
            f"Accuracy: {accuracy * 100:.2f}%"
        )

        print(
            f"Balanced accuracy: {balanced * 100:.2f}%"
        )

        print(
            f"ROC-AUC: {auc:.4f}"
        )

        summary.append({
            "model": model_name,
            "feature_count": Xtr.shape[1],
            "accuracy": accuracy,
            "balanced_accuracy": balanced,
            "roc_auc": auc,
        })

        for level in sorted(
            np.unique(snr_val)
        ):

            mask = np.isclose(
                snr_val,
                level,
            )

            level_accuracy = accuracy_score(
                y_val[mask],
                predictions[mask],
            )

            level_auc = roc_auc_score(
                y_val[mask],
                probabilities[mask],
            )

            snr_results.append({
                "model": model_name,
                "snr": level,
                "accuracy": level_accuracy,
                "roc_auc": level_auc,
            })

            print(
                f"SNR {level:+3.0f} dB | "
                f"Accuracy: {level_accuracy * 100:.2f}% | "
                f"AUC: {level_auc:.4f}"
            )

    summary_df = pd.DataFrame(
        summary
    )

    snr_df = pd.DataFrame(
        snr_results
    )

    summary_df.to_csv(
        OUTPUT_DIR / "summary.csv",
        index=False,
    )

    snr_df.to_csv(
        OUTPUT_DIR / "by_snr.csv",
        index=False,
    )

    print("\n" + "=" * 60)
    print("ИТОГОВОЕ СРАВНЕНИЕ")
    print("=" * 60)

    print(
        summary_df
        .sort_values(
            "roc_auc",
            ascending=False,
        )
        .to_string(index=False)
    )

    print("\nРезультаты сохранены:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
