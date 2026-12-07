
import csv
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "dataset_split.npz"

OUTPUT_DIR = PROJECT_ROOT / "logs" / "qam_selected_models"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

EPS = 1e-12
RANDOM_STATE = 42

FEATURE_NAMES = [
    "amp_mean",
    "amp_std",
    "amp_cv",
    "amp_skew",
    "amp_kurtosis",
    "amp_q25",
    "amp_q50",
    "amp_q75",
]

CONFIGS = {
    "baseline_64": list(range(8)),
    "compact_32": [0, 4, 5, 6],
    "selected_40": [1, 2, 4, 5, 6],
}


def load_data():
    data = np.load(DATASET_PATH, allow_pickle=False)

    classes = data["class_names"].tolist()
    qam16_id = classes.index("QAM16")
    qam64_id = classes.index("QAM64")

    def prepare(prefix):
        X = data[f"X_{prefix}"]
        y = data[f"y_{prefix}"]
        snr = data[f"snr_{prefix}"]

        mask = np.isin(y, [qam16_id, qam64_id])

        X = X[mask]
        y = (y[mask] == qam64_id).astype(np.int64)
        snr = snr[mask]

        return X, y, snr

    X_train, y_train, _ = prepare("train")
    X_val, y_val, snr_val = prepare("val")

    print(f"TRAIN: {len(X_train)}")
    print(f"VALIDATION: {len(X_val)}")

    return X_train, y_train, X_val, y_val, snr_val


def calculate_features(signal):
    z = (
        signal[0].astype(np.float64)
        + 1j * signal[1].astype(np.float64)
    )

    result = []

    for offset in range(8):
        samples = z[offset::8]
        amplitude = np.abs(samples)

        rms = np.sqrt(np.mean(amplitude ** 2)) + EPS
        amp = np.abs(samples / rms)

        mean = np.mean(amp)
        std = np.std(amp)
        centered = amp - mean

        skew = np.mean(centered ** 3) / (std ** 3 + EPS)
        kurtosis = np.mean(centered ** 4) / (std ** 4 + EPS) - 3.0

        result.extend([
            mean,
            std,
            std / (mean + EPS),
            skew,
            kurtosis,
            np.quantile(amp, 0.25),
            np.quantile(amp, 0.50),
            np.quantile(amp, 0.75),
        ])

    return np.asarray(result, dtype=np.float64)


def extract_features(X, name):
    output = np.zeros((len(X), 64), dtype=np.float64)

    print(f"\nИзвлечение признаков: {name}")

    for i, signal in enumerate(X):
        output[i] = calculate_features(signal)

        if (i + 1) % 500 == 0 or i + 1 == len(X):
            print(f"Обработано: {i + 1}/{len(X)}")

    return output


def get_indices(local_features):
    return [
        offset * 8 + feature
        for offset in range(8)
        for feature in local_features
    ]


def evaluate_model(X_train, y_train, X_val, y_val, snr_val, name, local_features):
    indices = get_indices(local_features)

    model = RandomForestClassifier(
        n_estimators=500,
        max_features="sqrt",
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    model.fit(X_train[:, indices], y_train)

    predictions = model.predict(X_val[:, indices])
    probabilities = model.predict_proba(X_val[:, indices])[:, 1]

    overall_accuracy = accuracy_score(y_val, predictions)
    overall_auc = roc_auc_score(y_val, probabilities)

    print("\n" + "=" * 60)
    print(f"МОДЕЛЬ: {name}")
    print(f"Количество признаков: {len(indices)}")
    print(f"Accuracy: {overall_accuracy * 100:.2f}%")
    print(f"ROC-AUC: {overall_auc:.4f}")
    print("=" * 60)

    rows = []

    for snr in sorted(np.unique(snr_val)):
        mask = np.isclose(snr_val, snr)

        accuracy = accuracy_score(
            y_val[mask],
            predictions[mask]
        )

        auc = roc_auc_score(
            y_val[mask],
            probabilities[mask]
        )

        print(
            f"SNR {snr:+3.0f} dB | "
            f"Accuracy: {accuracy * 100:.2f}% | "
            f"AUC: {auc:.4f}"
        )

        rows.append({
            "model": name,
            "snr": float(snr),
            "accuracy": accuracy,
            "roc_auc": auc,
        })

    return {
        "model": name,
        "feature_count": len(indices),
        "accuracy": overall_accuracy,
        "roc_auc": overall_auc,
    }, rows


def main():
    print("=" * 60)
    print("QAM SELECTED MODELS COMPARISON")
    print("=" * 60)

    X_train, y_train, X_val, y_val, snr_val = load_data()

    F_train = extract_features(X_train, "TRAIN")
    F_val = extract_features(X_val, "VALIDATION")

    summary = []
    snr_results = []

    for name, local_features in CONFIGS.items():
        result, rows = evaluate_model(
            F_train,
            y_train,
            F_val,
            y_val,
            snr_val,
            name,
            local_features,
        )

        summary.append(result)
        snr_results.extend(rows)

    summary_path = OUTPUT_DIR / "summary.csv"
    snr_path = OUTPUT_DIR / "by_snr.csv"

    with summary_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)

    with snr_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=snr_results[0].keys())
        writer.writeheader()
        writer.writerows(snr_results)

    print("\n" + "=" * 60)
    print("ИТОГОВОЕ СРАВНЕНИЕ")
    print("=" * 60)

    for item in summary:
        print(
            f"{item['model']:15} | "
            f"{item['feature_count']:2} признаков | "
            f"Accuracy: {item['accuracy'] * 100:.2f}% | "
            f"AUC: {item['roc_auc']:.4f}"
        )

    print("\nФайлы сохранены:")
    print(summary_path)
    print(snr_path)


if __name__ == "__main__":
    main()
