
import csv
from pathlib import Path
from itertools import combinations

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, roc_auc_score


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "dataset_split.npz"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "logs"
    / "qam_amplitude_optimization"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

SAMPLES_PER_SYMBOL = 8
FEATURES_PER_OFFSET = 8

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

# Перебираем комбинации из 3, 4, 5 и 6 признаков
COMBINATION_SIZES = [3, 4, 5, 6]

N_ESTIMATORS = 500


# ============================================================
# DATA LOADING
# ============================================================

def load_data():

    print("\nЗагрузка датасета...")

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Датасет не найден: {DATASET_PATH}"
        )

    data = np.load(
        DATASET_PATH,
        allow_pickle=False
    )

    print("Ключи архива:", data.files)

    required_keys = [
        "X_train",
        "y_train",
        "X_val",
        "y_val",
        "class_names",
    ]

    for key in required_keys:
        if key not in data.files:
            raise KeyError(
                f"В архиве отсутствует обязательный ключ: {key}"
            )

    X_train = data["X_train"]
    y_train = data["y_train"]

    X_val = data["X_val"]
    y_val = data["y_val"]

    classes = data["class_names"].tolist()

    print("\nКлассы датасета:")
    print(classes)

    qam16_id = classes.index("QAM16")
    qam64_id = classes.index("QAM64")

    # TRAIN
    train_mask = np.isin(
        y_train,
        [qam16_id, qam64_id]
    )

    X_train = X_train[train_mask]

    y_train = (
        y_train[train_mask] == qam64_id
    ).astype(np.int64)

    # VALIDATION
    val_mask = np.isin(
        y_val,
        [qam16_id, qam64_id]
    )

    X_val = X_val[val_mask]

    y_val = (
        y_val[val_mask] == qam64_id
    ).astype(np.int64)

    print("\nРаспределение выборок:")

    print(f"TRAIN: {len(X_train)}")
    print(f"  QAM16: {np.sum(y_train == 0)}")
    print(f"  QAM64: {np.sum(y_train == 1)}")

    print(f"\nVALIDATION: {len(X_val)}")
    print(f"  QAM16: {np.sum(y_val == 0)}")
    print(f"  QAM64: {np.sum(y_val == 1)}")

    return X_train, y_train, X_val, y_val


# ============================================================
# AMPLITUDE FEATURE EXTRACTION
# ============================================================

def calculate_amplitude_features(signal):

    features = []

    z = (
        signal[0].astype(np.float64)
        + 1j * signal[1].astype(np.float64)
    )

    # Восемь возможных смещений
    for offset in range(SAMPLES_PER_SYMBOL):

        samples = z[offset::SAMPLES_PER_SYMBOL]

        amplitude = np.abs(samples)

        # Нормализация отдельно для каждого смещения
        rms = np.sqrt(
            np.mean(amplitude ** 2)
        ) + EPS

        normalized = samples / rms

        amp = np.abs(normalized)

        mean = np.mean(amp)
        std = np.std(amp)

        centered = amp - mean

        skew = (
            np.mean(centered ** 3)
            / (std ** 3 + EPS)
        )

        kurtosis = (
            np.mean(centered ** 4)
            / (std ** 4 + EPS)
        ) - 3.0

        values = [
            mean,
            std,
            std / (mean + EPS),
            skew,
            kurtosis,
            np.quantile(amp, 0.25),
            np.quantile(amp, 0.50),
            np.quantile(amp, 0.75),
        ]

        features.extend(values)

    return np.asarray(
        features,
        dtype=np.float64
    )


def extract_dataset(X, name):

    result = np.zeros(
        (len(X), 64),
        dtype=np.float64
    )

    print(f"\nИзвлечение признаков: {name}")

    for i, signal in enumerate(X):

        result[i] = calculate_amplitude_features(
            signal
        )

        if (
            (i + 1) % 500 == 0
            or i + 1 == len(X)
        ):
            print(
                f"Обработано: {i + 1}/{len(X)}"
            )

    return result


# ============================================================
# FEATURE INDEX GENERATION
# ============================================================

def get_feature_indices(local_features):

    indices = []

    for offset in range(SAMPLES_PER_SYMBOL):

        for feature in local_features:

            index = (
                offset * FEATURES_PER_OFFSET
                + feature
            )

            indices.append(index)

    return indices


# ============================================================
# RANDOM FOREST EVALUATION
# ============================================================

def evaluate_model(
    X_train,
    y_train,
    X_val,
    y_val,
    feature_indices
):

    model = RandomForestClassifier(
        n_estimators=N_ESTIMATORS,
        max_features="sqrt",
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    model.fit(
        X_train[:, feature_indices],
        y_train
    )

    predictions = model.predict(
        X_val[:, feature_indices]
    )

    probabilities = model.predict_proba(
        X_val[:, feature_indices]
    )[:, 1]

    accuracy = accuracy_score(
        y_val,
        predictions
    )

    auc = roc_auc_score(
        y_val,
        probabilities
    )

    return accuracy, auc


# ============================================================
# FEATURE OPTIMIZATION
# ============================================================

def optimize_features(
    F_train,
    y_train,
    F_val,
    y_val
):

    results = []

    total_combinations = sum(
        len(list(combinations(range(8), size)))
        for size in COMBINATION_SIZES
    )

    print("\n" + "=" * 60)
    print("ПЕРЕБОР КОМБИНАЦИЙ ПРИЗНАКОВ")
    print("=" * 60)

    print(
        f"Всего комбинаций: {total_combinations}"
    )

    completed = 0

    for size in COMBINATION_SIZES:

        print(
            f"\nКомбинации из {size} признаков на смещение"
        )

        current_combinations = list(
            combinations(range(8), size)
        )

        for combo in current_combinations:

            feature_indices = get_feature_indices(
                combo
            )

            accuracy, auc = evaluate_model(
                F_train,
                y_train,
                F_val,
                y_val,
                feature_indices
            )

            feature_names = ",".join(
                FEATURE_NAMES[index]
                for index in combo
            )

            results.append({
                "feature_count": len(feature_indices),
                "features": feature_names,
                "accuracy": accuracy,
                "roc_auc": auc,
            })

            completed += 1

            if (
                completed % 10 == 0
                or completed == total_combinations
            ):

                print(
                    f"Проверено: "
                    f"{completed}/{total_combinations}"
                )

    return results


# ============================================================
# SAVE RESULTS
# ============================================================

def save_results(results):

    results.sort(
        key=lambda item: (
            item["roc_auc"],
            item["accuracy"]
        ),
        reverse=True
    )

    output_file = (
        OUTPUT_DIR
        / "optimization_results.csv"
    )

    with output_file.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "feature_count",
                "features",
                "accuracy",
                "roc_auc",
            ]
        )

        writer.writeheader()
        writer.writerows(results)

    print("\n" + "=" * 60)
    print("ТОП-15 КОМБИНАЦИЙ")
    print("=" * 60)

    for i, result in enumerate(
        results[:15],
        start=1
    ):

        print(
            f"{i:2}. "
            f"{result['feature_count']:2} признаков | "
            f"Accuracy: {result['accuracy'] * 100:.2f}% | "
            f"AUC: {result['roc_auc']:.4f} | "
            f"{result['features']}"
        )

    print("\nРезультаты сохранены:")
    print(output_file)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print("QAM AMPLITUDE FEATURE OPTIMIZATION")
    print("=" * 60)

    # 1. Загрузка данных
    X_train, y_train, X_val, y_val = load_data()

    # 2. Извлечение признаков
    F_train = extract_dataset(
        X_train,
        "TRAIN"
    )

    F_val = extract_dataset(
        X_val,
        "VALIDATION"
    )

    # 3. Перебор комбинаций
    results = optimize_features(
        F_train,
        y_train,
        F_val,
        y_val
    )

    # 4. Сохранение и вывод
    save_results(results)

    print("\nЭксперимент завершён.")


if __name__ == "__main__":
    main()
