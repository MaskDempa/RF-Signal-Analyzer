
import csv
import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "dataset_split.npz"
OUTPUT_DIR = PROJECT_ROOT / "logs"

API_URL = "http://127.0.0.1:8000/predict/batch"
SAMPLES_PER_CLASS = 125
RANDOM_STATE = 42


def main():
    print("=" * 60)
    print("RF SIGNAL ANALYZER — API EVALUATION")
    print("=" * 60)

    if not DATASET_PATH.exists():
        print(f"ОШИБКА: датасет не найден: {DATASET_PATH}")
        return

    print("\nЗагрузка тестовой выборки...")
    data = np.load(DATASET_PATH, allow_pickle=False)

    X_test = data["X_test"]
    y_test = data["y_test"]
    snr_test = data["snr_test"]
    class_names = [str(name) for name in data["class_names"]]

    print(f"Всего тестовых сигналов: {len(X_test)}")
    print(f"Количество классов: {len(class_names)}")

    # Выбираем одинаковое количество сигналов каждого класса.
    rng = np.random.default_rng(RANDOM_STATE)
    selected_indices = []

    for class_index, class_name in enumerate(class_names):
        class_indices = np.where(y_test == class_index)[0]

        if len(class_indices) < SAMPLES_PER_CLASS:
            print(
                f"ОШИБКА: для класса {class_name} "
                f"недостаточно сигналов."
            )
            return

        chosen = rng.choice(
            class_indices,
            size=SAMPLES_PER_CLASS,
            replace=False,
        )

        selected_indices.extend(chosen.tolist())

    selected_indices = np.array(selected_indices)
    rng.shuffle(selected_indices)

    X_selected = X_test[selected_indices]
    y_selected = y_test[selected_indices]
    snr_selected = snr_test[selected_indices]

    print(f"\nВыбрано сигналов: {len(X_selected)}")
    print("Распределение:")
    for class_index, class_name in enumerate(class_names):
        count = np.sum(y_selected == class_index)
        print(f"  {class_name:8s}: {count}")

    # Подготавливаем запрос к FastAPI.
    print("\nПодготовка запроса к API...")

    request_data = {
        "signals": X_selected.tolist()
    }

    request_body = json.dumps(request_data).encode("utf-8")

    request = urllib.request.Request(
        API_URL,
        data=request_body,
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        method="POST",
    )

    print(f"Отправка {len(X_selected)} сигналов...")
    print("Ожидайте завершения обработки.")

    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            response_data = json.loads(
                response.read().decode("utf-8")
            )

    except urllib.error.HTTPError as error:
        print(f"\nОШИБКА API: HTTP {error.code}")
        print(error.read().decode("utf-8", errors="replace"))
        return

    except urllib.error.URLError as error:
        print("\nНе удалось подключиться к API.")
        print(f"Причина: {error.reason}")
        print("Проверьте, запущен ли сервер FastAPI.")
        return

    except TimeoutError:
        print("\nПревышено время ожидания ответа API.")
        return

    results = response_data.get("results")

    if not isinstance(results, list):
        print("\nОШИБКА: API вернул неожиданный формат ответа.")
        print(json.dumps(response_data, ensure_ascii=False, indent=2))
        return

    if len(results) != len(X_selected):
        print(
            "\nОШИБКА: количество результатов не совпадает "
            "с количеством отправленных сигналов."
        )
        print(f"Отправлено: {len(X_selected)}")
        print(f"Получено: {len(results)}")
        return

    y_true = [class_names[int(index)] for index in y_selected]
    y_pred = [item["predicted_class"] for item in results]
    confidences = [float(item["confidence"]) for item in results]

    accuracy = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(
        y_true,
        y_pred,
        labels=class_names,
        average="macro",
        zero_division=0,
    )

    print("\n" + "=" * 60)
    print("ОБЩИЕ РЕЗУЛЬТАТЫ")
    print("=" * 60)

    print(f"Обработано сигналов: {len(results)}")
    print(f"Accuracy:            {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print(f"Macro F1-score:      {macro_f1:.4f}")
    print(
        f"Средняя оценка Softmax: "
        f"{np.mean(confidences) * 100:.2f}%"
    )

    print("\nОТЧЁТ ПО КЛАССАМ")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=class_names,
            target_names=class_names,
            digits=4,
            zero_division=0,
        )
    )

    print("МАТРИЦА ОШИБОК")
    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=class_names,
    )

    print("Строки — истинный класс, столбцы — предсказанный.")
    print("Порядок классов:", ", ".join(class_names))
    print(matrix)

    print("\nТОЧНОСТЬ ПО УРОВНЯМ SNR")

    snr_values = sorted(set(int(value) for value in snr_selected))

    for snr in snr_values:
        positions = [
            i for i, value in enumerate(snr_selected)
            if int(value) == snr
        ]

        if not positions:
            continue

        snr_true = [y_true[i] for i in positions]
        snr_pred = [y_pred[i] for i in positions]
        snr_accuracy = accuracy_score(snr_true, snr_pred)

        print(
            f"SNR {snr:+3d} dB | "
            f"{len(positions):3d} сигналов | "
            f"Accuracy: {snr_accuracy * 100:6.2f}%"
        )

    # Сохраняем результаты проверки.
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = OUTPUT_DIR / "api_evaluation_1000.csv"

    with open(csv_path, "w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file, delimiter=";")
        writer.writerow([
            "true_class",
            "predicted_class",
            "correct",
            "confidence",
            "snr_db",
        ])

        for i in range(len(results)):
            writer.writerow([
                y_true[i],
                y_pred[i],
                y_true[i] == y_pred[i],
                confidences[i],
                int(snr_selected[i]),
            ])

    report_path = OUTPUT_DIR / "api_evaluation_1000.json"

    report = {
        "samples": len(results),
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "mean_confidence": float(np.mean(confidences)),
        "class_names": class_names,
        "confusion_matrix": matrix.tolist(),
    }

    with open(report_path, "w", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=4)

    print("\nРЕЗУЛЬТАТЫ СОХРАНЕНЫ")
    print(f"CSV:  {csv_path}")
    print(f"JSON: {report_path}")

    print("\nПроверка API завершена.")


if __name__ == "__main__":
    main()
