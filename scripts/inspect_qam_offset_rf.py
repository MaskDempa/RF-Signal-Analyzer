
import joblib
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "logs" / "qam_offset_rf" / "qam_offset_rf.joblib"

print("=== QAM OFFSET RF MODEL INSPECTION ===")

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Модель не найдена: {MODEL_PATH}")

model = joblib.load(MODEL_PATH)

print(f"\nТип модели: {type(model).__name__}")

if hasattr(model, "n_estimators"):
    print(f"Количество деревьев: {model.n_estimators}")

if hasattr(model, "n_features_in_"):
    print(f"Количество признаков: {model.n_features_in_}")

if hasattr(model, "classes_"):
    print(f"Классы модели: {model.classes_}")

if hasattr(model, "feature_names_in_"):
    print("\nНазвания признаков:")
    for index, name in enumerate(model.feature_names_in_):
        print(f"{index + 1:3}. {name}")
else:
    print("\nНазвания признаков в модели не сохранены.")

if hasattr(model, "feature_importances_"):
    print("\nПервые 20 важных признаков:")
    importances = model.feature_importances_

    indices = importances.argsort()[::-1][:20]

    for index in indices:
        print(
            f"Признак {index:3}: "
            f"{importances[index]:.6f}"
        )

print("\nПроверка завершена.")
