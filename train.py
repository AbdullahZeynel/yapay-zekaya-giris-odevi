"""Rakam Tanıma Stüdyosu için model eğitimi.

scikit-learn'in 8x8 el yazısı rakam veri seti (load_digits) üzerinde
StandardScaler + SVC(probability=True) pipeline'ını eğitir; modeli ve
değerlendirme metriklerini proje klasörüne kaydeder.

Çalıştırmak için: ./.venv/bin/python train.py
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import joblib
from sklearn.datasets import load_digits
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.joblib"
METRICS_PATH = BASE_DIR / "metrics.json"

RANDOM_STATE = 42
TEST_SIZE = 0.2
CLASSES = list(range(10))


def build_model() -> Pipeline:
    """Ölçekleme ve olasılık tahmini yapabilen SVC'yi tek pipeline'da birleştirir."""
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "svc",
                SVC(
                    C=10,
                    gamma=0.001,
                    kernel="rbf",
                    probability=True,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )


def main() -> None:
    digits = load_digits()
    X = digits.data.astype(float)
    y = digits.target.astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    model = build_model()
    # scikit-learn 1.9+ bu sürümde probability=True için bilgilendirici bir
    # FutureWarning veriyor; istenen pipeline korunuyor, eğitim çıktısı temiz kalıyor.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r".*`probability` parameter was deprecated.*",
            category=FutureWarning,
        )
        model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = float(accuracy_score(y_test, y_pred))
    macro_f1 = float(f1_score(y_test, y_pred, average="macro"))
    cm = confusion_matrix(y_test, y_pred, labels=CLASSES)

    metrics = {
        "dataset": {
            "name": "sklearn.datasets.load_digits",
            "n_samples": int(digits.data.shape[0]),
            "n_features": int(digits.data.shape[1]),
            "n_classes": len(CLASSES),
            "image_shape": [8, 8],
            "pixel_min": int(digits.data.min()),
            "pixel_max": int(digits.data.max()),
        },
        "split": {
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
            "stratify": True,
            "n_train": int(len(y_train)),
            "n_test": int(len(y_test)),
        },
        "model": {
            "pipeline": "StandardScaler + SVC",
            "kernel": "rbf",
            "C": 10,
            "gamma": 0.001,
            "probability": True,
            "random_state": RANDOM_STATE,
        },
        "accuracy": round(accuracy, 6),
        "macro_f1": round(macro_f1, 6),
        "classes": CLASSES,
        "confusion_matrix": cm.astype(int).tolist(),
        "confusion_matrix_axes": "satırlar: gerçek sınıf, sütunlar: tahmin edilen sınıf",
    }

    joblib.dump(model, MODEL_PATH, compress=3)
    METRICS_PATH.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"Eğitim kümesi: {len(y_train)} örnek")
    print(f"Test kümesi:   {len(y_test)} örnek")
    print(f"Doğruluk:      {accuracy:.4f}")
    print(f"Makro F1:      {macro_f1:.4f}")
    print("Karmaşıklık matrisi (satır: gerçek, sütun: tahmin):")
    print(cm)
    print(f"Kaydedildi: {MODEL_PATH.name}, {METRICS_PATH.name}")


if __name__ == "__main__":
    main()
