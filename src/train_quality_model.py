import sys

# pyrefly: ignore [missing-import]
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from config import QUALITY_DATASET_PATH, QUALITY_MODEL_PATH, MODELS_DIR


def main():
    if not QUALITY_DATASET_PATH.exists():
        print(f"Dataset belum ada: {QUALITY_DATASET_PATH}")
        print("Buat dulu dengan: python src/collect_dataset.py --type quality")
        sys.exit(1)

    df = pd.read_csv(QUALITY_DATASET_PATH)

    if df.empty:
        print("Dataset quality masih kosong.")
        sys.exit(1)

    feature_columns = [col for col in df.columns if col.startswith(("x", "y", "z"))]

    X = df[feature_columns]
    y = df["label"].astype(str)

    if y.nunique() < 2:
        print("Minimal butuh 2 label berbeda untuk training.")
        print("Rekam lebih banyak gesture dulu.")
        sys.exit(1)

    stratify = y if y.value_counts().min() >= 2 else None

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=stratify
    )

    model = RandomForestClassifier(
        n_estimators=250,
        random_state=42
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print("=" * 60)
    print("QUALITY MODEL TRAINING RESULT")
    print("=" * 60)
    print(f"Samples total : {len(df)}")
    print(f"Labels        : {sorted(y.unique())}")
    print(f"Accuracy      : {acc:.4f}")
    print()
    print("Classification Report:")
    print(classification_report(y_test, y_pred))
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, y_pred))

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, QUALITY_MODEL_PATH)

    print()
    print(f"Model tersimpan di: {QUALITY_MODEL_PATH}")


if __name__ == "__main__":
    main()
