"""Train and evaluate the HUSS HUSS dab sequence classifier."""
from pathlib import Path
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "training_data.npz"
MODEL = ROOT / "dab_classifier.joblib"

def main():
    if not DATA.exists():
        raise SystemExit("training_data.npz not found. Run: python collect_training_data.py")
    loaded = np.load(DATA)
    clips, labels = loaded["X"], loaded["y"]
    if len(clips) < 20:
        raise SystemExit(f"Need at least 20 labelled clips; currently have {len(clips)}.")
    if len(np.unique(labels)) != 2:
        raise SystemExit("Dataset must contain both DAB (D) and NOT-DAB (N) clips.")
    if min(np.bincount(labels, minlength=2)) < 10:
        raise SystemExit("Collect at least 10 clips for each class before training.")
    X = clips.reshape(len(clips), -1)
    X_train, X_test, y_train, y_test = train_test_split(
        X, labels, test_size=0.25, random_state=42, stratify=labels
    )
    model = make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(
            n_estimators=400, max_depth=14, min_samples_leaf=2,
            class_weight="balanced", random_state=42, n_jobs=-1
        ),
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)
    print(f"Test accuracy: {accuracy_score(y_test, predictions):.3f}")
    print("Confusion matrix [NOT-DAB, DAB]:")
    print(confusion_matrix(y_test, predictions, labels=[0, 1]))
    print(classification_report(y_test, predictions, target_names=["NOT-DAB", "DAB"], zero_division=0))
    joblib.dump(model, MODEL)
    print(f"Saved trained classifier: {MODEL}")

if __name__ == "__main__":
    main()
