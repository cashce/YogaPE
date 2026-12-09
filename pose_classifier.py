import argparse
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

try:
    from xgboost import XGBClassifier

    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

FEATURE_COLS = [
    "left_elbow",
    "right_elbow",
    "left_knee",
    "right_knee",
    "left_hip",
    "right_hip",
    "left_shoulder",
    "right_shoulder",
    "torso_alignment",
]

MIRROR_SWAP_PAIRS = [
    ("left_elbow", "right_elbow"),
    ("left_knee", "right_knee"),
    ("left_hip", "right_hip"),
    ("left_shoulder", "right_shoulder"),
]

SUPPORTED_MODELS = ("rf", "xgb", "svm", "ann")


def augment_left_right_mirror(df: pd.DataFrame) -> pd.DataFrame:
    """
    Duplicates rows with swapped left/right joint angles so classifiers
    recognize asymmetric poses regardless of which side faces the webcam.
    """
    mirrored = df.copy()
    for left_col, right_col in MIRROR_SWAP_PAIRS:
        mirrored[left_col] = df[right_col].values
        mirrored[right_col] = df[left_col].values
    return pd.concat([df, mirrored], ignore_index=True)


def build_classifier(model_type: str):
    """
    Instantiates the requested classifier with preprocessing pipelines
    where required (StandardScaler for SVM and ANN).
    """
    model_type = model_type.lower().strip()

    if model_type == "rf":
        return RandomForestClassifier(
            n_estimators=100,
            max_depth=None,
            min_samples_split=2,
            random_state=42,
            n_jobs=-1,
        )

    if model_type == "xgb":
        if not XGBOOST_AVAILABLE:
            raise ImportError(
                "xgboost is not installed. Run `pip install xgboost` to use model_type='xgb'."
            )
        return XGBClassifier(
            n_estimators=150,
            max_depth=5,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="mlogloss",
            random_state=42,
            n_jobs=-1,
        )

    if model_type == "svm":
        # RBF kernel with Z-score feature scaling and probability calibration
        return Pipeline([
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="rbf", C=10.0, gamma="scale", probability=True, random_state=42)),
        ])

    if model_type == "ann":
        # 2-hidden-layer Multi-Layer Perceptron (128 -> 64 ReLU units) with Z-score scaling
        return Pipeline([
            ("scaler", StandardScaler()),
            (
                "clf",
                MLPClassifier(
                    hidden_layer_sizes=(128, 64),
                    activation="relu",
                    solver="adam",
                    alpha=1e-3,
                    max_iter=600,
                    random_state=42,
                ),
            ),
        ])

    raise ValueError(f"Unsupported model_type '{model_type}'. Choose from {SUPPORTED_MODELS}.")


def train_and_evaluate(
    csv_path: str = "joint_angles.csv",
    model_out_path: str = "pose_rf_classifier.joblib",
    model_type: str = "rf",
):
    df = pd.read_csv(csv_path)

    # Encode string pose labels to integer IDs [0..K-1] (required by XGBoost and consistent across all models)
    label_encoder = LabelEncoder()
    label_encoder.fit(df["pose_label"])
    classes = list(label_encoder.classes_)

    # Split BEFORE mirroring so mirrored copies of test rows never leak into training
    train_df, test_df = train_test_split(
        df, test_size=0.20, random_state=42, stratify=df["pose_label"]
    )

    train_aug_df = augment_left_right_mirror(train_df)
    X_train = train_aug_df[FEATURE_COLS]
    y_train = label_encoder.transform(train_aug_df["pose_label"])

    X_test = test_df[FEATURE_COLS]
    y_test = label_encoder.transform(test_df["pose_label"])

    clf = build_classifier(model_type)
    clf.fit(X_train, y_train)

    # Evaluate on unaugmented held-out test set
    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")

    print(f"=== Model: {model_type.upper()} ===")
    print(f"Held-Out Test Accuracy (Mirrored Train): {acc:.4f}")
    print(f"Held-Out Test Macro F1:                  {macro_f1:.4f}\n")
    print("Classification Report:")
    print(classification_report(y_test, y_pred, target_names=classes))

    # Retrain on 100% of mirrored dataset before exporting for real-time webcam inference
    full_aug_df = augment_left_right_mirror(df)
    X_full = full_aug_df[FEATURE_COLS]
    y_full = label_encoder.transform(full_aug_df["pose_label"])

    final_clf = build_classifier(model_type)
    final_clf.fit(X_full, y_full)

    artifact = {
        "model": final_clf,
        "model_type": model_type.lower(),
        "feature_cols": FEATURE_COLS,
        "classes": classes,
    }
    joblib.dump(artifact, model_out_path)
    print(f"Saved {model_type.upper()} classifier ({len(full_aug_df)} samples) to '{model_out_path}'\n")
    return artifact


def benchmark_all_models(csv_path: str = "joint_angles.csv"):
    """Trains and compares all available classifiers on the same train/test split."""
    available = [m for m in SUPPORTED_MODELS if m != "xgb" or XGBOOST_AVAILABLE]
    for model_name in available:
        out_file = f"pose_{model_name}_classifier.joblib"
        train_and_evaluate(csv_path=csv_path, model_out_path=out_file, model_type=model_name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train a yoga pose classifier from kinematic angles.")
    parser.add_argument(
        "--model",
        type=str,
        default="rf",
        choices=[*SUPPORTED_MODELS, "all"],
        help="Classifier architecture to train: 'rf', 'xgb', 'svm', 'ann', or 'all' to benchmark all.",
    )
    parser.add_argument("--csv", type=str, default="joint_angles.csv", help="Path to joint angles CSV.")
    parser.add_argument(
        "--out",
        type=str,
        default="pose_rf_classifier.joblib",
        help="Output .joblib path (defaults to pose_rf_classifier.joblib so yoga_pose_app.py loads it automatically).",
    )
    args = parser.parse_args()

    if args.model == "all":
        benchmark_all_models(csv_path=args.csv)
    else:
        train_and_evaluate(csv_path=args.csv, model_out_path=args.out, model_type=args.model)