from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

from normalizer import clean_text, normalize_for_model

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "symptoms_codeswitch_combined.csv"
MODEL_PATH = ROOT / "models" / "triage_pipeline.joblib"
REPORT_FIG = ROOT / "reports" / "evaluation_summary.png"


def make_pipeline() -> Pipeline:
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), analyzer="char_wb", min_df=2)),
            ("lr", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
        ]
    )


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    df["raw_clean"] = df["raw_text"].apply(clean_text)
    df["norm_text"] = df["raw_text"].apply(normalize_for_model)

    y = df["urgency"]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    raw_cv_f1 = cross_val_score(make_pipeline(), df["raw_clean"], y, cv=cv, scoring="f1_macro").mean()
    norm_cv_f1 = cross_val_score(make_pipeline(), df["norm_text"], y, cv=cv, scoring="f1_macro").mean()

    X_train_r, X_test_r, X_train_n, X_test_n, y_train, y_test = train_test_split(
        df["raw_clean"], df["norm_text"], y, test_size=0.25, random_state=42, stratify=y
    )

    raw_clf = make_pipeline().fit(X_train_r, y_train)
    norm_clf = make_pipeline().fit(X_train_n, y_train)

    raw_preds = raw_clf.predict(X_test_r)
    norm_preds = norm_clf.predict(X_test_n)

    print(f"Dataset rows: {len(df)}")
    print(f"5-Fold CV Macro-F1 (Raw Text):        {raw_cv_f1:.4f}")
    print(f"5-Fold CV Macro-F1 (Normalized Text): {norm_cv_f1:.4f}")
    print(f"Test Accuracy (Raw):                  {accuracy_score(y_test, raw_preds):.4f}")
    print(f"Test Accuracy (Normalized):           {accuracy_score(y_test, norm_preds):.4f}")
    print(f"Test Macro-F1 (Normalized):           {f1_score(y_test, norm_preds, average='macro'):.4f}")
    print("\n=== Test Classification Report (Normalized Text) ===")
    print(classification_report(y_test, norm_preds, zero_division=0))

    # Save full model trained on all data for Streamlit demo
    full_model = make_pipeline().fit(df["norm_text"], y)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(full_model, MODEL_PATH)
    print(f"Saved model -> {MODEL_PATH}")

    # Plot Confusion Matrix + Raw vs Normalized CV F1
    REPORT_FIG.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    ConfusionMatrixDisplay.from_predictions(
        y_test, norm_preds, labels=["Routine", "Urgent", "Emergency"], ax=axes[0], cmap="Blues"
    )
    axes[0].set_title("Confusion Matrix (Normalized Text)")

    axes[1].bar(["Raw Text", "Normalized Text"], [raw_cv_f1, norm_cv_f1], color=["#9CA3AF", "#1D4ED8"])
    axes[1].set_ylim(0, 1.08)
    axes[1].set_ylabel("5-Fold CV Macro-F1")
    axes[1].set_title("Raw vs. Normalized Triage Performance")
    for idx, val in enumerate([raw_cv_f1, norm_cv_f1]):
        axes[1].text(idx, val + 0.02, f"{val:.3f}", ha="center", fontweight="bold")

    plt.tight_layout()
    plt.savefig(REPORT_FIG, dpi=180)
    print(f"Saved chart -> {REPORT_FIG}")


if __name__ == "__main__":
    main()
