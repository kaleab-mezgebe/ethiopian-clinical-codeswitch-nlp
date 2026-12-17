import sys
from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from normalizer import clean_text, extract_normalized_symptoms, normalize_for_model

MODEL_PATH = ROOT / "models" / "triage_pipeline.joblib"
DATA_PATH = ROOT / "data" / "symptoms_codeswitch_combined.csv"
CORPUS_IMG = ROOT / "reports" / "corpus_stats.png"
EVAL_IMG = ROOT / "reports" / "evaluation_summary.png"

st.set_page_config(
    page_title="Ethiopian Clinical Code-Switch Normalizer",
    page_icon="🩺",
    layout="wide",
)

PRESETS = {
    "Tigrigna (Latin) + EN": "wodey bzu fever alewo, kab timali jemiru shefta wexiuni",
    "Emergency (Amharic + EN + Latin)": "ህሙም ከፍተኛ chest pain እና breathing chigir alebet",
    "Routine (Tigrigna Ge'ez + EN)": "ቀሊል headache ከምኡውን ድኻም ይስምዓኒ ኣሎ",
    "Urgent (Amharic Latin + EN)": "ketilant jemiro keftegna rash ena vomiting alebign",
}

ACTION_GUIDANCE = {
    "Emergency": "Immediate emergency escalation recommended (red-flag symptoms detected).",
    "Urgent": "Same-day clinical evaluation recommended at a health center or clinic.",
    "Routine": "Non-urgent presentation; standard outpatient advice and monitoring.",
}

if "symptom_input" not in st.session_state:
    st.session_state.symptom_input = PRESETS["Tigrigna (Latin) + EN"]

@st.cache_resource
def load_model():
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    if DATA_PATH.exists():
        df = pd.read_csv(DATA_PATH)
        pipe = Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), analyzer="char_wb", min_df=2)),
                ("lr", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
            ]
        )
        pipe.fit(df["raw_text"].apply(normalize_for_model), df["urgency"])
        return pipe
    return None

model = load_model()

with st.sidebar:
    st.header("About This Project")
    st.write(
        "Normalizes **Tigrigna (Ge'ez & Latin)**, **Amharic (Ge'ez & Latin)**, and **English** "
        "clinical notes into standardized symptom concepts and triage urgency."
    )
    st.metric("Training Corpus", "417 sentences")
    st.metric("5-Fold CV Macro-F1", "0.6854")
    st.metric("Emergency Recall", "78%")
    st.caption("Sources: Curated Code-Switch + Hugging Face (`tigrinya-medical-healthcare-corpus`, `afrihealth-multilingual`, `tico19-amharic-clinical-mt-audit`).")

st.title("Ethiopian Clinical Code-Switched Symptom Normalizer")
st.caption("Tigrigna (Ge'ez & Latin)  •  Amharic (Ge'ez & Latin)  •  English  |  NLP Normalization & Triage Classifier")

tab_demo, tab_insights = st.tabs(["Live Triage Demo", "Corpus & Evaluation Insights"])

with tab_demo:
    st.markdown("**Try a one-click example:**")
    btn_cols = st.columns(len(PRESETS))
    for col, (label, text) in zip(btn_cols, PRESETS.items()):
        if col.button(label, use_container_width=True):
            st.session_state.symptom_input = text

    sample = st.text_area(
        "Or type / paste a patient or health-worker symptom note:",
        key="symptom_input",
        height=90,
        placeholder="e.g., kab timali jemiru hayal shifta ena fever alebign",
    )

    if sample.strip():
        symptoms = extract_normalized_symptoms(sample)
        cleaned = clean_text(sample)
        norm_text = normalize_for_model(sample)

        left, right = st.columns([1, 1], gap="large")

        with left:
            st.subheader("1. Standardized Symptoms")
            if symptoms:
                st.success("  •  ".join(s.replace("_", " ").title() for s in symptoms))
                st.caption("Canonical tags: `" + "`, `".join(symptoms) + "`")
            else:
                st.warning("No lexicon symptom matched directly; relying on character n-gram model.")

            with st.expander("Linguistic Normalization Details", expanded=True):
                st.markdown("**Cleaned (Ge'ez homophones + Latin variants collapsed):**")
                st.code(cleaned, language=None)
                st.markdown("**Model Input (Enriched with Canonical Tokens):**")
                st.code(norm_text, language=None)

        with right:
            st.subheader("2. Predicted Triage Urgency")
            if model is not None:
                pred = model.predict([norm_text])[0]
                probs = model.predict_proba([norm_text])[0]
                classes = list(model.classes_)
                prob_map = {c: float(p) for c, p in zip(classes, probs)}
                conf = prob_map[pred] * 100

                if pred == "Emergency":
                    st.error(f"**{pred.upper()}** ({conf:.1f}% confidence)")
                elif pred == "Urgent":
                    st.warning(f"**{pred.upper()}** ({conf:.1f}% confidence)")
                else:
                    st.info(f"**{pred.upper()}** ({conf:.1f}% confidence)")

                st.write(ACTION_GUIDANCE.get(pred, ""))

                st.markdown("**Class Probability Breakdown:**")
                prob_df = pd.DataFrame(
                    {"Urgency": ["Emergency", "Urgent", "Routine"],
                     "Probability": [prob_map.get("Emergency", 0.0), prob_map.get("Urgent", 0.0), prob_map.get("Routine", 0.0)]}
                ).set_index("Urgency")
                st.bar_chart(prob_df)
            else:
                st.info("Model file not found. Run `python3 src/train_baseline.py` first.")

with tab_insights:
    st.subheader("Corpus & Model Evaluation")
    c1, c2 = st.columns(2)
    with c1:
        if CORPUS_IMG.exists():
            st.image(str(CORPUS_IMG), caption="Script & Language Mix Distribution (417 deduplicated sentences)")
    with c2:
        if EVAL_IMG.exists():
            st.image(str(EVAL_IMG), caption="Confusion Matrix & Raw vs. Normalized 5-Fold CV Macro-F1")

st.divider()
st.caption("Research & educational NLP prototype only — not a certified medical device or substitute for clinical care.")
