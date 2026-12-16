from pathlib import Path
import joblib
import streamlit as st
from src.normalizer import clean_text, extract_normalized_symptoms, normalize_for_model

MODEL_PATH = Path(__file__).resolve().parent / "models" / "triage_pipeline.joblib"

st.set_page_config(page_title="Ethiopian Clinical Code-Switch Normalizer", layout="centered")
st.title("Ethiopian Clinical Code-Switched Symptom Normalizer")
st.caption("Supports Tigrigna (Ge'ez & Latin), Amharic (Ge'ez & Latin), and English")

model = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None

sample = st.text_input(
    "Enter a patient or health-worker symptom note:",
    value="wodey bzu fever alewo, kab timali jemiru shefta wexiuni",
)

if sample:
    symptoms = extract_normalized_symptoms(sample)
    norm_text = normalize_for_model(sample)

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Extracted Symptoms")
        if symptoms:
            st.success(", ".join(symptoms))
        else:
            st.warning("No known symptom terms matched yet.")

    with col2:
        st.subheader("Predicted Triage Urgency")
        if model is not None:
            pred = model.predict([norm_text])[0]
            probs = model.predict_proba([norm_text])[0]
            conf = max(probs) * 100
            if pred == "Emergency":
                st.error(f"{pred} ({conf:.1f}% confidence)")
            elif pred == "Urgent":
                st.warning(f"{pred} ({conf:.1f}% confidence)")
            else:
                st.info(f"{pred} ({conf:.1f}% confidence)")
        else:
            st.info("Run `python3 src/train_baseline.py` to load the trained model.")

    st.subheader("Normalized Text for Downstream Model")
    st.code(norm_text)
    st.caption(f"Cleaned input: {clean_text(sample)}")

st.divider()
st.caption(
    "Research & educational prototype only — not a substitute for professional medical diagnosis or emergency care."
)
