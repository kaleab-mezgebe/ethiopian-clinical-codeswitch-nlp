# Master Prompt to Build & Expand This Project

Copy and paste this prompt whenever you want to expand this project (e.g., in Antigravity, VS Code, or Google Colab):

---

> I am building an open-source Linguistic Data Science project in `06_Technical_Projects/ethiopian-clinical-codeswitch-nlp/` called **Ethiopian Clinical Code-Switched Symptom Normalizer & Triage Classifier** (supporting Tigrigna, Amharic, English, and Latin transliteration).
>
> Help me take this starter repo to a portfolio-grade, publication-style GitHub project for my **Erasmus Mundus (EMLDS)** and **ASU MSIT** applications by doing the following step by step:
> 1. **Expand the Dataset (`data/symptoms_codeswitch.csv`):** Help me curate 300–500 realistic, balanced clinical symptom sentences across `ti`, `am`, `en`, `ti-en`, `am-en`, and `latin-ti/am` with clean `normalized_symptoms` and `urgency` (`Routine`, `Urgent`, `Emergency`) labels.
> 2. **Upgrade the Normalizer (`src/normalizer.py`):** Add Ge'ez homophone/character normalization (e.g., `ሀ/ሐ/ኀ`, `ሰ/ሠ`, `አ/ዐ`, `ጸ/ፀ`), Latin transliteration spelling-variant rules, and unit tests.
> 3. **Corpus & Linguistic Analysis Notebook (`notebooks/analysis_and_eval.ipynb`):** Compute code-switching ratio, script distribution, vocabulary/type-token statistics, and compare **Raw Text vs. Normalized Text** on `TF-IDF + Logistic Regression` and `AfroXLMR` (or `XLM-RoBERTa`), including a confusion matrix and qualitative error analysis.
> 4. **Deployable Demo (`app.py`):** Connect the trained model to `app.py` so users can test live sentences and see extracted symptoms + predicted urgency with confidence scores, ready for **Streamlit Community Cloud** or **Hugging Face Spaces**.
> 5. **Documentation:** Polish `README.md` with evaluation tables, charts, and a clear ethical/clinical disclaimer.
