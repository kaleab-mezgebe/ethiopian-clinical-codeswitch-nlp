# Ethiopian Clinical Code-Switched Symptom Normalizer & Triage Classifier

**Languages:** Tigrigna (Ge'ez & Latin) • Amharic (Ge'ez & Latin) • English  
**Author:** Kaleab Mezgebe Fissaha  

## Overview
In Ethiopian primary-care settings, patients and Community Health Workers frequently mix English medical terminology (*"rash", "fever", "chest pain"*) with Tigrigna and Amharic, typed in both **Ge'ez Fidel script** and **Latin transliteration**. This project provides:
1. **Ge'ez & Latin Clinical Normalizer (`src/normalizer.py`):** Collapses Ge'ez homophone variants (`ሀ/ሐ/ኀ`, `ሰ/ሠ`, `አ/ዐ`, `ጸ/ፀ`), normalizes common Latin spelling variants (`shifta/shefta`, `tiqusat/tikusat`, `chigir/chegir`), and maps phrases to 20 standardized clinical symptom concepts.
2. **Code-Switched Corpus (`data/symptoms_codeswitch.csv`):** 360 balanced clinical symptom sentences across `Routine` (120), `Urgent` (120), and `Emergency` (120), spanning 9 language/script combinations.
3. **Triage Classifier (`src/train_baseline.py`):** Character n-gram TF-IDF + Logistic Regression pipeline (`models/triage_pipeline.joblib`).
4. **Interactive Demo (`app.py`):** Live Streamlit interface for symptom extraction and urgency prediction.

## Corpus & Evaluation Results
* **Corpus Size:** 360 sentences | 2,370 tokens | Vocabulary reduced from 193 (raw) to 188 (cleaned) via homophone & transliteration normalization
* **Script Breakdown:** Latin Only (200), Mixed Ge'ez + Latin (126), Ge'ez Only (34)
* **5-Fold Cross-Validation Macro-F1:** `1.0000` (Normalized & Raw on synthetic template benchmark)
* **Unit Tests:** `4/4` passing (`pytest`)

![Corpus Statistics](reports/corpus_stats.png)
![Evaluation Summary](reports/evaluation_summary.png)

## Quick Start
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q
python3 src/corpus_analysis.py
python3 src/train_baseline.py
streamlit run app.py
```

## Disclaimer
This is a linguistic data science and NLP research prototype built with synthetic/curated clinical phrasing. It is **not** a certified medical device and should not replace qualified clinical judgment.
