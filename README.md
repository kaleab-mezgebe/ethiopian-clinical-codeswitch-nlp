# Ethiopian Clinical Code-Switched Symptom Normalizer & Triage Classifier

**Languages:** Tigrigna (Ge'ez & Latin) • Amharic (Ge'ez & Latin) • English  
**Author:** Kaleab Mezgebe Fissaha  

## Overview
In Ethiopian primary-care settings, patients and Community Health Workers frequently mix English medical terminology (*"rash", "fever", "chest pain"*) with Tigrigna and Amharic, typed in both **Ge'ez Fidel script** and **Latin transliteration**. This project provides:
1. **Ge'ez & Latin Clinical Normalizer (`src/normalizer.py`):** Collapses Ge'ez homophone variants (`ሀ/ሐ/ኀ`, `ሰ/ሠ`, `አ/ዐ`, `ጸ/ፀ`), normalizes common Latin spelling variants (`shifta/shefta`, `tiqusat/tikusat`, `chigir/chegir`), and maps phrases to 20 standardized clinical symptom concepts.
2. **Combined Code-Switched & Public Medical Corpus (`data/symptoms_codeswitch_combined.csv`):** 417 deduplicated sentences combining curated code-switched clinical notes with public Hugging Face datasets:
   * `lblommesteyn/tigrinya-medical-healthcare-corpus`
   * `witcher/afrihealth-multilingual`
   * `yanetng/tico19-amharic-clinical-mt-audit`
3. **Triage Classifier (`src/train_baseline.py`):** Character n-gram TF-IDF + Logistic Regression pipeline (`models/triage_pipeline.joblib`).
4. **Interactive Demo (`app.py`):** Live Streamlit interface for symptom extraction and urgency prediction.

## Corpus & Evaluation Results
* **Combined Corpus:** 417 unique sentences | 6,695 raw tokens → 6,771 cleaned tokens
* **Vocabulary Reduction:** `2,328` unique raw tokens → `2,035` unique cleaned tokens (**12.6% reduction** via Ge'ez homophone & Latin normalization)
* **Script Breakdown:** Latin Only (`277`), Ge'ez Only (`72`), Mixed Ge'ez + Latin (`68`)
* **5-Fold Cross-Validation Macro-F1:** Raw Text **`0.6785`** → Normalized Text **`0.6854`**
* **Held-Out Test Set (`n=105`):** Accuracy `0.65`, Macro-F1 `0.64`, **Emergency Recall `0.78`**
* **Unit Tests:** `4/4` passing (`pytest`)

![Corpus Statistics](reports/corpus_stats.png)
![Evaluation Summary](reports/evaluation_summary.png)

## Quick Start
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q
python3 src/fetch_hf_datasets.py
python3 src/corpus_analysis.py
python3 src/train_baseline.py
streamlit run app.py
```

## Disclaimer
This is a linguistic data science and NLP research prototype combining curated code-switched phrasing with public medical corpora. It is **not** a certified medical device and should not replace qualified clinical judgment.
