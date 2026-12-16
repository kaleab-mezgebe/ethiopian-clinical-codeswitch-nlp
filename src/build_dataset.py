"""Generate a balanced 360-row code-switched Ethiopian clinical symptom corpus."""

import csv
import random
from pathlib import Path

from normalizer import extract_normalized_symptoms

OUT_PATH = Path(__file__).resolve().parent.parent / "data" / "symptoms_codeswitch.csv"

ROUTINE_TEMPLATES = [
    ("ቀሊል {s} ኣለኒ ግን ደሓን እየ", "ti"),
    ("ንኽልተ መዓልቲ ንእሽቶ {s} ይስምዓኒ ኣሎ", "ti-en"),
    ("qelil {s} aleni gin dehan eye", "latin-ti-en"),
    ("ቀላል {s} አለብኝ ለሁለት ቀን", "am-en"),
    ("qelal {s} alebign lehulet qen", "latin-am-en"),
    ("mild {s} for two days without fever", "en"),
    ("patient reports slight {s} and tiredness", "en"),
    ("ንእሽቶ {s} እና ድኻም ይስምዓኒ", "ti-en"),
    ("nishto {s} ena dikam yisemani", "latin-ti-en"),
    ("ትንሽ {s} እና ድካም አለብኝ", "am-en"),
    ("tinish {s} ena dekam alebign", "latin-am-en"),
    ("occasional {s} since yesterday morning", "en"),
]

URGENT_TEMPLATES = [
    ("ካብ ትማሊ ጀሚሩ ሓያል {s} ወጺኡኒ", "ti"),
    ("kab timali jemiru hayal {s} wexiuni", "latin-ti-en"),
    ("ከትላንት ጀምሮ ከፍተኛ {s} አለብኝ", "am-en"),
    ("ketilant jemiro keftegna {s} alebign", "latin-am-en"),
    ("wodey bzu {s} alewo, needs clinic check", "latin-ti-en"),
    ("persistent {s} getting worse over 24 hours", "en"),
    ("ንሰለስተ መዓልቲ ዝጸንሐ {s} ምስ ሕበጥ", "ti-en"),
    ("seleste mealti ztsenhe {s} mis hibet", "latin-ti-en"),
    ("ለሶስት ቀን የቆየ {s} እና እብጠት አለ", "am-en"),
    ("lesost qen yeqoye {s} ena ibtet ale", "latin-am-en"),
    ("moderate to severe {s} affecting sleep", "en"),
    ("ህሙም {s} እና {s2} ኣለዎ ሎሚ", "ti-en"),
]

EMERGENCY_TEMPLATES = [
    ("ህሙም ሓያል {s} እና {s2} ኣለዎ ህጹጽ እዩ", "ti-en"),
    ("himum hayal {s} ena {s2} alewo hitsuts eyu", "latin-ti-en"),
    ("ህሙም ከፍተኛ {s} እና {s2} አለበት አስቸኳይ", "am-en"),
    ("himum keftegna {s} ena {s2} alebet ascheqway", "latin-am-en"),
    ("emergency patient with sudden {s} and {s2}", "en"),
    ("ab afunchey bzu {s} ywexi alo", "latin-ti"),
    ("ራሱን ስቷል ከፍተኛ {s} አለው", "am"),
    ("rasun situal keftegna {s} alew", "latin-am"),
    ("severe {s} with {s2} started 30 minutes ago", "en"),
    ("ብዙሕ {s} ምስ {s2} ተራእዩዎ", "ti-en"),
    ("bzuh {s} mis {s2} teraeyuwo", "latin-ti-en"),
    ("acute {s} and {s2} requiring immediate referral", "en"),
]

ROUTINE_TERMS = {
    "ti": ["headache", "dry skin", "ሰዓል", "ድኻም", "ጉሮሮ ቃንዛ", "ንቑጽ ቆርበት"],
    "ti-en": ["headache", "dry skin", "cough", "sore throat", "fatigue", "itching"],
    "latin-ti-en": ["headache", "dry skin", "cough", "sore throat", "guroro qanza", "dikam"],
    "am-en": ["headache", "dry skin", "cough", "sore throat", "fatigue", "ማሳከክ"],
    "latin-am-en": ["headache", "dry skin", "cough", "sore throat", "ras mitat", "sal"],
    "en": ["headache", "dry skin", "cough", "sore throat", "fatigue", "mild itching"],
}

URGENT_TERMS = {
    "ti": ["ሽፍታ", "ትኩሳት", "ውጽኣት", "ምምላስ", "ከብዲ ቃንዛ", "ጽልግልግ"],
    "ti-en": ["rash", "fever", "diarrhea", "vomiting", "allergy", "swelling"],
    "latin-ti-en": ["shifta", "shefta", "tiqusat", "tikusat", "rash", "allergy"],
    "am-en": ["rash", "fever", "diarrhea", "vomiting", "allergy", "ሽፍታ"],
    "latin-am-en": ["shifta", "tikusat", "fever", "rash", "allergy", "masakek"],
    "en": ["skin rash", "high fever", "persistent diarrhea", "vomiting", "allergy", "swelling"],
}

EMERGENCY_PAIRS = [
    ("chest pain", "breathing chigir"),
    ("chest pain", "shortness of breath"),
    ("ደረት ቃንዛ", "ምስትንፋስ ጸገም"),
    ("deret qanza", "breathing chegir"),
    ("bleeding", "dizziness"),
    ("ደም", "ጽልግልግ"),
    ("unconscious", "seizure"),
    ("ራሱን ስቷል", "ትኩሳት"),
    ("fever", "confusion"),
    ("tiqusat", "melsi meqeyar"),
    ("abdominal pain", "vomiting"),
    ("seizure", "breathing difficulty"),
]


def main() -> None:
    rng = random.Random(42)
    rows = []
    idx = 1

    # 120 Routine
    for i in range(120):
        tmpl, lang = ROUTINE_TEMPLATES[i % len(ROUTINE_TEMPLATES)]
        term = rng.choice(ROUTINE_TERMS[lang])
        raw = tmpl.format(s=term)
        syms = "|".join(extract_normalized_symptoms(raw)) or "general_mild"
        rows.append([idx, raw, lang, syms, "Routine"])
        idx += 1

    # 120 Urgent
    for i in range(120):
        tmpl, lang = URGENT_TEMPLATES[i % len(URGENT_TEMPLATES)]
        terms = URGENT_TERMS[lang]
        s1 = rng.choice(terms)
        s2 = rng.choice([t for t in terms if t != s1])
        raw = tmpl.format(s=s1, s2=s2)
        syms = "|".join(extract_normalized_symptoms(raw)) or "general_urgent"
        rows.append([idx, raw, lang, syms, "Urgent"])
        idx += 1

    # 120 Emergency
    for i in range(120):
        tmpl, lang = EMERGENCY_TEMPLATES[i % len(EMERGENCY_TEMPLATES)]
        s1, s2 = EMERGENCY_PAIRS[i % len(EMERGENCY_PAIRS)]
        raw = tmpl.format(s=s1, s2=s2)
        syms = "|".join(extract_normalized_symptoms(raw)) or "emergency_unspecified"
        rows.append([idx, raw, lang, syms, "Emergency"])
        idx += 1

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "raw_text", "language_mix", "normalized_symptoms", "urgency"])
        writer.writerows(rows)

    print(f"Generated {len(rows)} rows -> {OUT_PATH}")


if __name__ == "__main__":
    main()
