import re
import unicodedata
from typing import Dict, List

# Ge'ez Fidel homophone normalization map (collapses historically merged consonants)
GEEZ_HOMOPHONE_MAP = str.maketrans(
    {
        # Ha family -> ሀ
        "ሐ": "ሀ", "ሑ": "ሁ", "ሒ": "ሂ", "ሓ": "ሃ", "ሔ": "ሄ", "ሕ": "ህ", "ሖ": "ሆ",
        "ኀ": "ሀ", "ኁ": "ሁ", "ኂ": "ሂ", "ኃ": "ሃ", "ኄ": "ሄ", "ኅ": "ህ", "ኆ": "ሆ",
        # Se family -> ሰ
        "ሠ": "ሰ", "ሡ": "ሱ", "ሢ": "ሲ", "ሣ": "ሳ", "ሤ": "ሴ", "ሥ": "ስ", "ሦ": "ሶ",
        # A/E family -> አ
        "ዐ": "አ", "ዑ": "ኡ", "ዒ": "ኢ", "ዓ": "ኣ", "ዔ": "ኤ", "ዕ": "እ", "ዖ": "ኦ",
        # Tse family -> ጸ
        "ፀ": "ጸ", "ፁ": "ጹ", "ፂ": "ጺ", "ፃ": "ጻ", "ፄ": "ጼ", "ፅ": "ጽ", "ፆ": "ጾ",
    }
)

# Canonical clinical concept lexicon across English, Tigrigna (Ge'ez & Latin), and Amharic (Ge'ez & Latin)
SYMPTOM_LEXICON: Dict[str, List[str]] = {
    "skin_rash": ["rash", "skin rash", "ሽፍታ", "shifta", "shefta", "እንፍሩር", "enfrur", "lesion", "ቆርበት ሽፍታ"],
    "itching": ["itching", "itch", "itchy", "ይሀክኽ", "ይሓክኽ", "yhakik", "ማሳከክ", "masakek", "ሀከኽ"],
    "fever": ["fever", "high temp", "ትኩሳት", "tiqusat", "tikusat", "ረስኒ", "resni", "mukket"],
    "allergy": ["allergy", "allergic", "አለርጂ", "alerji"],
    "chest_pain": ["chest pain", "ደረት ቃንዛ", "deret qanza", "deret kanza", "የደረት ህመም", "deret himem"],
    "breathing_difficulty": [
        "shortness of breath",
        "breathing difficulty",
        "difficulty breathing",
        "breathing chigir",
        "breathing chegir",
        "መተንፈስ ችግር",
        "metenfes chigir",
        "ምስትንፋስ ጸገም",
        "mistinfas tsegem",
    ],
    "bleeding": ["bleeding", "blood", "ደም", "dem"],
    "headache": ["headache", "ርእሲ ህማም", "ርእሲ ሕማም", "rusi himam", "ራስ ምታት", "ras mitat"],
    "fatigue": ["fatigue", "tiredness", "weakness", "ድኻም", "dikam", "dekam", "ድካም"],
    "diarrhea": ["diarrhea", "ውጽአት", "ውጽኣት", "witsat", "ተቅማጥ", "teqmat"],
    "vomiting": ["vomiting", "vomit", "ምምላስ", "mimlas", "ማስመለስ", "masmeles"],
    "abdominal_pain": ["abdominal pain", "stomach pain", "ከብዲ ቃንዛ", "kebdi qanza", "የሆድ ህመም", "hod himem"],
    "cough": ["cough", "coughing", "ሰአል", "ሰዓል", "seal", "ሳል", "sal"],
    "sore_throat": ["sore throat", "ጉሮሮ ቃንዛ", "guroro qanza", "የጉሮሮ ህመም", "guroro himem"],
    "unconscious": ["unconscious", "fainted", "ራሱን ስቷል", "rasun situal", "ውድቀት", "widqet"],
    "seizure": ["seizure", "convulsion", "መንቀጥቀጥ", "menqetqet"],
    "confusion": ["confusion", "disoriented", "melsi meqeyar", "መልሲ ምቕያር"],
    "dry_skin": ["dry skin", "ንቑጽ ቆርበት", "niquts qorbet", "ደረቅ ቆዳ", "dereq qoda"],
    "swelling": ["swelling", "swollen", "ሕበጥ", "hibet", "እብጠት", "ibtet"],
    "dizziness": ["dizziness", "dizzy", "ጽልግልግ", "tsilgilig", "ማዞር", "mazor"],
}


def normalize_geez_homophones(text: str) -> str:
    """Collapse Ge'ez homophone variants to canonical Fidel characters."""
    return text.translate(GEEZ_HOMOPHONE_MAP)


def normalize_latin_variants(text: str) -> str:
    """Normalize common Ethiopian Latin-transliteration spelling variations."""
    replacements = [
        (r"\bchigir\b|\bchegir\b", "chigir"),
        (r"\btikusat\b|\btiqusat\b", "tiqusat"),
        (r"\bshefta\b|\bshifta\b", "shifta"),
        (r"\bkanza\b|\bqanza\b", "qanza"),
        (r"\bdekam\b|\bdikam\b", "dikam"),
    ]
    for pattern, repl in replacements:
        text = re.sub(pattern, repl, text)
    return text


def clean_text(text: str) -> str:
    """Normalize Unicode, Ge'ez homophones, Latin variants, and punctuation."""
    text = unicodedata.normalize("NFC", str(text)).strip().lower()
    text = normalize_geez_homophones(text)
    text = normalize_latin_variants(text)
    text = re.sub(r"[,.;:!?/\\()\"']+", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def extract_normalized_symptoms(text: str) -> List[str]:
    """Extract standardized clinical symptom tags from code-switched Ge'ez/Latin/English text."""
    cleaned = clean_text(text)
    found: List[str] = []
    for canonical, variants in SYMPTOM_LEXICON.items():
        for variant in variants:
            norm_var = clean_text(variant)
            if norm_var and norm_var in cleaned:
                found.append(canonical)
                break
    return found


def normalize_for_model(text: str) -> str:
    """Append canonical symptom tokens to cleaned text for downstream classification."""
    cleaned = clean_text(text)
    tags = extract_normalized_symptoms(cleaned)
    if not tags:
        return cleaned
    return f"{cleaned} " + " ".join(f"SYM_{t.upper()}" for t in tags)


if __name__ == "__main__":
    examples = [
        "wodey bzu fever alewo, kab timali jemiru shefta wexiuni",
        "ህሙም ከፍተኛ chest pain እና breathing chegir alebet",
        "ቀሊል headache ከምኡውን ድኻም ይስምዓኒ ኣሎ",
    ]
    for ex in examples:
        print("RAW:       ", ex)
        print("SYMPTOMS:  ", extract_normalized_symptoms(ex))
        print("NORMALIZED:", normalize_for_model(ex))
        print("-" * 50)
