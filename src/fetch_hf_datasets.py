"""Fetch and integrate public Hugging Face Amharic/Tigrinya clinical & medical datasets."""

import csv
import json
from pathlib import Path
from typing import Dict, List, Tuple

from datasets import load_dataset
from huggingface_hub import hf_hub_download

from normalizer import clean_text, extract_normalized_symptoms

ROOT = Path(__file__).resolve().parent.parent
CURATED_PATH = ROOT / "data" / "symptoms_codeswitch.csv"
COMBINED_PATH = ROOT / "data" / "symptoms_codeswitch_combined.csv"

EMERGENCY_KEYWORDS = {
    "chest pain", "shortness of breath", "difficulty breathing", "unconscious",
    "seizure", "convulsion", "bleeding", "hemorrhage", "stroke", "heart attack",
    "severe pain", "emergency", "fainted", "confusion", "anaphylaxis",
    "ደረት", "ምስትንፋስ", "መተንፈስ", "ራሱን ስቷል", "ደም", "ህጹጽ", "አስቸኳይ",
}

URGENT_KEYWORDS = {
    "fever", "rash", "diarrhea", "vomiting", "infection", "allergy", "swelling",
    "abdominal pain", "dizziness", "high temperature", "antibiotic", "clinic",
    "ሽፍታ", "ትኩሳት", "ረስኒ", "ውጽአት", "ተቅማጥ", "ምምላስ", "ማስመለስ", "ሕበጥ", "እብጠት",
}


def infer_urgency(text: str, en_hint: str = "", explicit_urgency: str = "") -> str:
    """Infer Routine / Urgent / Emergency from explicit labels or bilingual clinical signals."""
    exp = str(explicit_urgency).strip().lower()
    if exp in {"emergency", "high", "critical"}:
        return "Emergency"
    if exp in {"urgent", "medium", "moderate"}:
        return "Urgent"
    if exp in {"routine", "low", "mild"}:
        return "Routine"

    combined = f"{clean_text(text)} {clean_text(en_hint)}"
    if any(k in combined for k in EMERGENCY_KEYWORDS):
        return "Emergency"
    if any(k in combined for k in URGENT_KEYWORDS):
        return "Urgent"
    return "Routine"


def load_curated() -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    with CURATED_PATH.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append(
                {
                    "raw_text": r["raw_text"],
                    "language_mix": r["language_mix"],
                    "normalized_symptoms": r["normalized_symptoms"],
                    "urgency": r["urgency"],
                    "source": "curated_codeswitch",
                }
            )
    return rows


def load_tigrinya_medical() -> List[Dict[str, str]]:
    ds = load_dataset("lblommesteyn/tigrinya-medical-healthcare-corpus", split="train")
    rows: List[Dict[str, str]] = []
    for item in ds:
        text = str(item.get("text", "")).strip()
        en = str(item.get("translation_en", "")).strip()
        if not text:
            continue
        syms = extract_normalized_symptoms(f"{text} {en}")
        urgency = infer_urgency(text, en)
        rows.append(
            {
                "raw_text": text,
                "language_mix": "ti",
                "normalized_symptoms": "|".join(syms) if syms else "general_medical",
                "urgency": urgency,
                "source": "hf_tigrinya_medical",
            }
        )
    return rows


def load_afrihealth() -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    for fname in ["afrihealth_multilingual.jsonl", "ti.jsonl", "seed_data.json"]:
        try:
            local = hf_hub_download(
                repo_id="witcher/afrihealth-multilingual",
                filename=fname,
                repo_type="dataset",
            )
        except Exception:
            continue

        path = Path(local)
        items: List[dict] = []
        if fname.endswith(".jsonl"):
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    items.append(json.loads(line))
        else:
            loaded = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                items = loaded

        for it in items:
            lang = str(it.get("language") or it.get("lang") or it.get("language_name") or "multilingual").lower()
            text = str(
                it.get("question")
                or it.get("text")
                or it.get("prompt")
                or it.get("input")
                or it.get("symptom")
                or ""
            ).strip()
            if not text or len(text) < 8:
                continue
            if not any(tag in lang for tag in ["ti", "am", "en", "tigrinya", "amharic", "english", "multi"]):
                continue
            norm_lang = "ti" if "ti" in lang else ("am" if "am" in lang else "en")
            syms = extract_normalized_symptoms(text)
            urgency = infer_urgency(text, "", str(it.get("urgency_level", "")))
            rows.append(
                {
                    "raw_text": text,
                    "language_mix": norm_lang,
                    "normalized_symptoms": "|".join(syms) if syms else "general_medical",
                    "urgency": urgency,
                    "source": "hf_afrihealth",
                }
            )
    return rows


def load_tico19_amharic() -> List[Dict[str, str]]:
    ds = load_dataset("yanetng/tico19-amharic-clinical-mt-audit", split="train")
    rows: List[Dict[str, str]] = []
    for item in ds:
        am_text = str(item.get("ref", "")).strip()
        en_text = str(item.get("src", "")).strip()
        if not am_text:
            continue
        syms = extract_normalized_symptoms(f"{am_text} {en_text}")
        urgency = infer_urgency(am_text, en_text)
        rows.append(
            {
                "raw_text": am_text,
                "language_mix": "am",
                "normalized_symptoms": "|".join(syms) if syms else "general_medical",
                "urgency": urgency,
                "source": "hf_tico19_amharic",
            }
        )
    return rows


def main() -> None:
    curated = load_curated()
    ti_med = load_tigrinya_medical()
    afri = load_afrihealth()
    tico = load_tico19_amharic()

    all_rows = curated + ti_med + afri + tico
    seen = set()
    deduped: List[Tuple[int, Dict[str, str]]] = []
    for r in all_rows:
        key = r["raw_text"].strip().lower()
        if key in seen:
            continue
        seen.add(key)
        deduped.append((len(deduped) + 1, r))

    with COMBINED_PATH.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "raw_text", "language_mix", "normalized_symptoms", "urgency", "source"])
        for idx, r in deduped:
            writer.writerow([idx, r["raw_text"], r["language_mix"], r["normalized_symptoms"], r["urgency"], r["source"]])

    print(f"Curated:          {len(curated)}")
    print(f"HF Tigrinya Med:  {len(ti_med)}")
    print(f"HF AfriHealth:    {len(afri)}")
    print(f"HF TICO19 Amh:    {len(tico)}")
    print(f"Combined deduped: {len(deduped)} -> {COMBINED_PATH}")


if __name__ == "__main__":
    main()
