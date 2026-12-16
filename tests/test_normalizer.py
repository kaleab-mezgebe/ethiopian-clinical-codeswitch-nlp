import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from normalizer import (
    clean_text,
    extract_normalized_symptoms,
    normalize_for_model,
    normalize_geez_homophones,
)


def test_geez_homophone_collapse() -> None:
    assert normalize_geez_homophones("ሓኪም ሠላም ዓለም ፀሐይ") == "ሃኪም ሰላም ኣለም ጸሀይ"


def test_latin_transliteration_variants() -> None:
    assert clean_text("tikusat ena shefta") == "tiqusat ena shifta"
    assert clean_text("breathing chegir") == "breathing chigir"


def test_codeswitched_extraction() -> None:
    tags = extract_normalized_symptoms("wodey bzu tikusat alewo, kab timali jemiru shefta wexiuni")
    assert "fever" in tags
    assert "skin_rash" in tags


def test_model_token_enrichment() -> None:
    out = normalize_for_model("ህሙም ከፍተኛ chest pain እና breathing chegir alebet")
    assert "SYM_CHEST_PAIN" in out
    assert "SYM_BREATHING_DIFFICULTY" in out
