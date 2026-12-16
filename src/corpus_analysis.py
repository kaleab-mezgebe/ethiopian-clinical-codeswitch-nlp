"""Compute linguistic & corpus statistics for the Ethiopian clinical code-switched dataset."""

import re
from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd

from normalizer import clean_text

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "symptoms_codeswitch_combined.csv"
FIG_PATH = ROOT / "reports" / "corpus_stats.png"

GEEZ_RE = re.compile(r"[\u1200-\u137F]")
LATIN_RE = re.compile(r"[A-Za-z]")


def detect_script(text: str) -> str:
    has_geez = bool(GEEZ_RE.search(text))
    has_latin = bool(LATIN_RE.search(text))
    if has_geez and has_latin:
        return "Mixed (Ge'ez + Latin)"
    if has_geez:
        return "Ge'ez Only"
    return "Latin Only"


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    df["script_type"] = df["raw_text"].apply(detect_script)

    raw_tokens = [tok for text in df["raw_text"] for tok in str(text).lower().split()]
    norm_tokens = [tok for text in df["raw_text"] for tok in clean_text(text).split()]

    raw_vocab = len(set(raw_tokens))
    norm_vocab = len(set(norm_tokens))
    ttr_raw = raw_vocab / max(len(raw_tokens), 1)
    ttr_norm = norm_vocab / max(len(norm_tokens), 1)

    print(f"Total sentences:          {len(df)}")
    print(f"Total tokens (raw):       {len(raw_tokens)} | Unique vocab: {raw_vocab} | TTR: {ttr_raw:.4f}")
    print(f"Total tokens (cleaned):   {len(norm_tokens)} | Unique vocab: {norm_vocab} | TTR: {ttr_norm:.4f}")
    print("\nScript distribution:")
    print(df["script_type"].value_counts().to_string())
    print("\nLanguage mix distribution:")
    print(df["language_mix"].value_counts().to_string())

    FIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    df["script_type"].value_counts().plot(kind="bar", ax=axes[0], color="#2563EB")
    axes[0].set_title("Script Distribution in Corpus")
    axes[0].set_ylabel("Sentence Count")
    axes[0].tick_params(axis="x", rotation=15)

    df["language_mix"].value_counts().plot(kind="bar", ax=axes[1], color="#059669")
    axes[1].set_title("Language Mix Distribution")
    axes[1].set_ylabel("Sentence Count")
    axes[1].tick_params(axis="x", rotation=25)

    plt.tight_layout()
    plt.savefig(FIG_PATH, dpi=180)
    print(f"\nSaved chart -> {FIG_PATH}")


if __name__ == "__main__":
    main()
