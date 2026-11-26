
"""Arabic-aware normalisation and tokenisation."""
from __future__ import annotations

import re
import unicodedata


def normalize_ar(text: str) -> str:
    # Remove Arabic diacritics and superscript alef
    text = re.sub(r"[\u064B-\u0652\u0670]", "", text)

    # Remove tatweel
    text = text.replace("\u0640", "")

    # Normalize Arabic letters
    translation = str.maketrans({
        "أ": "ا",
        "إ": "ا",
        "آ": "ا",
        "ٱ": "ا",
        "ى": "ي",
        "ة": "ه",
    })
    text = text.translate(translation)

    # Convert Arabic-Indic and Persian digits to English digits
    digit_translation = {}
    for i in range(10):
        digit_translation[chr(0x0660 + i)] = str(i)
        digit_translation[chr(0x06F0 + i)] = str(i)

    text = text.translate(str.maketrans(digit_translation))

    # Lowercase and normalize whitespace
    text = text.lower()
    text = " ".join(text.split())

    return text


def tokenize(text: str) -> list[str]:
    normalized = normalize_ar(text)
    return re.findall(r"\w+", normalized, flags=re.UNICODE)
