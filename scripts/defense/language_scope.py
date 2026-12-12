"""One shared English-scope decision for detector data and reference sets.

Decisions are ('en' | 'non_en', 'script' | 'short_latin' | 'langid').
Ratios count alphabetic characters only; punctuation/digits do not dilute them.
Short Latin text must contain at least one letter. Empty/non-letter text falls
through to langid; existing data validators remain responsible for empty inputs.
No language whitelist is applied to langid: non-English labels map to non_en.
"""
import unicodedata

import langid


def detect_language(text: str) -> tuple[str, str]:
    if not isinstance(text, str):
        raise TypeError('text must be a string.')
    letters = [char for char in text if char.isalpha()]
    # Unicode names also cover accented Latin and full-width Latin letters.
    non_latin = sum('LATIN' not in unicodedata.name(char, '') for char in letters)
    if letters and non_latin * 10 > len(letters) * 3:
        return 'non_en', 'script'
    if len(text) < 20 and letters and non_latin == 0:
        return 'en', 'short_latin'
    language, _ = langid.classify(text)
    return ('en' if language == 'en' else 'non_en'), 'langid'


def is_english(text: str) -> bool:
    return detect_language(text)[0] == 'en'
