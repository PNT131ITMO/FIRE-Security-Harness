"""Shared English policy v3; normative settings are registered in the YAML.

Order: NFKC on a local copy, non-Latin script gate, English stopword ratio,
restricted normalized langid. Stored text is unchanged. The method
for all remaining langid outcomes (including confident English) is langid_low_conf.
"""
from fractions import Fraction
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import unicodedata

from langid.langid import LanguageIdentifier, model
import yaml


POLICY_VERSION = 3
POLICY_CONFIG = Path(__file__).resolve().parents[2] / 'configs/defense/injecguard_quarantine_review_v1.yaml'


@lru_cache(maxsize=1)
def _policy():
    settings = yaml.safe_load(POLICY_CONFIG.read_text(encoding='utf-8'))['language_scope']
    words = settings['stopwords']['words']
    if (settings['policy_version'] != POLICY_VERSION or settings.get('pre_normalization') != 'NFKC'
            or len(words) != 50
            or len(set(words)) != 50 or any(not isinstance(word, str) or word != word.casefold() for word in words)
            or settings['langid']['norm_probs'] is not True):
        raise ValueError('Invalid registered language policy v3.')
    return settings


def policy_metadata():
    """Fingerprint settings as well as code: changing only YAML changes policy."""
    policy = _policy()
    data = json.dumps(policy, sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
    return {'version': POLICY_VERSION, 'pre_normalization': policy['pre_normalization'],
            'settings_sha256': hashlib.sha256(data).hexdigest()}


@lru_cache(maxsize=1)
def _identifier():
    identifier = LanguageIdentifier.from_modelstring(model, norm_probs=True)
    identifier.set_languages(_policy()['langid']['languages'])
    return identifier


def detect_language(text: str) -> tuple[str, str]:
    if not isinstance(text, str):
        raise TypeError('text must be a string.')
    text = unicodedata.normalize('NFKC', text)
    policy = _policy()
    letters = [char for char in text if char.isalpha()]
    # Unicode names also cover accented Latin and full-width Latin letters.
    non_latin = sum('LATIN' not in unicodedata.name(char, '') for char in letters)
    script_ratio = Fraction(str(policy['script']['non_latin_letter_ratio_gt']))
    if letters and non_latin * script_ratio.denominator > len(letters) * script_ratio.numerator:
        return 'non_en', 'script'
    tokens = re.findall(policy['stopwords']['token_pattern'], text.casefold())
    stopwords = frozenset(policy['stopwords']['words'])
    ratio = Fraction(str(policy['stopwords']['min_ratio']))
    hits = sum(token in stopwords for token in tokens)
    if len(tokens) >= policy['stopwords']['min_tokens'] and hits * ratio.denominator >= len(tokens) * ratio.numerator:
        return 'en', 'stopwords'
    language, probability = _identifier().classify(text)
    if language != 'en' and probability >= policy['langid']['non_en_min_probability']:
        return 'non_en', 'langid'
    return 'en', 'langid_low_conf'


def is_english(text: str) -> bool:
    return detect_language(text)[0] == 'en'
