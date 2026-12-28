"""Prepare a blind review of suspected non-English records and export confirmed exclusions."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import io
import json
from pathlib import Path
import random
import re
import sys
import unicodedata

import yaml

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.defense import label_language_check as labeler
from scripts.defense import review_injecguard_quarantine as review
from scripts.defense.review_similarity_thresholds import json_bytes, jsonl_bytes, write_exclusive
from scripts.defense.sample_language_check import DEFAULT_CONFIG, ROOT, git_commit, read_jsonl, sha256

BLIND = 'language_check_blind.csv'
KEY = 'language_check_key.jsonl'
LABELED = 'language_check_blind_labeled.csv'
MANIFEST = 'language_check_manifest.json'
RESULT = 'manual_non_en.jsonl'
WORD = re.compile(r'[^\W\d_]+')


def tokens(text):
    return set(WORD.findall(unicodedata.normalize('NFKC', text).casefold()))


def index_hash(rows):
    return review.digest('\n'.join(str(i) for i in sorted(r['index'] for r in rows)).encode('utf-8'))


def select(decisions, raw, sources, min_df):
    """Document frequency counts a token at most once per reference record."""
    seen = set()
    df = Counter()
    candidates = []
    for row in decisions:
        reference = row['method'] == 'stopwords' and row['source'] in sources
        if not reference and row['method'] != 'langid_low_conf':
            continue
        i = row['index']
        if type(i) is not int or not 0 <= i < len(raw) or i in seen:
            raise ValueError(f'Invalid or repeated language decision index: {i}')
        seen.add(i)
        original = raw[i]
        text = original['prompt']
        if (row['detected_language'] != 'en' or row['source'] != original['source']
                or row['label'] != original['label']
                or review.digest(review.normalize_text(text).encode('utf-8')) != row['normalized_text_sha256']):
            raise ValueError(f'Language decision does not match raw input: {i}')
        if reference:
            df.update(tokens(text))
        else:
            candidates.append({**row, 'text': text})
    vocab = {word for word, count in df.items() if count >= min_df}
    selected = []
    for row in candidates:
        words = tokens(row['text'])
        if not words or len(words & vocab) * 2 < len(words):
            selected.append(row)
    return selected, len(candidates), len(vocab)


def filter_sources(rows, registry, overrides):
    decisions = {r['source']: r['decision'] for r in registry}
    for source, override in overrides.items():
        if source not in decisions:
            raise ValueError(f'Unknown source override: {source}')
        if 'decision' in override:
            decisions[source] = override['decision']
    kept, excluded = [], Counter()
    for row in rows:
        source = row['source']
        if decisions.get(source) == 'candidate_keep':
            kept.append(row)
        elif decisions.get(source) == 'remove':
            excluded[source] += 1
        else:
            raise ValueError(f'Missing or unresolved source decision: {source}')
    return kept, dict(excluded)


def export(config_path):
    config_path = Path(config_path).resolve()
    cfg = yaml.safe_load(config_path.read_bytes())
    policy = cfg['manual_non_en_review']
    vocabulary = policy['vocabulary']
    if (policy['candidates'] != 'method == langid_low_conf'
            or policy['tokenizer'] != f'NFKC, casefold, regex {WORD.pattern}, unique tokens per record'
            or vocabulary['sources'] != 'language_audit.english_corpora' or vocabulary['method'] != 'stopwords'
            or policy['select_if'] != 'vocabulary coverage < 0.50 or no tokens' or policy['remove_label'] != 'non_en'):
        raise ValueError('Unsupported manual_non_en_review rule.')
    audit = ROOT / cfg['outputs']['root']
    raw_path = ROOT / cfg['inputs']['raw_train']
    registry_path = ROOT / cfg['inputs']['draft_registry']
    decisions_path = audit / 'language_decisions.jsonl'
    selected, population, size = select(
        read_jsonl(decisions_path), review.load_json(raw_path),
        set(cfg['language_audit']['english_corpora']), vocabulary['min_document_frequency'])
    kept, excluded = filter_sources(selected, review.load_json(registry_path), cfg['source_overrides'])
    expected = (vocabulary['expected_size'], policy['expected_selected'], policy['expected_after_source_decisions'])
    actual = (size, len(selected), len(kept))
    if actual != expected:
        raise ValueError(f'Vocabulary, selected, kept: expected {expected}, got {actual}.')
    hashes = {'selected_index_sha256': index_hash(selected), 'kept_index_sha256': index_hash(kept)}
    for name, value in hashes.items():
        if policy[name] != value:
            raise ValueError(f'{name} mismatch: expected {policy[name]}, got {value}.')
    inputs = [config_path, decisions_path, raw_path, registry_path]
    metadata = {
        'population': population, 'before_source_filter': len(selected), 'vocabulary_size': size,
        'manual_non_en_review': policy, **hashes,
        'by_source': dict(sorted(Counter(r['source'] for r in kept).items())),
        'excluded_by_source': excluded, 'git_commit': git_commit(),
        'input_sha256': {p.relative_to(ROOT).as_posix() if p.is_relative_to(ROOT) else p.name:
                         sha256(p) for p in inputs},
    }
    return write_sample(audit / 'non_en_check', kept, metadata)


def write_sample(folder, rows, metadata, seed=47):
    if not rows or len({r['index'] for r in rows}) != len(rows):
        raise ValueError('Expected a non-empty set of unique raw indices.')
    ordered = sorted(rows, key=lambda r: r['index'])
    random.Random(seed).shuffle(ordered)
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=labeler.FIELDS)
    writer.writeheader()
    key = []
    for pos, row in enumerate(ordered, 1):
        check_id = f'L{pos:03d}'
        writer.writerow({'check_id': check_id, 'text': row['text'], 'human_label': '', 'note': ''})
        key.append({'check_id': check_id, **{k: row[k] for k in
                    ('index', 'sample_id', 'source', 'normalized_text_sha256')}})
    files = {BLIND: stream.getvalue().encode('utf-8-sig'), KEY: jsonl_bytes(key)}
    manifest = {**metadata, 'seed': seed, 'after_source_filter': len(rows),
                'output_sha256': {k: review.digest(v) for k, v in files.items()}}
    write_exclusive(folder, {**files, MANIFEST: json_bytes(manifest)})
    return manifest


def finalize(folder):
    """Wait for a complete, unmodified review before joining the blind IDs to the key."""
    manifest = json.loads((folder / MANIFEST).read_bytes())
    for name in (BLIND, KEY):
        if sha256(folder / name) != manifest['output_sha256'][name]:
            raise ValueError(f'Changed blind review input: {name}')
    blind = labeler.read_rows(folder / BLIND)
    if not (folder / LABELED).exists():
        raise ValueError('No human labels saved yet.')
    labeled = labeler.read_rows(folder / LABELED)
    if (len(blind) != manifest['after_source_filter'] or len(labeled) != len(blind)
            or any(r['human_label'] not in labeler.LABELS.values() for r in labeled)):
        raise ValueError('Complete the review using en, non_en or unclear for every row.')
    key = read_jsonl(folder / KEY)
    if len(key) != len(blind) or len({r['index'] for r in key}) != len(key):
        raise ValueError('Invalid review key.')
    exclusions = []
    for b, r, k in zip(blind, labeled, key, strict=True):
        if not (b['check_id'] == r['check_id'] == k['check_id'] and r['text'] == b['text']):
            raise ValueError('Review IDs or texts changed.')
        if r['human_label'] == 'non_en':
            exclusions.append({**k, 'human_label': 'non_en', 'note': r['note'],
                               'reason': 'manual_non_en', 'hard': True})
    content = jsonl_bytes(exclusions)
    if not (folder / RESULT).exists() or (folder / RESULT).read_bytes() != content:
        write_exclusive(folder, {RESULT: content})
    return dict(Counter(r['human_label'] for r in labeled))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['export', 'finalize'])
    parser.add_argument('--config', type=Path, default=ROOT / DEFAULT_CONFIG)
    args = parser.parse_args()
    if args.command == 'export':
        result = export(args.config)
    else:
        cfg = yaml.safe_load(args.config.read_bytes())
        result = finalize(ROOT / cfg['outputs']['root'] / 'non_en_check')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
