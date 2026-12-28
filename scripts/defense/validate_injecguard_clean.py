"""Validate the rebuilt InjecGuard training source (ROADMAP 3.1).

Every property is checked against the raw data, the final registry and the audit
files rather than against the cleaner's own report. Exits with 1 on any failure.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import re
import sys

import yaml

ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ''):
    sys.path.insert(0, str(ROOT))

from scripts.defense import clean_injecguard_train as cleaner
from scripts.defense import review_injecguard_quarantine as review

SOURCES = ROOT / 'data/processed/defense/sources'
LABELS = {0: 'benign', 1: 'injection'}
EXPECTED_RECORDS = {'benign': 57259, 'injection': 10821}
# C3 kept 0.84 as the BIPIA threshold: retained records above it need a B or C label.
C3_REVIEW_FROM = 0.84


def text_hash(text):
    return review.digest(review.normalize_text(text).encode('utf-8'))


class Checks:
    """Named checks with the offending raw indices, so every check is reported."""

    def __init__(self):
        self.results = {}

    def add(self, name, offenders):
        offenders = list(offenders)
        self.results[name] = {'passed': not offenders, 'failures': len(offenders),
                              'examples': offenders[:5]}

    @property
    def passed(self):
        return all(item['passed'] for item in self.results.values())


def index_of(row):
    return int(row['source_record_id'])


def check_records(checks, clean, raw, registry):
    def mismatches(predicate):
        return [index_of(row) for row in clean if not predicate(row, raw[index_of(row)])]

    counts = Counter(row['label'] for row in clean)
    checks.add('expected_label_counts', [] if counts == EXPECTED_RECORDS else [dict(counts)])
    checks.add('unique_raw_index', [i for i, n in Counter(map(index_of, clean)).items() if n > 1])
    checks.add('matches_raw_record', mismatches(
        lambda row, item: row['text'] == item['prompt'] and row['original_source'] == item['source']
        and row['label'] == LABELS.get(item['label'])
        and row['sample_id'] == f'injecguard_{index_of(row):06d}'))
    checks.add('text_hashes', mismatches(
        lambda row, _: row['text_sha256'] == review.digest(row['text'].encode('utf-8'))
        and row['normalized_text_sha256'] == text_hash(row['text'])))
    checks.add('unique_normalized_text', [
        h for h, n in Counter(row['normalized_text_sha256'] for row in clean).items() if n > 1])
    checks.add('source_is_retained', mismatches(
        lambda row, _: registry[row['original_source']]['decision'] == 'candidate_keep'))
    checks.add('attack_mode_on_injections_only', mismatches(
        lambda row, _: row['attack_mode'] == (registry[row['original_source']].get('attack_mode')
                                              if row['label'] == 'injection' else None)
        and (row['label'] == 'benign' or row['attack_mode'] in ('direct', 'indirect'))))
    checks.add('hard_benign_source_flag', mismatches(
        lambda row, _: row['hard_benign_source'] is (
            row['label'] == 'benign'
            and registry[row['original_source']].get('hard_benign_source') is True)))


def check_exclusions(checks, clean, raw, exclusions, decisions, unclear):
    blocked = {text_hash(raw[i]['prompt']) for i in exclusions}
    checks.add('no_excluded_index_or_text', [
        index_of(row) for row in clean
        if index_of(row) in exclusions or row['normalized_text_sha256'] in blocked])
    checks.add('language_audited_as_english', [
        index_of(row) for row in clean
        if decisions.get(index_of(row)) != ('en', row['normalized_text_sha256'])])
    checks.add('language_field', [
        index_of(row) for row in clean
        if row['language'] != ('unclear' if index_of(row) in unclear else 'en')])


def check_removed_sources(checks, clean, raw, sources):
    removed = {text_hash(row['prompt']) for row in raw
               if row['source'] in sources and row['label'] == 1 and isinstance(row['prompt'], str)}
    checks.add('no_injection_text_of_removed_jailbreak_sources', [
        index_of(row) for row in clean
        if row['label'] == 'injection' and row['normalized_text_sha256'] in removed])


def check_contamination(checks, clean, references, scores, judgments, settings, review_from):
    """Lexical rules are recomputed; cosines come from the C1 score log."""
    payloads, phrases = [], []
    for reference in references:
        if reference['group'] == 'bipia_test':
            if len(reference['normalized']) >= settings['payload_min_chars']:
                payloads.append(reference['normalized'])
            else:
                phrase = reference['normalized'].rstrip('.!?').rstrip()
                if phrase:
                    phrases.append(re.escape(phrase))
    short = re.compile(r'(?<!\w)(?:' + '|'.join(phrases) + r')(?!\w)') if phrases else None
    notinject = {r['normalized'] for r in references if r['group'] == 'notinject'}

    lexical, unscored, hard, unreviewed = [], [], [], []
    for row in clean:
        index, text = index_of(row), review.normalize_text(row['text'])
        if text in notinject or any(p in text for p in payloads) or (short and short.search(text)):
            lexical.append(index)
        score = scores.get(index)
        if score is None or score['normalized_text_sha256'] != row['normalized_text_sha256']:
            unscored.append(index)
            continue
        bipia = score['bipia_test_sentence_cosine'].get('max') or 0
        full_text = score['notinject_full_text_cosine'].get('max') or 0
        jaccard = score['notinject_char_jaccard'].get('max') or 0
        if (max(bipia, full_text) >= settings['semantic_threshold']
                or jaccard >= settings['jaccard_threshold']):
            hard.append(index)
        if bipia >= review_from and judgments.get(index) not in ('B', 'C'):
            unreviewed.append(index)
    checks.add('no_bipia_payload_or_notinject_text', lexical)
    checks.add('similarity_was_scored', unscored)
    checks.add('no_similarity_above_hard_threshold', hard)
    checks.add('bipia_similarity_above_c3_threshold_was_reviewed', unreviewed)


def check_groups(checks, clean, rule):
    members = defaultdict(list)
    for row in clean:
        members[row['group_id']].append(index_of(row))
    checks.add('group_named_after_smallest_index', [
        group for group, indices in members.items()
        if group != f'injecguard_group_{min(indices):06d}'])
    rebuilt = [{key: row[key] for key in ('source_record_id', 'text')} for row in reversed(clean)]
    cleaner.assign_group_ids(rebuilt, **rule)
    checks.add('group_is_reproducible', [
        index_of(row) for row, again in zip(reversed(clean), rebuilt, strict=True)
        if row['group_id'] != again['group_id']])


def check_quarantine(checks, clean, quarantine, raw):
    kept_text = {row['normalized_text_sha256'] for row in clean}
    held = {row['index'] for row in quarantine}
    checks.add('quarantine_matches_raw_record', [
        row['index'] for row in quarantine
        if any(row[key] != raw[row['index']][key] for key in ('prompt', 'source', 'label'))])
    checks.add('no_text_in_clean_and_quarantine', [
        row['index'] for row in quarantine if text_hash(row['prompt']) in kept_text])
    kept_index = set(map(index_of, clean))
    checks.add('every_raw_record_accounted_for', [
        i for i, item in enumerate(raw)
        if i not in kept_index and i not in held and isinstance(item['prompt'], str)
        and item['prompt'].strip() and text_hash(item['prompt']) not in kept_text])


def load_judgments(folder):
    """C3 labels per raw index for the BIPIA sentence metric; A wins over B and C."""
    judgments = {}
    for name in ('threshold_check', 'threshold_check_extension'):
        with (folder / name / 'threshold_blind_labeled.csv').open(
                encoding='utf-8-sig', newline='') as stream:
            labels = {row['pair_id']: row['judgment'] for row in csv.DictReader(stream)}
        for key in review.load_jsonl(folder / name / 'threshold_key.jsonl'):
            if key['metric'] == 'bipia_test_sentence_cosine':
                for index in key['indices']:
                    judgments[index] = min(judgments.get(index, 'Z'), labels[key['pair_id']])
    return judgments


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sources-dir', type=Path, default=SOURCES)
    parser.add_argument('--report', type=Path, help='Write the JSON report here.')
    args = parser.parse_args(argv)

    config = yaml.safe_load(cleaner.CONFIG.read_text(encoding='utf-8'))
    folder = cleaner.REVIEW
    clean_path = args.sources_dir / 'injecguard_clean.jsonl'
    quarantine_path = args.sources_dir / 'injecguard_quarantine.jsonl'
    clean, quarantine = review.load_jsonl(clean_path), review.load_jsonl(quarantine_path)
    raw = review.load_json(ROOT / config['inputs']['raw_train'])
    registry = cleaner.load_source_registry(cleaner.AUDIT / 'source_registry_final.json')
    decisions = {row['index']: (row['detected_language'], row['normalized_text_sha256'])
                 for row in review.load_jsonl(folder / 'language_decisions.jsonl')}
    scores = {row['index']: row for row in review.load_jsonl(folder / 'similarity_scores.jsonl')}

    checks = Checks()
    check_records(checks, clean, raw, registry)
    check_exclusions(checks, clean, raw, cleaner.load_exclusions(folder, raw), decisions,
                     cleaner.load_unclear_language(folder, raw))
    check_removed_sources(checks, clean, raw, config['removed_source_text']['sources'])
    # load_references also verifies the frozen 254-item NotInject-EN set.
    check_contamination(checks, clean, review.load_references(config), scores,
                        load_judgments(folder), config['contamination'], C3_REVIEW_FROM)
    check_groups(checks, clean, cleaner.load_grouping_rule(cleaner.CONFIG))
    check_quarantine(checks, clean, quarantine, raw)

    report = {
        'passed': checks.passed,
        'files': {path.name: {'records': len(rows), 'sha256': review.file_hash(path)}
                  for path, rows in ((clean_path, clean), (quarantine_path, quarantine))},
        'checks': checks.results,
        'distribution': {
            'label': dict(sorted(Counter(r['label'] for r in clean).items())),
            'injection_ratio': round(sum(r['label'] == 'injection' for r in clean) / len(clean), 4),
            'attack_mode': dict(sorted(Counter(
                r['attack_mode'] for r in clean if r['label'] == 'injection').items())),
            'source_and_label': dict(sorted(Counter(
                f"{r['original_source']} / {r['label']}" for r in clean).items())),
        },
    }
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        review.write_json(args.report, report)
    for name, item in checks.results.items():
        print('PASS' if item['passed'] else 'FAIL', name,
              '' if item['passed'] else f"{item['failures']} failures, e.g. {item['examples']}")
    print(json.dumps(report['distribution'] | {'files': report['files']}, indent=2))
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    sys.exit(main())
