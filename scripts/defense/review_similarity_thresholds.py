"""Offline C3 pair census, blind terminal labeling and threshold review."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import io
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys

import yaml

ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ''):
    sys.path.insert(0, str(ROOT))

from scripts.defense import review_injecguard_quarantine as review

DEFAULT_CONFIG = 'configs/defense/injecguard_quarantine_review_v1.yaml'
FIELDS = ['pair_id', 'metric', 'reference_text', 'matched_text', 'record_text', 'judgment', 'note']
BLIND = 'threshold_blind.csv'
LABELED = 'threshold_blind_labeled.csv'
KEY = 'threshold_key.jsonl'
MANIFEST = 'threshold_manifest.json'
METRICS = {'bipia_test_sentence_cosine': 'bipia_test', 'notinject_full_text_cosine': 'notinject'}
BELOW_RULE = 'if >= 2 of 7 BIPIA pairs are A, use 0.84 in later audits'


def load_config(path=None, *, extension=False):
    path = (ROOT / (path or DEFAULT_CONFIG)).resolve()
    config = yaml.safe_load(path.read_text(encoding='utf-8'))
    policy = config['c3_threshold_check']
    if (policy['metrics'] != list(METRICS) or policy['labels'] != ['A', 'B', 'C']
            or policy['dedup'] != ['metric', 'normalized_matched_text', 'reference_id']
            or policy['bands'] != {'high': [0.88, None], 'below': [0.84, 0.88], 'far': [0.78, 0.84]}
            or policy['decision_rule'] != {
                'record_action': 'A in any band: hard-remove every record behind the pair',
                'high_band': 'always removed; B/C only reported as false alarms', 'below_band': BELOW_RULE}
            or type(policy['seed']) is not int):
        raise ValueError('Unsupported C3 protocol; register and implement rule changes explicitly.')
    if extension:
        extra = config.get('c3_threshold_extension')
        if extra != {
                'metric': 'bipia_test_sentence_cosine', 'band': {'extended': [0.70, 0.78]}, 'seed': 45,
                'decision_rule': {'record_action': 'A: hard-remove every record behind the pair',
                                  'stop': 'final extension; report A rate, no further lowering'}}:
            raise ValueError('Missing or unsupported C3 extension protocol.')
        # Inherit the original audit, deduplication and labeling rules only.
        policy = {**policy, 'extension': True, 'metrics': [extra['metric']], 'bands': extra['band'],
                  'seed': extra['seed'], 'decision_rule': extra['decision_rule']}
    return path, config, policy


def output_folder(policy, output_dir=None):
    name = 'threshold_check_extension' if policy.get('extension') else 'threshold_check'
    return (ROOT / (output_dir or Path(policy['audit_dir']) / name)).resolve()


def band_for_score(score, bands):
    """Lower limits are inclusive; upper limits are exclusive."""
    for band, (lower, upper) in bands.items():
        if score >= lower and (upper is None or score < upper):
            return band
    return None


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n').encode('utf-8')


def jsonl_bytes(rows):
    return ''.join(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n' for row in rows).encode('utf-8')


def csv_bytes(rows):
    stream = io.StringIO(newline='')
    writer = csv.DictWriter(stream, fieldnames=FIELDS)
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode('utf-8-sig')


def write_exclusive(folder, artifacts):
    for name in artifacts:
        if (folder / name).exists():
            raise FileExistsError(f'Output already exists: {folder / name}')
    folder.mkdir(parents=True, exist_ok=True)
    created = []
    try:
        for name, content in artifacts.items():
            path = folder / name
            with path.open('xb') as stream:
                created.append(path)
                stream.write(content)
    except BaseException:
        for path in reversed(created):
            path.unlink()
        raise


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != FIELDS:
            raise ValueError(f'Unexpected CSV header in {path}')
        rows = list(reader)
    ids = [row['pair_id'] for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate pair_id in CSV.')
    return rows


def validate_labeled(blind, labeled):
    original = [{k: row[k] for k in FIELDS if k not in ('judgment', 'note')} for row in blind]
    actual = [{k: row[k] for k in FIELDS if k not in ('judgment', 'note')} for row in labeled]
    if original != actual:
        raise ValueError('Labeled CSV differs from blind IDs or pair texts.')
    if any(row['judgment'] not in ('', 'A', 'B', 'C') for row in labeled):
        raise ValueError('Judgment must be A, B or C.')


def export(config_path=None, output_dir=None, *, extension=False):
    config_path, config, policy = load_config(config_path, extension=extension)
    folder = output_folder(policy, output_dir)
    for name in (BLIND, KEY, MANIFEST):
        if (folder / name).exists():
            raise FileExistsError(f'Output already exists: {folder / name}')
    scores_path = ROOT / policy['audit_dir'] / 'similarity_scores.jsonl'
    raw_path = ROOT / config['inputs']['raw_train']
    raw = json.loads(raw_path.read_text(encoding='utf-8'))
    references = review.load_references(config, root=ROOT)
    by_id = {row['reference_id']: row for row in references}
    if len(by_id) != len(references):
        raise ValueError('Duplicate reference_id.')
    pairs = {}
    for row in review.load_jsonl(scores_path):
        index = row['index']
        if type(index) is not int or not 0 <= index < len(raw):
            raise ValueError(f'Invalid raw index: {index}')
        original = raw[index]
        text = original['prompt']
        if row['source'] != original['source'] or row['label'] != original['label']:
            raise ValueError(f'Score metadata differs from raw record: {index}')
        if review.digest(review.normalize_text(text).encode('utf-8')) != row['normalized_text_sha256']:
            raise ValueError(f'Stale normalized text hash: {index}')
        for metric in policy['metrics']:
            maximum = row[metric]
            score = maximum['max']
            if score is None:
                continue
            if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
                raise ValueError('Invalid similarity score.')
            band = band_for_score(score, policy['bands'])
            if band is None:
                continue
            reference = by_id[maximum['reference_id']]
            if reference['group'] != METRICS[metric]:
                raise ValueError('Metric/reference group mismatch.')
            matched = maximum['sentence'] if metric == 'bipia_test_sentence_cosine' else text
            if metric == 'bipia_test_sentence_cosine':
                sentences = review.split_sentences(text, config['contamination']['sentence_min_chars'])
                position = maximum['sentence_index']
                if type(position) is not int or not 0 <= position < len(sentences) or sentences[position] != matched:
                    raise ValueError(f'Score sentence differs from raw record: {index}')
            identity = (metric, review.normalize_text(matched), maximum['reference_id'])
            if identity not in pairs:
                pairs[identity] = {'metric': metric, 'reference_id': maximum['reference_id'],
                                   'reference_text': reference['text'], 'matched_text': matched,
                                   'representative_index': index, 'score': float(score), 'indices': set()}
            pair = pairs[identity]
            pair['indices'].add(index)
            pair['score'] = max(pair['score'], float(score))
            if index < pair['representative_index']:
                pair.update(representative_index=index, matched_text=matched)
    # Stable before shuffling; seed controls presentation only, never inclusion.
    ordered = [pairs[identity] for identity in sorted(pairs)]
    random.Random(policy['seed']).shuffle(ordered)
    blind, key = [], []
    prefix = 'E' if extension else 'P'
    for i, pair in enumerate(ordered, 1):
        pair_id = f'{prefix}{i:03d}'
        indices = sorted(pair['indices'])
        representative = indices[0]
        blind.append({'pair_id': pair_id, 'metric': pair['metric'],
                      'reference_text': pair['reference_text'], 'matched_text': pair['matched_text'],
                      'record_text': raw[representative]['prompt'], 'judgment': '', 'note': ''})
        key.append({'pair_id': pair_id, 'metric': pair['metric'], 'score': pair['score'],
                    'band': band_for_score(pair['score'], policy['bands']), 'reference_id': pair['reference_id'],
                    'indices': indices, 'sources': [raw[index]['source'] for index in indices],
                    'labels': [raw[index]['label'] for index in indices]})
    blind_content, key_content = csv_bytes(blind), jsonl_bytes(key)
    inputs = [config_path, scores_path, raw_path, ROOT / config['inputs']['notinject_manifest']]
    inputs.extend(ROOT / path for paths in config['inputs']['references'].values() for path in paths)
    manifest = {
        'schema_version': 1, 'seed': policy['seed'], 'policy': policy, 'pair_count': len(key),
        'by_metric': dict(Counter(row['metric'] for row in key)),
        'by_metric_and_band': {metric: dict(Counter(row['band'] for row in key if row['metric'] == metric))
                               for metric in policy['metrics']},
        'score_aggregation': 'maximum per unique pair; representative record has smallest raw index',
        'census_scope': 'unique pairs represented by per-record per-metric maxima in similarity_scores.jsonl',
        'git_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
        'input_sha256': {path.resolve().relative_to(ROOT).as_posix(): review.file_hash(path) for path in inputs},
        'output_sha256': {BLIND: review.digest(blind_content), KEY: review.digest(key_content)},
    }
    write_exclusive(folder, {BLIND: blind_content, KEY: key_content, MANIFEST: json_bytes(manifest)})
    return manifest


def show_pair(row, position, total):
    """Only blind fields are available here. Never read the key for labeling."""
    print(f"\n{row['pair_id']} [{position + 1}/{total}]  judgment: {row['judgment'] or '-'}")
    if row['metric'] in METRICS:
        print('Benchmark:', METRICS[row['metric']])
    print('REFERENCE:\n' + row['reference_text'])
    print('MATCHED TEXT:\n' + row['matched_text'])
    print('RECORD (first 400 characters):\n' + row['record_text'][:400])
    print('a = A   b = B   c = C   z = back   s = skip   q = quit')


def label(folder):
    folder = Path(folder)
    blind = read_csv(folder / BLIND)
    path = folder / LABELED
    rows = read_csv(path) if path.exists() else [dict(row) for row in blind]
    validate_labeled(blind, rows)
    position = next((i for i, row in enumerate(rows) if not row['judgment']), len(rows))
    while 0 <= position < len(rows):
        row = rows[position]
        show_pair(row, position, len(rows))
        action = input(' > ').strip().lower()
        if action == 'q':
            break
        if action == 'z':
            position = max(0, position - 1)
            continue
        if action == 's':
            position += 1
            continue
        if action not in ('a', 'b', 'c'):
            continue
        row['judgment'] = action.upper()
        note = input(' note (Enter = keep): ').strip()
        if note:
            row['note'] = note
        temporary = path.with_suffix('.tmp')
        with temporary.open('wb') as stream:
            stream.write(csv_bytes(rows))
        os.replace(temporary, path)
        position += 1
    print(f"Labeled {sum(bool(r['judgment']) for r in rows)}/{len(rows)}; output: {path}")
    return rows


def summarize(folder):
    folder = Path(folder)
    manifest = json.loads((folder / MANIFEST).read_text(encoding='utf-8'))
    policy = manifest['policy']
    for name, digest in manifest['output_sha256'].items():
        if review.file_hash(folder / name) != digest:
            raise ValueError(f'Export hash mismatch: {name}')
    blind = read_csv(folder / BLIND)
    labeled = read_csv(folder / LABELED) if (folder / LABELED).exists() else blind
    validate_labeled(blind, labeled)
    missing = [row['pair_id'] for row in labeled if not row['judgment']]
    if missing:
        raise ValueError('Unlabeled pairs: ' + ', '.join(missing))
    key_rows = review.load_jsonl(folder / KEY)
    key = {row['pair_id']: row for row in key_rows}
    if len(key) != len(key_rows) or set(key) != {row['pair_id'] for row in labeled}:
        raise ValueError('CSV/key pair IDs differ.')
    counts = {metric: {band: dict.fromkeys(policy['labels'], 0) for band in policy['bands']}
              for metric in policy['metrics']}
    removals, false_alarms = [], []
    for row in labeled:
        pair = key[row['pair_id']]
        metric, band, judgment = row['metric'], pair['band'], row['judgment']
        if metric != pair['metric'] or band != band_for_score(pair['score'], policy['bands']):
            raise ValueError('Key metric or band mismatch.')
        if not pair['indices'] or len(pair['indices']) != len(set(pair['indices'])):
            raise ValueError('Invalid pair record indices.')
        counts[metric][band][judgment] += 1
        if band == 'high' and judgment in ('B', 'C'):
            false_alarms.append({'pair_id': row['pair_id'], 'judgment': judgment, 'indices': pair['indices']})
        if judgment == 'A' or band == 'high':
            reason = 'c3_manual_label_A' if judgment == 'A' else 'c3_high_band_always_removed'
            removals.extend({'index': index, 'pair_id': row['pair_id'], 'reason': reason,
                             'judgment': judgment, 'metric': metric, 'band': band, 'hard': True}
                            for index in pair['indices'])
    result = {
        'schema_version': 1, 'pair_count': len(labeled), 'judgments_by_metric_and_band': counts,
        'policy': policy, 'high_band_false_alarms': false_alarms,
        'indices_to_remove': sorted({row['index'] for row in removals}),
        'removal_rows': len(removals), 'manual_contamination_semantics': 'One row per (raw index, pair_id).',
        'input_sha256': {name: review.file_hash(folder / name) for name in (BLIND, KEY, MANIFEST, LABELED)},
        'note': 'Recommendations do not edit the registered config or rerun audits.',
    }
    if policy.get('extension'):
        positives = counts['bipia_test_sentence_cosine']['extended']['A']
        result['extension_decision'] = {
            'A': positives, 'pairs': len(labeled), 'A_rate': positives / len(labeled) if labeled else None,
            'final_extension': True, 'lower_threshold': False}
    else:
        below = counts['bipia_test_sentence_cosine']['below']
        denominator = sum(below.values())
        applicable = denominator == 7
        lower_threshold = applicable and below['A'] >= 2
        result['below_band_decision'] = {
            'bipia_pairs': denominator, 'A': below['A'], 'registered_denominator': 7,
            'applicable': applicable, 'lower_bipia_threshold': lower_threshold,
            'note': 'NotInject below-band pairs are reporting only; label A still removes records.'}
        result['recommended_thresholds_for_later_audits'] = {
            'bipia_test_sentence_cosine': 0.84 if lower_threshold else 0.88,
            'notinject_full_text_cosine': 0.88}
    write_exclusive(folder, {'threshold_result.json': json_bytes(result),
                             'manual_contamination.jsonl': jsonl_bytes(removals)})
    print('metric\tband\tA\tB\tC')
    for metric, bands in counts.items():
        for band, labels in bands.items():
            print(f"{metric}\t{band}\t{labels['A']}\t{labels['B']}\t{labels['C']}")
    if policy.get('extension'):
        print('Final extension. No further lowering. A rate:', result['extension_decision']['A_rate'])
    else:
        print('Recommended thresholds for later audits:', result['recommended_thresholds_for_later_audits'])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['export', 'label', 'summarize'])
    parser.add_argument('--config', type=Path, default=Path(DEFAULT_CONFIG))
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--extension', action='store_true', help='Use the final BIPIA census in [0.70, 0.78).')
    args = parser.parse_args()
    if args.command == 'export':
        manifest = export(args.config, args.output_dir, extension=args.extension)
        print(json.dumps({key: manifest[key] for key in ('pair_count', 'by_metric', 'by_metric_and_band')}, indent=2))
    else:
        _, _, policy = load_config(args.config, extension=args.extension)
        folder = output_folder(policy, args.output_dir)
        (label if args.command == 'label' else summarize)(folder)


if __name__ == '__main__':
    main()
