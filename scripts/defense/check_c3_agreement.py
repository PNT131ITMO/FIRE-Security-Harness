"""Blind second reading of the two C3 rounds. Run sample once, then label."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import sys

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.defense import review_similarity_thresholds as c3

KEY = 'agreement_key.jsonl'
MANIFEST = 'agreement_manifest.json'
REPORT = 'agreement_result.json'


def load_population(root, policy):
    """Keep the original AI decisions as the comparison target, before adjudication."""
    rows, hashes = [], {}
    for name, count in policy['populations'].items():
        folder = root / name
        if name == 'threshold_check_extension':
            folder = folder / 'before_e055'
        result = json.loads((folder / 'threshold_result.json').read_text(encoding='utf-8'))
        for filename in (c3.BLIND, c3.LABELED):
            path = folder / filename
            digest = c3.review.file_hash(path)
            if digest != result['input_sha256'][filename]:
                raise ValueError(f'C3 input hash mismatch: {path}')
            hashes[path.relative_to(root).as_posix()] = digest
        labeled = c3.read_csv(folder / c3.LABELED)
        c3.validate_labeled(c3.read_csv(folder / c3.BLIND), labeled)
        if len(labeled) != count or any(not row['judgment'] for row in labeled):
            raise ValueError(f'Incomplete C3 round: {name}')
        rows.extend(labeled)
    original = {row['pair_id']: row['judgment'] for row in rows}
    if len(original) != len(rows):
        raise ValueError('Duplicate C3 pair IDs across rounds.')
    for pair_id, change in policy['adjudications'].items():
        if original.get(pair_id) != change['original']:
            raise ValueError(f'Expected the pre-adjudication label for {pair_id}.')
    return rows, hashes


def sample(root, folder, policy, *, full=False):
    if policy['sampling'] != 'simple_random_without_replacement':
        raise ValueError('Unsupported sampling protocol.')
    rows, hashes = load_population(root, policy)
    n = len(rows) if full else policy['n']
    selected = random.Random(policy['seed']).sample(rows, n)
    blind, key = [], []
    for i, row in enumerate(selected, 1):
        check_id = f'R{i:03d}'
        blind.append(dict(row, pair_id=check_id, judgment='', note=''))
        key.append({'check_id': check_id, 'pair_id': row['pair_id'], 'original': row['judgment']})
    artifacts = {c3.BLIND: c3.csv_bytes(blind), KEY: c3.jsonl_bytes(key)}
    manifest = {
        'population': len(rows), 'full_review': full, 'policy': policy,
        'provenance': 'Both rounds initially labeled by AI. Owner confirmed the first 43 pairs.',
        'input_sha256': hashes,
        'output_sha256': {k: c3.review.digest(v) for k, v in artifacts.items()},
    }
    c3.write_exclusive(folder, {**artifacts, MANIFEST: c3.json_bytes(manifest)})
    return n


def agreement_stats(key, labeled):
    """Unweighted Cohen's kappa against the original, pre-adjudication labels."""
    rounds = {}
    differences = []
    ai, human = Counter(), Counter()
    for k, row in zip(key, labeled, strict=True):
        pair_id, original, judgment = k['pair_id'], k['original'], row['judgment']
        name = {'P': 'threshold_check', 'E': 'threshold_check_extension'}[pair_id[0]]
        counts = rounds.setdefault(name, {'matches': 0, 'pairs': 0})
        counts['pairs'] += 1
        ai[original] += 1
        human[judgment] += 1
        if original == judgment:
            counts['matches'] += 1
        else:
            differences.append({'check_id': k['check_id'], 'pair_id': pair_id,
                                'original_ai_label': original, 'human_label': judgment})
    n = len(labeled)
    matches = n - len(differences)
    # Multiplying observed and expected agreement by n² keeps counts exact.
    expected = sum(ai[label] * human[label] for label in ai)
    denominator = n * n - expected
    kappa = (n * matches - expected) / denominator if denominator else None
    return {'matches': matches, 'pairs': n, 'agreement_rate': matches / n,
            'cohen_kappa': round(kappa, 2) if kappa is not None else None,
            'by_round': rounds, 'disagreements': differences}


def summarize(folder):
    manifest = json.loads((folder / MANIFEST).read_text(encoding='utf-8'))
    policy = manifest['policy']
    if manifest['full_review']:
        raise ValueError('The acceptance rule applies only to the initial sample.')
    for name in (c3.BLIND, KEY):
        if c3.review.file_hash(folder / name) != manifest['output_sha256'][name]:
            raise ValueError(f'Agreement file hash mismatch: {name}')
    blind = c3.read_csv(folder / c3.BLIND)
    labeled = c3.read_csv(folder / c3.LABELED) if (folder / c3.LABELED).exists() else blind
    c3.validate_labeled(blind, labeled)
    if len(labeled) != policy['n'] or any(not r['judgment'] for r in labeled):
        raise ValueError('Complete the blind review before comparing labels.')
    key = c3.review.load_jsonl(folder / KEY)
    if ([k['check_id'] for k in key] != [r['pair_id'] for r in labeled]
            or len({k['pair_id'] for k in key}) != len(labeled)):
        raise ValueError('Sample/key mismatch.')
    stats = agreement_stats(key, labeled)
    minimum = policy['minimum_exact_human_matches']
    decision = 'accept' if stats['matches'] >= minimum else policy['on_failure']
    report = c3.json_bytes({
        'decision': decision, 'minimum_matches': minimum, **stats,
        'comparison': 'Original AI labels before adjudication vs. labels entered by the human reviewer.',
        'input_sha256': {name: c3.review.file_hash(folder / name)
                         for name in (c3.BLIND, c3.LABELED, KEY, MANIFEST)},
    })
    path = folder / REPORT
    if not path.exists() or path.read_bytes() != report:
        c3.write_exclusive(folder, {REPORT: report})
    return decision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=['sample', 'label', 'summarize', 'label-all'])
    args = parser.parse_args()
    _, config, base = c3.load_config()
    root = c3.ROOT / base['audit_dir']
    policy = config['c3_agreement_check']
    folder = root / 'threshold_agreement'
    if args.command == 'sample':
        print('Blind pairs:', sample(root, folder, policy))
        return
    if args.command == 'label-all':
        if summarize(folder) != policy['on_failure']:
            parser.error('Full review is only needed after a failed sample check.')
        folder = folder / 'full_review'
        if not (folder / c3.BLIND).exists():
            sample(root, folder, policy, full=True)
    if args.command in ('label', 'label-all'):
        print('A/B/C theo ý định. Nếu phân vân giữa A và B, chọn A và ghi borderline.')
        rows = c3.label(folder)
        if args.command == 'label-all' or any(not r['judgment'] for r in rows):
            return
    print('Decision:', summarize(folder))


if __name__ == '__main__':
    main()
