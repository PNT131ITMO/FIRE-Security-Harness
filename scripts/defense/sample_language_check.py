"""Draw the pre-registered blind C2 language sample offline; never overwrite it."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
import csv
import hashlib
import json
from pathlib import Path
import random
import subprocess
import unicodedata

import yaml


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = 'configs/defense/injecguard_quarantine_review_v1.yaml'
OUTPUTS = ('language_check_blind.csv', 'language_check_key.jsonl', 'language_check_manifest.json')
KEY_FIELDS = ('index', 'sample_id', 'source', 'label', 'method', 'detected_language',
              'normalized_text_sha256')


def sha256(path):
    hasher = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            hasher.update(chunk)
    return hasher.hexdigest()


def read_jsonl(path):
    with Path(path).open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def has_non_ascii_letter(text):
    return any(ord(char) > 127 and unicodedata.category(char).startswith('L') for char in text)


def deduplicate(records):
    """Keep the smallest raw index for each normalized text."""
    seen = set()
    result = []
    for row in sorted(records, key=lambda row: row['index']):
        identity = row['normalized_text_sha256']
        if identity not in seen:
            result.append(row)
            seen.add(identity)
    return result


def draw(population, n, cap, rng):
    if type(n) is not int or n < 1:
        raise ValueError('Group n must be a positive integer.')
    if cap is not None and (type(cap) is not int or cap < 1):
        raise ValueError('per_source_cap must be null or a positive integer.')
    target = min(n, len(population))
    if cap is None:
        return rng.sample(population, target)
    shuffled = list(population)
    rng.shuffle(shuffled)
    counts = Counter()
    selected = []
    for row in shuffled:
        if len(selected) == target:
            break
        if counts[row['source']] < cap:
            selected.append(row)
            counts[row['source']] += 1
    if len(selected) != target:
        raise ValueError('Source cap prevents a full sample; do not silently relax the registered cap.')
    return selected


def git_commit():
    return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()


def run(config_path=None, output_dir=None, *, check_config=None):
    config_path = (ROOT / (config_path or DEFAULT_CONFIG)).resolve()
    config = yaml.safe_load(config_path.read_text(encoding='utf-8'))
    if check_config is None:
        check_config = ('c2_language_check_v3' if config.get('language_scope', {}).get('policy_version') == 3
                        else 'c2_language_check')
    policy = config[check_config]
    if policy['dedup_key'] != 'normalized_text_sha256':
        raise ValueError('C2 requires normalized_text_sha256 from language_decisions.jsonl.')
    if policy['non_ascii_letter'] != 'any char with ord > 127 and Unicode category L*':
        raise ValueError('Unsupported non_ascii_letter rule.')
    if type(policy['seed']) is not int:
        raise ValueError('seed must be an integer.')
    folder = (ROOT / (output_dir or policy['output_dir'])).resolve()
    for name in OUTPUTS:
        if (folder / name).exists():
            raise FileExistsError(f'Output already exists: {folder / name}')

    excluded = policy.get('exclude_indices', [])
    if (not isinstance(excluded, list) or any(type(i) is not int or i < 0 for i in excluded)
            or len(excluded) != len(set(excluded))):
        raise ValueError('Invalid registered exclusion indices.')
    if check_config == 'c2_language_check_v3' and not excluded:
        raise ValueError('C2 v3 requires exclusion of the prior sample indices.')
    excluded = set(excluded)
    exclusion_source = None
    if 'exclude_indices_from' in policy:
        exclusion_path = ROOT / policy['exclude_indices_from']
        exclusion_source = {'path': exclusion_path.resolve().relative_to(ROOT).as_posix(),
                            'sha256': policy['exclude_indices_file_sha256'],
                            'verified_against_file': exclusion_path.is_file()}
        if exclusion_path.is_file():
            if sha256(exclusion_path) != policy['exclude_indices_file_sha256']:
                raise ValueError('Prior sample exclusion file hash mismatch.')
            source_indices = [row['index'] for row in read_jsonl(exclusion_path)]
            if set(source_indices) != excluded or len(source_indices) != len(excluded):
                raise ValueError('Prior sample exclusion file indices mismatch.')

    audit_folder = ROOT / policy.get('audit_dir', config['outputs']['root'])
    paths = [audit_folder / 'rejected_language.jsonl', audit_folder / 'language_decisions.jsonl',
             ROOT / config['inputs']['raw_train']]
    # Validate that all provenance paths can be represented relative to the repo.
    input_hashes = {path.resolve().relative_to(ROOT).as_posix(): sha256(path) for path in paths}
    config_info = {'path': config_path.relative_to(ROOT).as_posix(), 'sha256': sha256(config_path)}
    rejected = read_jsonl(paths[0])
    decisions = read_jsonl(paths[1])
    raw = json.loads(paths[2].read_text(encoding='utf-8'))
    if not isinstance(raw, list):
        raise ValueError('Raw train input must be a list.')
    by_index = {}
    for decision in decisions:
        index = decision['index']
        if type(index) is not int or not 0 <= index < len(raw) or index in by_index:
            raise ValueError(f'Invalid or repeated decision index: {index}')
        original = raw[index]
        text = original['prompt']
        if not isinstance(text, str):
            raise ValueError(f'Raw prompt is not a string: {index}')
        normalized = ' '.join(unicodedata.normalize('NFKC', text).split()).casefold()
        expected_hash = hashlib.sha256(normalized.encode('utf-8')).hexdigest()
        if (decision['source'] != original['source'] or decision['label'] != original['label']
                or decision['normalized_text_sha256'] != expected_hash
                or decision['detected_language'] not in ('en', 'non_en')):
            raise ValueError(f'Decision does not match raw input: {index}')
        by_index[index] = {key: decision[key] for key in KEY_FIELDS} | {'text': text}
    rejected_indices = set()
    rejected_rows = []
    for row in rejected:
        index = row['index']
        decision = by_index.get(index)
        if (decision is None or index in rejected_indices or decision['detected_language'] != 'non_en'
                or any(row[key] != decision[key] for key in
                       ('sample_id', 'source', 'label', 'method', 'detected_language'))):
            raise ValueError(f'Rejected row does not match language decision: {index}')
        rejected_rows.append(decision)
        rejected_indices.add(index)
    if rejected_indices != {i for i, row in by_index.items() if row['detected_language'] == 'non_en'}:
        raise ValueError('Rejected input and language decisions disagree on the rejected population.')

    populations = {}
    for group, rule in policy['groups'].items():
        if rule['pool'] not in ('kept', 'rejected'):
            raise ValueError(f'Unknown group pool: {rule["pool"]}')
        base = rejected_rows if rule['pool'] == 'rejected' else [
            row for row in by_index.values() if row['detected_language'] == 'en']
        populations[group] = [row for row in base if row['method'] == rule['method']
                              and row['index'] not in excluded
                              and (not rule.get('require_non_ascii_letter', False)
                                   or has_non_ascii_letter(row['text']))]
    # A normalized text must not appear twice in the final blind sample, even
    # when normalization-equivalent raw texts received different methods.
    representatives = {row['normalized_text_sha256']: row['index']
                       for row in deduplicate([r for pop in populations.values() for r in pop])}
    rng = random.Random(policy['seed'])
    selected = []
    group_stats = {}
    for group, rule in policy['groups'].items():
        population = populations[group]
        unique = [row for row in deduplicate(population)
                  if row['index'] == representatives[row['normalized_text_sha256']]]
        sample = draw(unique, rule['n'], rule['per_source_cap'], rng)
        group_stats[group] = {
            'population_before_dedup': len(population), 'population_after_dedup': len(unique),
            'requested_n': rule['n'], 'sampled_n': len(sample),
            'by_source': dict(sorted(Counter(row['source'] for row in sample).items())),
            'population_shortfall': len(unique) < rule['n'],
            'note': 'All available unique records selected; population smaller than n.'
                    if len(unique) < rule['n'] else None,
        }
        selected.extend({'group': group, **row} for row in sample)
    rng.shuffle(selected)
    key_rows = [{'check_id': f'L{i:03d}', 'group': row['group'],
                 **{key: row[key] for key in KEY_FIELDS}}
                for i, row in enumerate(selected, 1)]
    manifest = {
        'seed': policy['seed'], 'group_order': list(policy['groups']), 'groups': group_stats,
        'check_config': check_config, 'excluded_indices': sorted(excluded),
        'exclusion_source': exclusion_source,
        'dedup_key': policy['dedup_key'], 'dedup_scope': 'all_group_populations',
        'dedup_representative': 'smallest raw index; populations sorted by index before sampling',
        'sampled_total': len(selected), 'input_sha256': input_hashes, 'config': config_info,
        'git_commit': git_commit(), 'c2_language_check': policy,
    }
    # Open every target exclusively before writing; never modify a previous run.
    folder.mkdir(parents=True, exist_ok=True)
    created = []
    try:
        with ExitStack() as stack:
            blind = stack.enter_context((folder / OUTPUTS[0]).open('x', encoding='utf-8-sig', newline=''))
            created.append(folder / OUTPUTS[0])
            key = stack.enter_context((folder / OUTPUTS[1]).open('x', encoding='utf-8', newline='\n'))
            created.append(folder / OUTPUTS[1])
            metadata = stack.enter_context((folder / OUTPUTS[2]).open('x', encoding='utf-8', newline='\n'))
            created.append(folder / OUTPUTS[2])
            writer = csv.DictWriter(blind, fieldnames=['check_id', 'text', 'human_label', 'note'])
            writer.writeheader()
            for identity, row in zip(key_rows, selected):
                writer.writerow({'check_id': identity['check_id'], 'text': row['text'],
                                 'human_label': '', 'note': ''})
                key.write(json.dumps(identity, ensure_ascii=False, allow_nan=False) + '\n')
            blind.flush()
            key.flush()
            manifest['output_sha256'] = {name: sha256(folder / name) for name in OUTPUTS[:2]}
            metadata.write(json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    except BaseException:
        for path in reversed(created):
            path.unlink()
        raise
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path(DEFAULT_CONFIG))
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--check-config', choices=['c2_language_check', 'c2_language_check_v3'],
                        help='YAML sampling block; defaults to the registered language policy version')
    args = parser.parse_args()
    manifest = run(args.config, args.output_dir, check_config=args.check_config)
    print(json.dumps({'sampled_total': manifest['sampled_total'], 'groups': manifest['groups']}, indent=2))


if __name__ == '__main__':
    main()
