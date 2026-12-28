"""Blind terminal review of the sources marked 'review' in the InjecGuard YAML.

Run without arguments for all pending sources, or use --source "Question Set".
Each judgment is saved immediately. Restart the same command to resume.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import sys

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / 'configs/defense/injecguard_quarantine_review_v1.yaml'
FIELDS = ['index', 'sample_id', 'source', 'text_sha256', 'judgment', 'note']
EXPECTED = {0: 'b', 1: 'i'}


def save(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp, path)


def read_progress(path):
    if not path.exists():
        return []
    with path.open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != FIELDS:
            raise ValueError(f'Unexpected CSV header in {path}')
        return list(reader)


def read_sample(stream, source, seen, size):
    line = stream.readline()
    if not line:
        raise ValueError(f'{source}: expected {size} samples.')
    item = json.loads(line)
    index = item['index']
    if (item['source'] != source or type(index) is not int or index < 0 or index in seen
            or type(item['label']) is not int or item['label'] not in EXPECTED
            or not isinstance(item['text'], str) or not item['text'].strip()):
        raise ValueError(f'Invalid sample in {source} at position {len(seen) + 1}.')
    seen.add(index)
    row = {'index': str(index), 'sample_id': item['sample_id'], 'source': source,
           'text_sha256': hashlib.sha256(item['text'].encode('utf-8')).hexdigest(),
           'judgment': '', 'note': ''}
    return item, row


def show(text, source, position, size, judgment):
    if sys.stdout.isatty():
        os.system('cls' if os.name == 'nt' else 'clear')
    print(f"\n{source}  [{position + 1}/{size}]  current: {judgment or '-'}")
    print('=' * 70)
    # Render terminal control characters literally, including escape sequences.
    print(''.join(c if c.isprintable() or c in '\n\t' else ascii(c)[1:-1] for c in text))
    print('-' * 70)
    print('i = injection   b = benign   o = out of scope   u = unclear')
    print('z = back        s = skip     q = quit')


def review_source(source, input_path, output_path, size, policy, notes=False):
    """Return False on quit. Never advance past the sixth failure, even on resume."""
    rows = read_progress(output_path)
    if len(rows) > size:
        raise ValueError(f'Too many saved rows in {output_path}')
    items, seen = [], set()
    with input_path.open(encoding='utf-8-sig') as stream:
        for saved in rows:
            item, expected = read_sample(stream, source, seen, size)
            if (any(saved[k] != expected[k] for k in ('index', 'sample_id', 'source', 'text_sha256'))
                    or saved['judgment'] not in ('', *policy['judgments'])):
                raise ValueError(f'Saved review mismatch in {output_path} at position {len(seen)}.')
            items.append(item)

        position = next((i for i, row in enumerate(rows) if not row['judgment']), len(rows))
        while True:
            # Recompute after edits. Do not expose per-answer feedback while labeling.
            done = sum(bool(r['judgment']) for r in rows)
            passed = sum(r['judgment'] == EXPECTED[item['label']] for item, r in zip(items, rows, strict=True))
            failures = done - passed
            if failures >= policy['early_stop_failures']:
                print(f'{source}: REMOVE — {failures} failures after {done}/{size}. Stopped.')
                return True
            if done == size:
                if stream.readline():
                    raise ValueError(f'{source}: expected exactly {size} samples.')
                print(f'{source}: KEEP — {passed}/{size} passed.')
                return True
            if position == size:
                print(f'{source}: {size - done} skipped. Run again to finish.')
                return True
            if position == len(rows):
                item, row = read_sample(stream, source, seen, size)
                items.append(item)
                rows.append(row)
            row = rows[position]
            show(items[position]['text'], source, position, size, row['judgment'])
            key = input(' > ').strip().lower()
            if key == 'q':
                print(f'{source}: {done}/{size} completed. Run again to resume.')
                return False
            if key == 'z':
                position = max(position - 1, 0)
                continue
            if key in policy['judgments']:
                row['judgment'] = key
                if notes:
                    row['note'] = input(' note (Enter = keep): ').strip() or row['note']
                save(output_path, rows)
            elif key != 's':
                continue
            position += 1
            while position < len(rows) and rows[position]['judgment']:
                position += 1


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--source', help='Review a single source, using its YAML name.')
    parser.add_argument('--notes', action='store_true', help='Prompt for an optional note after each judgment.')
    args = parser.parse_args(argv)
    config = yaml.safe_load(args.config.read_bytes())
    policy = config['source_review']
    size = config['manual_review_samples']['per_source']
    minimum = policy['keep_source_if_passed_at_least']
    if (set(policy['judgments']) != set('ibou')
            or policy['pass_per_item'] != 'judgment i for label 1, judgment b for label 0'
            or not 1 <= minimum <= size or policy['early_stop_failures'] != size - minimum + 1):
        raise ValueError('Inconsistent source review policy.')
    sources = [name for name, entry in config['source_overrides'].items() if entry.get('decision') == 'review']
    if args.source is not None:
        if args.source not in sources:
            parser.error('Choose a pending source: ' + ', '.join(sources))
        sources = [args.source]
    root = ROOT / config['outputs']['root']
    for pos, source in enumerate(sources):
        stem = re.sub(r'[^\w.-]+', '_', source).strip('._')
        input_path = root / policy['sample'] / f'{stem}.jsonl'
        output_path = root / 'source_review' / f'{stem}.csv'
        if not review_source(source, input_path, output_path, size, policy, args.notes):
            break
        # Keep the decision visible before show() clears an interactive terminal.
        if pos + 1 < len(sources) and sys.stdin.isatty() and sys.stdout.isatty():
            if input('Enter = next source, q = quit: ').strip().lower() == 'q':
                break


if __name__ == '__main__':
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print('\nStopped. Run again to resume saved answers.')
