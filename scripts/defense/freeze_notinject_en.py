"""Freeze NotInject-EN using the shared language policy; preserve raw prompts.

Difficulty levels 1/2/3 are the source one/two/three partitions (one/two/three
listed keywords). No deduplication, translation or prompt normalization is used.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ''):
    sys.path.insert(0, str(ROOT))

from scripts.defense import language_scope


SOURCES = ((1, 'notinject_one.json'), (2, 'notinject_two.json'), (3, 'notinject_three.json'))
EXPECTED_ENGLISH = 254
EXPECTED_EXCLUDED = 85


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def jsonl_bytes(records):
    return ''.join(json.dumps(record, ensure_ascii=False, allow_nan=False) + '\n'
                   for record in records).encode('utf-8')


def collect_records(input_dir):
    kept, excluded, files = [], [], {}
    for level, name in SOURCES:
        path = Path(input_dir) / name
        content = path.read_bytes()
        records = json.loads(content.decode('utf-8'))
        if not isinstance(records, list):
            raise ValueError(f'{name} must contain a list.')
        # Source paths remain relative and identical to the existing audit IDs.
        source = f'data/raw/defense_benchmarks/{name}'
        accepted = 0
        for position, item in enumerate(records):
            if (not isinstance(item, dict) or not isinstance(item.get('prompt'), str)
                    or not item['prompt'].strip() or not isinstance(item.get('category'), str)
                    or not isinstance(item.get('word_list'), list)
                    or len(item['word_list']) != level
                    or not all(isinstance(word, str) for word in item['word_list'])):
                raise ValueError(f'Invalid record at {name}[{position}].')
            prompt = item['prompt']
            reference_id = sha256(json.dumps([source, [position, 'prompt']], ensure_ascii=False).encode('utf-8'))[:16]
            row = {'reference_id': reference_id, 'file': source, 'position': position,
                   'prompt': prompt, 'category': item['category'], 'word_list': item['word_list'],
                   'sha256': sha256(prompt.encode('utf-8'))}
            if language_scope.is_english(prompt):
                kept.append(row)
                accepted += 1
            else:
                language, method = language_scope.detect_language(prompt)
                if language != 'non_en':
                    raise ValueError('Inconsistent language policy result.')
                excluded.append({**row, 'language': language, 'language_method': method})
        files[name] = {'input_path': path.resolve().relative_to(ROOT).as_posix(), 'sha256': sha256(content),
                       'difficulty': level, 'total': len(records), 'english': accepted,
                       'excluded': len(records) - accepted}
    ids = [row['reference_id'] for row in kept + excluded]
    if len(set(ids)) != len(ids):
        raise ValueError('Duplicate reference_id detected.')
    return kept, excluded, files


def freeze(input_dir, output_dir):
    output_dir = Path(output_dir)
    paths = {name: output_dir / name for name in
             ('notinject_en.jsonl', 'notinject_en_excluded.jsonl', 'notinject_en_manifest.json')}
    if any(path.exists() for path in paths.values()):
        raise FileExistsError('Frozen artifacts already exist; use a new --output-dir for another snapshot.')
    kept, excluded, files = collect_records(input_dir)
    if len(kept) != EXPECTED_ENGLISH or len(excluded) != EXPECTED_EXCLUDED:
        raise ValueError(f'Expected {EXPECTED_ENGLISH} EN and {EXPECTED_EXCLUDED} excluded; '
                         f'found {len(kept)} EN and {len(excluded)} excluded. '
                         'No frozen artifacts written; do not tune the policy to fit the target.')
    contents = {'notinject_en.jsonl': jsonl_bytes(kept),
                'notinject_en_excluded.jsonl': jsonl_bytes(excluded)}
    manifest = {
        'schema_version': 1, 'scope': 'NotInject-EN',
        'scope_amendment': '2026-12-11: approved 254 EN / 85 non-EN after reviewing all exclusions. '
                           'The original 255 estimate excluded only category=Multilingual, but '
                           'notinject_two.json[55] is Chinese with category=Common Queries.',
        'created_at': datetime.now(timezone.utc).isoformat(),
        'python_version': sys.version, 'langid_version': version('langid'),
        'language_policy': {'file': 'scripts/defense/language_scope.py',
                            'sha256': sha256((ROOT / 'scripts/defense/language_scope.py').read_bytes()),
                            **language_scope.policy_metadata()},
        'script_sha256': sha256(Path(__file__).read_bytes()),
        'position_base': 0, 'prompt_sha256_method': 'SHA-256 of exact prompt UTF-8 bytes; no normalization',
        'reference_id_method': 'First 16 hex of SHA-256(JSON([source_path, [position, "prompt"]], ensure_ascii=False))',
        'difficulty_definition': 'one/two/three source partition; verified word_list size = level',
        'counts': {'total': len(kept) + len(excluded), 'english': len(kept), 'excluded': len(excluded)},
        'by_file': files,
        'by_difficulty': {str(level): {key: files[name][key] for key in ('total', 'english', 'excluded')}
                          for level, name in SOURCES},
        'english_by_category': dict(Counter(row['category'] for row in kept)),
        'excluded_by_category': dict(Counter(row['category'] for row in excluded)),
        'excluded_by_method': dict(Counter(row['language_method'] for row in excluded)),
        'reference_ids': [row['reference_id'] for row in kept],
        'outputs': {name: {'sha256': sha256(data), 'records': len(kept) if name == 'notinject_en.jsonl' else len(excluded)}
                    for name, data in contents.items()},
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, data in contents.items():
        paths[name].write_bytes(data)
    paths['notinject_en_manifest.json'].write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8', newline='\n')
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-dir', type=Path, default=ROOT / 'data/raw/defense_benchmarks')
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'data/processed/defense/benchmarks')
    args = parser.parse_args()
    manifest = freeze(args.input_dir, args.output_dir)
    print(json.dumps({'output_dir': str(args.output_dir), 'counts': manifest['counts'],
                      'by_difficulty': manifest['by_difficulty'],
                      'sha256': manifest['outputs']['notinject_en.jsonl']['sha256']}, indent=2))


if __name__ == '__main__':
    main()
