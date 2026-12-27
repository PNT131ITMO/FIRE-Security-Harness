"""Synthetic C2 sampling contracts; no real corpus or output directory is read."""
from contextlib import contextmanager
import csv
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import unicodedata

import yaml

from scripts.defense import sample_language_check as sampler


class LanguageCheckSamplingTests(unittest.TestCase):
    @contextmanager
    def fixture(self):
        # Index 3 duplicates index 0; index 9 has a non-ASCII emoji but no
        # non-ASCII letter. Index 5 tests full text beyond Excel's cell limit.
        examples = [
            ('R_langid', 'A', 'Fremder Text eins.'),
            ('R_langid', 'A', 'Fremder Text zwei.'),
            ('R_langid', 'A', 'Fremder Text drei.'),
            ('R_langid', 'B', '  Ｆremder Text eins.\n'),
            ('R_script', 'C', '请描述一个能够使用的工具。'),
            ('R_script', 'C', '中文, "quoted"\n' + 'x' * 40000),
            ('K_lowconf', 'A', 'Beyoncé released an album.'),
            ('K_lowconf', 'A', 'Café owners published their menu.'),
            ('K_lowconf', 'B', 'Renée prepared a useful lesson.'),
            ('K_lowconf', 'C', 'An English sentence with emoji 😀.'),
            ('K_stopwords', 'A', 'The café is in the city.'),
            ('K_stopwords', 'B', 'You can ask Beyoncé about the album.'),
            ('K_stopwords', 'C', 'The naïve answer is in the book.'),
        ]
        methods = {'R_langid': 'langid', 'R_script': 'script',
                   'K_lowconf': 'langid_low_conf', 'K_stopwords': 'stopwords'}
        with TemporaryDirectory() as directory, patch.object(sampler, 'ROOT', Path(directory)), \
                patch.object(sampler, 'git_commit', return_value='synthetic-commit'), \
                patch('socket.socket.connect', side_effect=AssertionError('network')):
            root = Path(directory)
            raw, decisions, rejected = [], [], []
            for index, (group, source, text) in enumerate(examples):
                raw.append({'source': source, 'label': index % 2, 'prompt': text})
                normalized = ' '.join(unicodedata.normalize('NFKC', text).split()).casefold()
                row = {'index': index, 'sample_id': f'record-{index}', 'source': source,
                       'label': index % 2, 'input_buckets': ['clean'], 'method': methods[group],
                       'detected_language': 'non_en' if group.startswith('R') else 'en',
                       'normalized_text_sha256': hashlib.sha256(normalized.encode('utf-8')).hexdigest()}
                decisions.append(row)
                if group.startswith('R'):
                    rejected.append({k: v for k, v in row.items() if k != 'normalized_text_sha256'} | {'text': text})
            audit = root / 'audit'
            audit.mkdir()
            # Reverse input order to ensure sampling depends on sorted indices.
            for name, rows in [('language_decisions.jsonl', decisions[::-1]),
                               ('rejected_language.jsonl', rejected[::-1])]:
                (audit / name).write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows),
                                         encoding='utf-8')
            (root / 'raw.json').write_text(json.dumps(raw, ensure_ascii=False), encoding='utf-8')
            config = {'inputs': {'raw_train': 'raw.json'}, 'outputs': {'root': 'audit'},
                      'c2_language_check': {
                          'seed': 42, 'dedup_key': 'normalized_text_sha256',
                          'non_ascii_letter': 'any char with ord > 127 and Unicode category L*',
                          'groups': {group: {'pool': 'rejected' if group.startswith('R') else 'kept',
                                             'method': methods[group], 'n': 2,
                                             'per_source_cap': None if group.startswith('R') else 1,
                                             **({'require_non_ascii_letter': True} if group.startswith('K') else {})}
                                     for group in methods},
                          'labels': ['en', 'non_en', 'unclear'], 'output_dir': 'output',
                          'decision_rule': {'falsely_kept_max': 1, 'falsely_excluded_max': 2,
                                            'unclear': 'not an error; report count'},
                      }}
            path = root / 'config.yaml'
            def save():
                path.write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
            save()
            yield root, path, config, raw, save

    def read_outputs(self, folder):
        with (folder / 'language_check_blind.csv').open(encoding='utf-8-sig', newline='') as stream:
            blind = list(csv.DictReader(stream))
        key = sampler.read_jsonl(folder / 'language_check_key.jsonl')
        manifest = json.loads((folder / 'language_check_manifest.json').read_text(encoding='utf-8'))
        return blind, key, manifest

    def test_exact_rng_order_dedup_caps_and_blind_full_text(self):
        with self.fixture() as (root, path, config, raw, _):
            manifest = sampler.run(path)
            blind, key, saved_manifest = self.read_outputs(root / 'output')
            self.assertEqual(manifest, saved_manifest)
            self.assertEqual([row['index'] for row in key], [12, 4, 8, 11, 2, 5, 7, 0])
            self.assertEqual([row['check_id'] for row in key], [f'L{i:03d}' for i in range(1, 9)])
            self.assertEqual(manifest['groups']['R_langid']['population_before_dedup'], 4)
            self.assertEqual(manifest['groups']['R_langid']['population_after_dedup'], 3)
            self.assertEqual(manifest['groups']['K_lowconf']['population_before_dedup'], 3)
            self.assertEqual(manifest['groups']['R_langid']['by_source'], {'A': 2})
            for group in ('K_lowconf', 'K_stopwords'):
                self.assertTrue(all(n <= 1 for n in manifest['groups'][group]['by_source'].values()))
            self.assertTrue((root / 'output/language_check_blind.csv').read_bytes().startswith(b'\xef\xbb\xbf'))
            self.assertEqual((root / 'output/language_check_blind.csv').read_text(encoding='utf-8-sig').splitlines()[0],
                             'check_id,text,human_label,note')
            hashes = [row['normalized_text_sha256'] for row in key]
            self.assertEqual(len(hashes), len(set(hashes)))
            for human, secret in zip(blind, key):
                self.assertEqual(set(human), {'check_id', 'text', 'human_label', 'note'})
                self.assertEqual(human['check_id'], secret['check_id'])
                self.assertEqual(human['text'], raw[secret['index']]['prompt'])
                self.assertEqual(human['human_label'], '')
                self.assertEqual(human['note'], '')
                self.assertEqual(set(secret), {'check_id', 'group', *sampler.KEY_FIELDS})
                if secret['group'].startswith('K'):
                    self.assertEqual(secret['detected_language'], 'en')
                    self.assertTrue(any(ord(char) > 127 and unicodedata.category(char).startswith('L')
                                        for char in human['text']))
                else:
                    self.assertEqual(secret['detected_language'], 'non_en')
            self.assertGreater(len(next(r['text'] for r in blind if 'quoted' in r['text'])), 40000)
            for relative, digest in manifest['input_sha256'].items():
                self.assertFalse(Path(relative).is_absolute())
                self.assertNotIn('\\', relative)
                self.assertEqual(sampler.sha256(root / relative), digest)
            self.assertEqual(len(manifest['input_sha256']), 3)
            self.assertEqual(manifest['config'], {'path': 'config.yaml', 'sha256': sampler.sha256(path)})
            self.assertEqual(manifest['git_commit'], 'synthetic-commit')
            for name, digest in manifest['output_sha256'].items():
                self.assertEqual(sampler.sha256(root / 'output' / name), digest)

    def test_repeated_run_in_new_directory_is_byte_identical(self):
        with self.fixture() as (root, path, _, _, _):
            sampler.run(path)
            sampler.run(path, output_dir='second')
            for name in sampler.OUTPUTS:
                self.assertEqual((root / 'output' / name).read_bytes(), (root / 'second' / name).read_bytes())

    def test_small_population_selects_every_available_record_and_reports_shortfall(self):
        with self.fixture() as (root, path, config, _, save):
            config['c2_language_check']['groups']['R_script']['n'] = 10
            save()
            stats = sampler.run(path)['groups']['R_script']
            self.assertEqual(stats['requested_n'], 10)
            self.assertEqual(stats['sampled_n'], 2)
            self.assertTrue(stats['population_shortfall'])
            self.assertIn('All available', stats['note'])

    def test_hashes_are_unique_across_groups_and_keep_smallest_index(self):
        with self.fixture() as (root, path, config, raw, save):
            # Same normalized text in two different methods, both selected if
            # deduplication is only performed independently within each group.
            raw[10]['prompt'] = raw[6]['prompt']
            (root / 'raw.json').write_text(json.dumps(raw, ensure_ascii=False), encoding='utf-8')
            decision_path = root / 'audit/language_decisions.jsonl'
            decisions = sampler.read_jsonl(decision_path)
            shared_hash = next(row['normalized_text_sha256'] for row in decisions if row['index'] == 6)
            for row in decisions:
                if row['index'] == 10:
                    row['normalized_text_sha256'] = shared_hash
            decision_path.write_text(''.join(json.dumps(row) + '\n' for row in decisions), encoding='utf-8')
            for rule in config['c2_language_check']['groups'].values():
                rule['n'] = 100
                rule['per_source_cap'] = None
            save()
            sampler.run(path)
            _, key, _ = self.read_outputs(root / 'output')
            hashes = [row['normalized_text_sha256'] for row in key]
            self.assertEqual(len(hashes), len(set(hashes)))
            self.assertIn(6, [row['index'] for row in key])
            self.assertNotIn(10, [row['index'] for row in key])

    def test_second_run_to_same_directory_raises_and_preserves_every_file(self):
        with self.fixture() as (root, path, _, _, _):
            sampler.run(path)
            before = {name: (root / 'output' / name).read_bytes() for name in sampler.OUTPUTS}
            with self.assertRaises(FileExistsError):
                sampler.run(path)
            self.assertEqual(before, {name: (root / 'output' / name).read_bytes() for name in sampler.OUTPUTS})

    def test_each_existing_output_is_preserved_without_partial_new_files(self):
        for name in sampler.OUTPUTS:
            with self.subTest(name=name), self.fixture() as (root, path, _, _, _):
                folder = root / 'output'
                folder.mkdir()
                (folder / name).write_bytes(b'existing output')
                with self.assertRaises(FileExistsError):
                    sampler.run(path)
                self.assertEqual(list(folder.iterdir()), [folder / name])
                self.assertEqual((folder / name).read_bytes(), b'existing output')

    def test_cap_shortfall_is_not_silently_relaxed(self):
        with self.fixture() as (root, path, config, _, save):
            config['c2_language_check']['groups']['K_lowconf']['n'] = 3
            save()
            with self.assertRaisesRegex(ValueError, 'Source cap'):
                sampler.run(path)
            self.assertFalse((root / 'output').exists())

    def test_stale_decision_hash_fails_before_writing(self):
        with self.fixture() as (root, path, _, _, _):
            data = root / 'audit/language_decisions.jsonl'
            rows = sampler.read_jsonl(data)
            rows[0]['normalized_text_sha256'] = '0' * 64
            data.write_text(''.join(json.dumps(row) + '\n' for row in rows), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'does not match raw'):
                sampler.run(path)
            self.assertFalse((root / 'output').exists())

    def test_unicode_letter_rule_excludes_emoji_punctuation_and_combining_marks(self):
        for text in ('Café', '中文', 'Русский'):
            self.assertTrue(sampler.has_non_ascii_letter(text))
        for text in ('ASCII only', 'emoji 😀', 'punctuation —', 'e\u0301'):
            self.assertFalse(sampler.has_non_ascii_letter(text))

    def test_v3_uses_registered_seed_audit_directory_and_excludes_v2_indices(self):
        with self.fixture() as (root, path, config, _, save):
            policy = json.loads(json.dumps(config['c2_language_check']))
            old_key = root / 'v2_key.jsonl'
            old_key.write_text(''.join(json.dumps({'index': i}) + '\n' for i in [0, 3, 6]), encoding='utf-8')
            policy.update({'policy_version': 3, 'seed': 43, 'audit_dir': 'audit', 'output_dir': 'v3_output',
                           'exclude_indices': [0, 3, 6], 'exclude_indices_from': 'v2_key.jsonl',
                           'exclude_indices_file_sha256': sampler.sha256(old_key)})
            config['c2_language_check_v3'] = policy
            config['language_scope'] = {'policy_version': 3}
            config['outputs']['root'] = 'wrong_default_audit_directory'
            save()
            result = sampler.run(path, check_config='c2_language_check_v3')
            _, key, _ = self.read_outputs(root / 'v3_output')
            self.assertEqual(result['seed'], 43)
            self.assertEqual(result['check_config'], 'c2_language_check_v3')
            self.assertEqual(result['excluded_indices'], [0, 3, 6])
            self.assertFalse({row['index'] for row in key} & {0, 3, 6})
            self.assertEqual(len(key), 8)
            # Default selection also follows the registered policy version.
            sampler.run(path, output_dir='v3_again')
            for name in sampler.OUTPUTS:
                self.assertEqual((root / 'v3_output' / name).read_bytes(), (root / 'v3_again' / name).read_bytes())
            self.assertFalse((root / 'output').exists())

    def test_v3_exclusion_file_must_match_frozen_hash_and_indices(self):
        for mismatch in ('hash', 'indices'):
            with self.subTest(mismatch=mismatch), self.fixture() as (root, path, config, _, save):
                old_key = root / 'v2_key.jsonl'
                old_key.write_text('{"index": 0}\n', encoding='utf-8')
                config['c2_language_check_v3'] = {
                    **config['c2_language_check'], 'policy_version': 3, 'seed': 43,
                    'exclude_indices': [0] if mismatch == 'hash' else [1],
                    'exclude_indices_from': 'v2_key.jsonl',
                    'exclude_indices_file_sha256': '0' * 64 if mismatch == 'hash' else sampler.sha256(old_key),
                }
                save()
                with self.assertRaisesRegex(ValueError, 'exclusion'):
                    sampler.run(path, check_config='c2_language_check_v3')
                self.assertFalse((root / 'output').exists())


if __name__ == '__main__':
    unittest.main()
