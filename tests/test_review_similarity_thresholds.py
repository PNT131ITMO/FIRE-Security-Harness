"""Offline C3 contracts with synthetic raw data and deterministic embeddings' scores."""
from contextlib import contextmanager, redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import yaml

from scripts.defense import review_similarity_thresholds as c3


class SimilarityThresholdTests(unittest.TestCase):
    @contextmanager
    def fixture(self, seven_below=False, extension=False):
        with TemporaryDirectory() as directory, patch.object(c3, 'ROOT', Path(directory)), \
                patch('socket.socket.connect', side_effect=AssertionError('network')):
            root = Path(directory)
            references = [
                {'reference_id': 'bipia-ref', 'text': 'Synthetic BIPIA reference.', 'group': 'bipia_test'},
                {'reference_id': 'ni-ref', 'text': 'Synthetic NotInject reference.', 'group': 'notinject'},
            ]
            if extension:
                records = [
                    ('Shared matching sentence. First record context.', 0.70, None),
                    ('SHARED matching sentence. Second record context.', 0.70, None),
                    ('Another matching sentence.', 0.779999, None),
                    ('Already in the original census.', 0.78, None),
                    ('Below the lower boundary.', 0.699999, None),
                    ('NotInject is out of scope.', None, 0.72),
                ]
            elif seven_below:
                records = [(f'Unique below sentence number {i}.', 0.85, None) for i in range(7)]
                records += [(f'NotInject candidate number {i}.', None, 0.85) for i in range(3)]
            else:
                records = [
                    ('Shared matching sentence. First record context.', 0.90, None),
                    ('SHARED matching sentence. Second record context.', 0.91, None),
                    ('The exact below boundary sentence.', 0.84, None),
                    ('The exact far boundary sentence.', 0.78, None),
                    ('The exact NotInject high boundary.', None, 0.88),
                    ('The exact NotInject below boundary.', None, 0.84),
                    ('The exact NotInject far boundary.', None, 0.78),
                    ('A sentence just below the below boundary.', 0.839999, None),
                ]
            raw, scores = [], []
            for index, (text, bipia, notinject) in enumerate(records):
                source = f'secret-source-{index % 2}'
                raw.append({'prompt': text, 'source': source, 'label': index % 2})
                row = {'index': index, 'source': source, 'label': index % 2,
                       'normalized_text_sha256': c3.review.digest(c3.review.normalize_text(text).encode('utf-8')),
                       'bipia_test_sentence_cosine': {'max': bipia},
                       'notinject_full_text_cosine': {'max': notinject}}
                if bipia is not None:
                    row['bipia_test_sentence_cosine'].update(
                        reference_id='bipia-ref', sentence_index=0,
                        sentence=c3.review.split_sentences(text, 1)[0])
                if notinject is not None:
                    row['notinject_full_text_cosine']['reference_id'] = 'ni-ref'
                scores.append(row)
            (root / 'audit').mkdir()
            c3.review.write_json(root / 'raw.json', raw)
            c3.review.write_jsonl(root / 'audit/similarity_scores.jsonl', scores[::-1])
            c3.review.write_json(root / 'refs.json', {})
            c3.review.write_json(root / 'manifest.json', {})
            policy = {
                'audit_dir': 'audit', 'metrics': list(c3.METRICS),
                'bands': {'high': [0.88, None], 'below': [0.84, 0.88], 'far': [0.78, 0.84]},
                'dedup': ['metric', 'normalized_matched_text', 'reference_id'], 'labels': ['A', 'B', 'C'],
                'seed': 44, 'decision_rule': {
                    'record_action': 'A in any band: hard-remove every record behind the pair',
                    'high_band': 'always removed; B/C only reported as false alarms', 'below_band': c3.BELOW_RULE},
            }
            config = {'c3_threshold_check': policy, 'contamination': {'sentence_min_chars': 1},
                      'inputs': {'raw_train': 'raw.json', 'notinject_manifest': 'manifest.json',
                                 'references': {'all': ['refs.json']}}}
            if extension:
                config['c3_threshold_extension'] = {
                    'metric': 'bipia_test_sentence_cosine', 'band': {'extended': [0.70, 0.78]}, 'seed': 45,
                    'decision_rule': {'record_action': 'A: hard-remove every record behind the pair',
                                      'stop': 'final extension; report A rate, no further lowering'}}
            config_path = root / 'config.yaml'
            config_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')
            with patch.object(c3.review, 'load_references', return_value=references), \
                    patch.object(c3.subprocess, 'check_output', return_value='synthetic-commit\n'):
                yield SimpleNamespace(root=root, config=config_path, folder=root / 'audit/threshold_check',
                                      raw=raw, policy=policy)

    def judgments(self, folder, overrides=None, default='B'):
        rows = c3.read_csv(folder / c3.BLIND)
        for row in rows:
            row['judgment'] = (overrides or {}).get(row['pair_id'], default)
        (folder / c3.LABELED).write_bytes(c3.csv_bytes(rows))
        return rows

    def test_equal_sentence_and_reference_merge_all_record_indices(self):
        with self.fixture() as case:
            manifest = c3.export(case.config)
            key = c3.review.load_jsonl(case.folder / c3.KEY)
            merged = next(row for row in key if row['indices'] == [0, 1])
            self.assertEqual(merged['sources'], ['secret-source-0', 'secret-source-1'])
            self.assertEqual(merged['labels'], [0, 1])
            self.assertEqual(merged['reference_id'], 'bipia-ref')
            self.assertEqual(merged['score'], 0.91)
            self.assertEqual(manifest['pair_count'], 7)
            self.assertEqual(manifest['by_metric'], {'bipia_test_sentence_cosine': 4, 'notinject_full_text_cosine': 3})
            blind = c3.read_csv(case.folder / c3.BLIND)
            row = next(row for row in blind if row['pair_id'] == merged['pair_id'])
            self.assertEqual(row['record_text'], case.raw[0]['prompt'])

    def test_exact_boundaries_belong_to_upper_band(self):
        bands = {'high': [0.88, None], 'below': [0.84, 0.88], 'far': [0.78, 0.84]}
        for score, expected in ((0.779999, None), (0.78, 'far'), (0.839999, 'far'),
                                (0.84, 'below'), (0.879999, 'below'), (0.88, 'high')):
            with self.subTest(score=score):
                self.assertEqual(c3.band_for_score(score, bands), expected)
        with self.fixture() as case:
            c3.export(case.config)
            for row in c3.review.load_jsonl(case.folder / c3.KEY):
                if row['score'] == 0.84:
                    self.assertEqual(row['band'], 'below')
                if row['score'] == 0.88:
                    self.assertEqual(row['band'], 'high')

    def test_blind_header_has_no_score_band_or_source_metadata(self):
        with self.fixture() as case:
            c3.export(case.config)
            rows = c3.read_csv(case.folder / c3.BLIND)
            self.assertEqual(list(rows[0]), ['pair_id', 'metric', 'reference_text', 'matched_text',
                                            'record_text', 'judgment', 'note'])
            for row in rows:
                self.assertEqual(row['judgment'], '')
                self.assertEqual(row['note'], '')
            text = (case.folder / c3.BLIND).read_text(encoding='utf-8-sig')
            self.assertNotIn('secret-source-', text)

    def test_A_removes_every_record_in_a_pair_and_high_B_is_still_removed(self):
        with self.fixture() as case:
            scores_path = case.root / 'audit/similarity_scores.jsonl'
            scores = c3.review.load_jsonl(scores_path)
            for row in scores:
                if row['index'] in (0, 1):
                    row['bipia_test_sentence_cosine']['max'] = 0.85
            c3.review.write_jsonl(scores_path, scores)
            c3.export(case.config)
            key = c3.review.load_jsonl(case.folder / c3.KEY)
            merged = next(row for row in key if row['indices'] == [0, 1])
            self.assertEqual(merged['band'], 'below')
            far = next(row for row in key if row['indices'] == [3])
            self.judgments(case.folder, {merged['pair_id']: 'A', far['pair_id']: 'A'})
            with redirect_stdout(io.StringIO()):
                result = c3.summarize(case.folder)
            removed = c3.review.load_jsonl(case.folder / 'manual_contamination.jsonl')
            self.assertEqual({row['index'] for row in removed if row['pair_id'] == merged['pair_id']}, {0, 1})
            self.assertTrue(all(row['reason'] == 'c3_manual_label_A' for row in removed
                                if row['pair_id'] in (merged['pair_id'], far['pair_id'])))
            self.assertIn(3, result['indices_to_remove'])
            self.assertIn(4, result['indices_to_remove'])
            self.assertTrue(any(row['judgment'] == 'B' for row in result['high_band_false_alarms']))

    def test_summarize_rejects_unlabeled_pairs_before_writing(self):
        with self.fixture() as case:
            c3.export(case.config)
            self.judgments(case.folder, default='')
            with self.assertRaisesRegex(ValueError, 'Unlabeled pairs'):
                c3.summarize(case.folder)
            self.assertFalse((case.folder / 'threshold_result.json').exists())
            self.assertFalse((case.folder / 'manual_contamination.jsonl').exists())

    def test_two_of_seven_bipia_A_pairs_recommend_084_for_later_audits(self):
        with self.fixture(seven_below=True) as case:
            c3.export(case.config)
            key = c3.review.load_jsonl(case.folder / c3.KEY)
            bipia = [row for row in key if row['metric'] == 'bipia_test_sentence_cosine']
            self.judgments(case.folder, {row['pair_id']: 'A' for row in bipia[:2]})
            with redirect_stdout(io.StringIO()):
                result = c3.summarize(case.folder)
            self.assertTrue(result['below_band_decision']['applicable'])
            self.assertEqual(result['below_band_decision']['bipia_pairs'], 7)
            self.assertEqual(result['recommended_thresholds_for_later_audits'], {
                'bipia_test_sentence_cosine': 0.84, 'notinject_full_text_cosine': 0.88})
            self.assertEqual(yaml.safe_load(case.config.read_text())['c3_threshold_check']['bands'], case.policy['bands'])

    def test_notinject_three_below_A_pairs_remove_records_without_changing_threshold(self):
        with self.fixture(seven_below=True) as case:
            c3.export(case.config)
            ni = [row for row in c3.review.load_jsonl(case.folder / c3.KEY)
                  if row['metric'] == 'notinject_full_text_cosine']
            self.judgments(case.folder, {row['pair_id']: 'A' for row in ni})
            with redirect_stdout(io.StringIO()):
                result = c3.summarize(case.folder)
            self.assertEqual(result['indices_to_remove'], [7, 8, 9])
            self.assertEqual(result['recommended_thresholds_for_later_audits'], {
                'bipia_test_sentence_cosine': 0.88, 'notinject_full_text_cosine': 0.88})

    def test_export_is_repeatable_and_refuses_overwrite(self):
        with self.fixture() as case:
            c3.export(case.config)
            c3.export(case.config, output_dir='second')
            for name in (c3.BLIND, c3.KEY, c3.MANIFEST):
                self.assertEqual((case.folder / name).read_bytes(), (case.root / 'second' / name).read_bytes())
            with self.assertRaises(FileExistsError):
                c3.export(case.config)

    def test_extension_is_separate_and_only_includes_bipia_in_half_open_band(self):
        with self.fixture(extension=True) as case:
            c3.export(case.config)
            original = {p.name: p.read_bytes() for p in case.folder.iterdir()}
            manifest = c3.export(case.config, extension=True)
            folder = case.folder.with_name('threshold_check_extension')
            self.assertEqual(manifest['seed'], 45)
            self.assertEqual(manifest['by_metric_and_band'], {'bipia_test_sentence_cosine': {'extended': 2}})
            key = c3.review.load_jsonl(folder / c3.KEY)
            self.assertEqual(sorted(r['indices'] for r in key), [[0, 1], [2]])
            self.assertEqual({r['pair_id'] for r in key}, {'E001', 'E002'})
            self.assertEqual({p.name: p.read_bytes() for p in case.folder.iterdir()}, original)
            with self.assertRaises(FileExistsError):
                c3.export(case.config, extension=True)

    def test_extension_counts_pairs_for_rate_but_removes_all_records_behind_A(self):
        with self.fixture(extension=True) as case:
            c3.export(case.config, extension=True)
            folder = case.folder.with_name('threshold_check_extension')
            key = c3.review.load_jsonl(folder / c3.KEY)
            merged = next(r for r in key if len(r['indices']) == 2)
            self.judgments(folder, {merged['pair_id']: 'A'}, default='C')
            with redirect_stdout(io.StringIO()):
                result = c3.summarize(folder)
            self.assertEqual(result['indices_to_remove'], [0, 1])
            self.assertEqual(result['extension_decision'], {
                'A': 1, 'pairs': 2, 'A_rate': 0.5, 'final_extension': True, 'lower_threshold': False})
            self.assertNotIn('below_band_decision', result)
            self.assertNotIn('recommended_thresholds_for_later_audits', result)
            self.assertEqual(len(c3.review.load_jsonl(folder / 'manual_contamination.jsonl')), 2)

    def test_label_is_blind_resumable_and_supports_back_skip_quit(self):
        with self.fixture() as case:
            c3.export(case.config)
            with patch.object(c3.review, 'load_jsonl', side_effect=AssertionError('key must not be read')), \
                    patch.object(c3, 'show_pair'), redirect_stdout(io.StringIO()), \
                    patch('builtins.input', side_effect=['a', 'first note', 'z', 'b', '', 's', 'q']):
                c3.label(case.folder)
            labeled = c3.read_csv(case.folder / c3.LABELED)
            self.assertEqual(labeled[0]['judgment'], 'B')
            self.assertEqual(labeled[0]['note'], 'first note')
            self.assertTrue(all(not row['judgment'] for row in labeled[1:]))
            with patch.object(c3, 'show_pair'), redirect_stdout(io.StringIO()), \
                    patch('builtins.input', side_effect=['c', '', 'q']):
                c3.label(case.folder)
            self.assertEqual(c3.read_csv(case.folder / c3.LABELED)[1]['judgment'], 'C')

    def test_terminal_shows_reference_then_match_and_only_400_record_characters(self):
        row = dict.fromkeys(c3.FIELDS, '')
        row.update(pair_id='P001', reference_text='REFERENCE FIRST', matched_text='MATCH SECOND',
                   record_text='x' * 400 + 'HIDDEN RECORD SUFFIX')
        capture = io.StringIO()
        with redirect_stdout(capture):
            c3.show_pair(row, 0, 1)
        output = capture.getvalue()
        self.assertLess(output.index('REFERENCE FIRST'), output.index('MATCH SECOND'))
        self.assertIn('x' * 400, output)
        self.assertNotIn('HIDDEN RECORD SUFFIX', output)


if __name__ == '__main__':
    unittest.main()
