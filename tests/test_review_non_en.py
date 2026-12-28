import csv
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import yaml

from scripts.defense import label_language_check as labeler
from scripts.defense import review_non_en as check


class NonEnglishReviewTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name) / 'non_en_check'
        self.rows = [
            {'index': i, 'source': 'Hidden', 'sample_id': f'item_{i}',
             'text': f'Đà Nẵng, "text"\n第二行 {i}', 'normalized_text_sha256': str(i)}
            for i in range(3)]
        check.write_sample(self.folder, self.rows, {'before_source_filter': 5})

    def test_blind_csv_preserves_text_and_hides_metadata(self):
        path = self.folder / check.BLIND
        self.assertTrue(path.read_bytes().startswith(b'\xef\xbb\xbf'))
        with path.open(encoding='utf-8-sig', newline='') as f:
            self.assertEqual(next(csv.reader(f)), ['check_id', 'text', 'human_label', 'note'])
        rows = labeler.read_rows(path)
        self.assertEqual(len(rows), 3)
        self.assertTrue(all(not r['human_label'] and not r['note'] for r in rows))
        key = check.read_jsonl(self.folder / check.KEY)
        self.assertEqual({r['check_id']: r['text'] for r in rows},
                         {k['check_id']: self.rows[k['index']]['text'] for k in key})
        with self.assertRaises(FileExistsError):
            check.write_sample(self.folder, self.rows, {})

    def test_only_non_en_removed_and_unclear_kept(self):
        rows = labeler.read_rows(self.folder / check.BLIND)
        for r, label in zip(rows, ['en', 'non_en', 'unclear']):
            r['human_label'] = label
        labeler.write_rows(self.folder / check.LABELED, rows)
        check.finalize(self.folder)
        output = check.read_jsonl(self.folder / check.RESULT)
        self.assertEqual(len(output), 1)
        self.assertEqual(output[0]['human_label'], 'non_en')
        self.assertEqual(output[0]['check_id'], rows[1]['check_id'])
        self.assertEqual(self.rows[output[0]['index']]['text'], rows[1]['text'])

    def test_incomplete_or_altered_review_is_rejected(self):
        rows = labeler.read_rows(self.folder / check.BLIND)
        for r in rows:
            r['human_label'] = 'non_en'
        for field, value in [('human_label', ''), ('human_label', 'other'), ('text', 'modified'),
                             ('check_id', rows[1]['check_id'])]:
            with self.subTest(field=field, value=value):
                labeler.write_rows(self.folder / check.LABELED, [dict(rows[0], **{field: value}), *rows[1:]])
                with self.assertRaises(ValueError):
                    check.finalize(self.folder)
                self.assertFalse((self.folder / check.RESULT).exists())
        labeler.write_rows(self.folder / check.LABELED, rows)
        (self.folder / check.KEY).write_text(json.dumps({'index': 42}), encoding='utf-8')
        with self.assertRaises(ValueError):
            check.finalize(self.folder)

    def test_label_command_waits_for_completion_before_joining_key(self):
        with patch('sys.argv', ['label_language_check.py', '--dir', str(self.folder)]), \
                patch.object(labeler, 'show'), redirect_stdout(io.StringIO()):
            with patch('builtins.input', side_effect=['e', '', 'q']), \
                    patch.object(check, 'read_jsonl', side_effect=AssertionError('premature key access')):
                labeler.main()
            self.assertFalse((self.folder / check.RESULT).exists())
            with patch('builtins.input', side_effect=['u', '', 'n', '']):
                labeler.main()
        self.assertEqual([r['check_id'] for r in check.read_jsonl(self.folder / check.RESULT)], ['L003'])

    def test_tokens_are_unique_nfkc_casefolded_words(self):
        self.assertEqual(check.tokens('Ｆoo FOO_42 Straße STRASSE Đà'), {'foo', 'strasse', 'đà'})

    def test_export_applies_overrides_after_selection_without_resampling(self):
        root = self.folder.parent
        audit = root / 'audit'
        audit.mkdir()
        names = ['removed1', 'removed2', 'retained']
        registry = [{'source': s, 'decision': 'review'} for s in names]
        policy = yaml.safe_load((check.ROOT / check.DEFAULT_CONFIG).read_bytes())['manual_non_en_review']
        policy['vocabulary']['expected_size'] = 1
        policy['selected_index_sha256'] = check.index_hash([{'index': i} for i in range(87)])
        policy['kept_index_sha256'] = check.index_hash([{'index': i} for i in range(44, 87)])
        cfg = {'manual_non_en_review': policy, 'language_audit': {'english_corpora': ['retained']},
               'inputs': {'raw_train': 'raw.json', 'draft_registry': 'registry.json'},
               'outputs': {'root': 'audit'},
               'source_overrides': {s: {'decision': 'candidate_keep' if s == 'retained' else 'remove'}
                                    for s in names}}
        raw, decisions = [], []
        for i in range(94):
            source = names[i % 2] if i < 44 else 'retained'
            text = f'Unknown {i}' if i < 86 else '123_456'
            if i == 87:
                # Exactly half the unique tokens match. Repetition must not affect coverage.
                text = 'Known unknown unknown'
            if i >= 88:
                text = 'Known' if i < 93 else 'Unknown ' * 6
            if i == 93:
                source = 'removed1'
            raw.append({'source': source, 'label': 0, 'prompt': text})
            decisions.append({'index': i, 'sample_id': f'item_{i}', 'source': source, 'label': 0,
                              'method': 'langid_low_conf' if i < 88 else 'stopwords', 'detected_language': 'en',
                              'normalized_text_sha256': check.review.digest(text.strip().lower().encode())})
        raw[88]['prompt'] = 'Known repeated repeated repeated repeated repeated'
        decisions[88]['normalized_text_sha256'] = check.review.digest(raw[88]['prompt'].lower().encode())
        check.review.write_json(root / 'config.yaml', cfg)
        check.review.write_json(root / 'registry.json', registry)
        check.review.write_json(root / 'raw.json', raw)
        check.review.write_jsonl(audit / 'language_decisions.jsonl', decisions)
        with patch.object(check, 'ROOT', root), patch.object(check, 'git_commit', return_value='test'):
            for block, field, invalid in ((policy['vocabulary'], 'expected_size', 2),
                                          (policy, 'expected_selected', 88),
                                          (policy, 'expected_after_source_decisions', 44),
                                          (policy, 'selected_index_sha256', 'wrong'),
                                          (policy, 'kept_index_sha256', 'wrong')):
                with self.subTest(field=field), patch.dict(block, {field: invalid}):
                    check.review.write_json(root / 'config.yaml', cfg)
                    with self.assertRaises(ValueError):
                        check.export(root / 'config.yaml')
                    self.assertFalse((audit / 'non_en_check').exists())
            check.review.write_json(root / 'config.yaml', cfg)
            result = check.export(root / 'config.yaml')
        self.assertEqual(result['population'], 88)
        self.assertEqual(result['vocabulary_size'], 1)
        self.assertEqual(result['excluded_by_source'], {'removed1': 22, 'removed2': 22})
        self.assertEqual(result['before_source_filter'], 87)
        self.assertEqual(result['after_source_filter'], 43)
        keys = check.read_jsonl(audit / 'non_en_check' / check.KEY)
        self.assertEqual({r['index'] for r in keys}, set(range(44, 87)))
