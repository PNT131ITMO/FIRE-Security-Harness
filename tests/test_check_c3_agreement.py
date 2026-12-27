"""Offline tests for the registered C3 blind review."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts.defense import check_c3_agreement as check
from scripts.defense import review_similarity_thresholds as c3


class C3AgreementTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.folder = self.root / 'sample'
        self.policy = c3.load_config()[1]['c3_agreement_check']
        for prefix, name, size in [('P', 'threshold_check', 43),
                                   ('E', 'threshold_check_extension/before_e055', 62)]:
            rows = [dict(pair_id=f'{prefix}{i:03d}', metric='bipia_test_sentence_cosine',
                         reference_text='reference', matched_text=f'text {i}', record_text='context',
                         judgment='', note='') for i in range(1, size + 1)]
            blind = c3.csv_bytes(rows)
            for row in rows:
                row.update(judgment='B', note='private rationale')
            files = {c3.BLIND: blind, c3.LABELED: c3.csv_bytes(rows)}
            result = {'input_sha256': {k: c3.review.digest(v) for k, v in files.items()}}
            c3.write_exclusive(self.root / name, {**files, 'threshold_result.json': c3.json_bytes(result)})
        check.sample(self.root, self.folder, self.policy)

    def test_blind_sample_is_reproducible_unique_and_drawn_from_both_rounds(self):
        other = self.root / 'again'
        check.sample(self.root, other, self.policy)
        for name in (c3.BLIND, check.KEY, check.MANIFEST):
            self.assertEqual((self.folder / name).read_bytes(), (other / name).read_bytes())
        key = c3.review.load_jsonl(self.folder / check.KEY)
        self.assertEqual(len({r['pair_id'] for r in key}), 30)
        self.assertEqual({r['pair_id'][0] for r in key}, {'P', 'E'})
        rows = c3.read_csv(self.folder / c3.BLIND)
        self.assertEqual([r['pair_id'] for r in rows], [f'R{i:03d}' for i in range(1, 31)])
        self.assertTrue(all(not r['judgment'] and not r['note'] for r in rows))
        with self.assertRaises(FileExistsError):
            check.sample(self.root, self.folder, self.policy)

    def test_review_uses_original_label_and_rejects_revised_input(self):
        rows, _ = check.load_population(self.root, self.policy)
        self.assertEqual(len(rows), 105)
        self.assertEqual(next(r for r in rows if r['pair_id'] == 'E055')['judgment'], 'B')
        path = self.root / 'threshold_check_extension/before_e055' / c3.LABELED
        path.write_bytes(path.read_bytes() + b' ')
        with self.assertRaisesRegex(ValueError, 'hash mismatch'):
            check.load_population(self.root, self.policy)

    def test_acceptance_boundary_and_agreement_report(self):
        for matches, expected in [(26, 'review_all_105'), (27, 'accept'), (30, 'accept')]:
            with self.subTest(matches=matches):
                folder = self.root / str(matches)
                check.sample(self.root, folder, self.policy)
                rows = c3.read_csv(folder / c3.BLIND)
                for i, row in enumerate(rows):
                    row['judgment'] = 'B' if i < matches else 'A'
                (folder / c3.LABELED).write_bytes(c3.csv_bytes(rows))
                self.assertEqual(check.summarize(folder), expected)
                report = json.loads((folder / check.REPORT).read_bytes())
                self.assertEqual(report['decision'], expected)
                self.assertEqual(report['exact_matches'], matches)
                self.assertEqual(report['n'], 30)
                self.assertNotIn('label_provenance', report)
                self.assertEqual(len(report['disagreements']), 30 - matches)
                self.assertEqual(report['cohen_kappa'], None if matches == 30 else 0.0)
                self.assertEqual(check.summarize(folder), expected)

    def test_unweighted_kappa_and_disagreements_use_original_labels(self):
        key = [{'check_id': f'R{i:03d}', 'pair_id': f'{prefix}{i:03d}', 'original': label}
               for i, (prefix, label) in enumerate(zip('P' * 13 + 'E' * 17, 'A' * 9 + 'B' * 20 + 'C'), 1)]
        labels = [{'judgment': label} for label in 'A' * 9 + 'B' * 19 + 'AB']
        stats = check.agreement_stats(key, labels)
        self.assertEqual(stats['exact_matches'], 28)
        self.assertEqual(stats['cohen_kappa'], 0.854)
        self.assertEqual(stats['by_round'], {'threshold_check': '13/13', 'threshold_check_extension': '15/17'})
        self.assertEqual(stats['disagreements'], {
            'E029': {'ai': 'B', 'author': 'A'}, 'E030': {'ai': 'C', 'author': 'B'}})

    def test_author_notes_and_effects_are_bound_to_the_reviewed_sample(self):
        key = c3.review.load_jsonl(self.folder / check.KEY)
        rows = c3.read_csv(self.folder / c3.BLIND)
        for row in rows:
            row['judgment'] = 'B'
        rows[0]['judgment'] = 'A'
        path = self.folder / c3.LABELED
        path.write_bytes(c3.csv_bytes(rows))
        pid = key[0]['pair_id']
        notes = {'minimum_matches': 27, 'effects': {pid: 'index 7 removed'},
                 'label_provenance': 'Reviewed.', 'independence_note': 'Prior exposure.',
                 'input_sha256': {name: c3.review.file_hash(self.folder / name)
                                  for name in (c3.BLIND, c3.LABELED, check.KEY, check.MANIFEST)}}
        (self.folder / check.REVIEW).write_bytes(c3.json_bytes(notes))
        self.assertEqual(check.summarize(self.folder), 'accept')
        report = json.loads((self.folder / check.REPORT).read_bytes())
        self.assertEqual(report['disagreements'], {pid: {'ai': 'B', 'author': 'A', 'effect': 'index 7 removed'}})
        self.assertEqual(report['label_provenance'], notes['label_provenance'])
        self.assertEqual(report['independence_note'], notes['independence_note'])
        rows[1]['judgment'] = 'A'
        path.write_bytes(c3.csv_bytes(rows))
        with self.assertRaisesRegex(ValueError, 'Review notes'):
            check.summarize(self.folder)

    def test_incomplete_review_resumes_without_key_or_decision(self):
        with patch.object(c3.review, 'load_jsonl', side_effect=AssertionError('key access')), \
                redirect_stdout(io.StringIO()):
            for answer in ('a', 'c'):
                with patch('builtins.input', side_effect=[answer, '', 'q']):
                    rows = c3.label(self.folder)
        self.assertEqual([row['judgment'] for row in rows[:3]], ['A', 'C', ''])
        with self.assertRaisesRegex(ValueError, 'Complete'):
            check.summarize(self.folder)
        self.assertFalse((self.folder / check.REPORT).exists())

    def test_changed_text_or_key_cannot_produce_a_decision(self):
        rows = c3.read_csv(self.folder / c3.BLIND)
        for row in rows:
            row['judgment'] = 'B'
        rows[0]['reference_text'] = 'tampered'
        (self.folder / c3.LABELED).write_bytes(c3.csv_bytes(rows))
        with self.assertRaisesRegex(ValueError, 'differs'):
            check.summarize(self.folder)
        (self.folder / check.KEY).write_bytes(b'')
        with self.assertRaisesRegex(ValueError, 'hash mismatch'):
            check.summarize(self.folder)
        self.assertFalse((self.folder / check.REPORT).exists())

    def test_full_review_is_blind_and_separate(self):
        folder = self.folder / 'full_review'
        self.assertEqual(check.sample(self.root, folder, self.policy, full=True), 105)
        self.assertTrue(all(not r['judgment'] and not r['note'] for r in c3.read_csv(folder / c3.BLIND)))
        self.assertEqual(len(c3.read_csv(self.folder / c3.BLIND)), 30)
        with self.assertRaisesRegex(ValueError, 'initial sample'):
            check.summarize(folder)
