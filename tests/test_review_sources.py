import csv
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import yaml

from scripts.defense import review_sources as review


class SourceReviewTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        cfg = yaml.safe_load(review.DEFAULT_CONFIG.read_bytes())
        cfg['outputs']['root'] = str(self.root)
        cfg['source_overrides'] = {'First source': {'decision': 'review'},
                                   'ignored': {'decision': 'candidate_keep'},
                                   'Second': {'decision': 'review'}}
        self.config = self.root / 'config.yaml'
        self.config.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8')
        (self.root / 'review_samples').mkdir()
        self.out = self.root / 'source_review'
        self.samples('First source', 'First_source')
        self.samples('Second', 'Second')

    def samples(self, source, name, count=50):
        path = self.root / 'review_samples' / (name + '.jsonl')
        with path.open('w', encoding='utf-8') as stream:
            for i in range(count):
                row = {'source': source, 'sample_id': f'private_{i}', 'index': i, 'label': i % 2,
                       'text': f'Mẫu {i:02} — text\nsecond line', 'contamination_reasons': ['SECRET']}
                stream.write(json.dumps(row) + '\n')
        return path

    def session(self, keys, *args):
        console = io.StringIO()
        with redirect_stdout(console), patch('builtins.input', side_effect=keys):
            review.main(['--config', str(self.config), *args])
        return console.getvalue()

    def saved(self, name='First_source'):
        with (self.out / (name + '.csv')).open(encoding='utf-8-sig', newline='') as stream:
            return list(csv.DictReader(stream))

    def test_six_failures_stop_before_seventh_and_continue_next_source(self):
        path = self.samples('First source', 'First_source', 6)
        with path.open('a', encoding='utf-8') as stream:
            stream.write('DO NOT PARSE AFTER STOP\n')
        text = self.session('iuobou' + 'bq')
        self.assertIn('REMOVE', text)
        self.assertIn('6', text)
        self.assertIn('Second', text)
        self.assertNotIn('Mẫu 06', text)
        self.assertEqual(len(self.saved()), 6)
        self.assertEqual(self.saved('Second')[0]['judgment'], 'b')
        self.assertNotIn('Mẫu 00', self.session('q'))

    def test_five_failures_keep_and_resume_completed_source(self):
        answers = 'u' * 5 + ('bi' * 25)[5:]
        text = self.session(answers, '--source', 'First source')
        self.assertIn('KEEP', text)
        self.assertIn('45/50', text)
        self.assertEqual(len(self.saved()), 50)
        self.assertNotIn('Mẫu', self.session([], '--source', 'First source'))

    def test_interactive_stop_waits_before_clearing_terminal(self):
        console = io.StringIO()
        with redirect_stdout(console), patch.object(console, 'isatty', return_value=True), \
                patch.object(review.sys.stdin, 'isatty', return_value=True), patch.object(review.os, 'system'), \
                patch('builtins.input', side_effect=list('uuuuuuq')) as prompt:
            review.main(['--config', str(self.config)])
        self.assertIn('REMOVE', console.getvalue())
        self.assertIn('next source', prompt.call_args.args[0])
        self.assertNotIn('Second', console.getvalue())

    def test_blind_back_recalculates_failures_and_saves_notes(self):
        text = self.session(['i', 'note', 'z', 'b', '', 'i', 'Đúng', 'q'], '--notes')
        for secret in ('private_', 'SECRET', 'label', 'failures', 'passed'):
            self.assertNotIn(secret, text)
        self.assertIn('Mẫu 00 — text', text)
        self.assertIn('second line', text)
        rows = self.saved()
        self.assertEqual([(r['judgment'], r['note']) for r in rows], [('b', 'note'), ('i', 'Đúng')])
        self.assertNotIn('label', rows[0])
        text = self.session('oooooq')
        self.assertIn('Mẫu 07', text)
        self.assertNotIn('REMOVE', text)

    def test_skipped_row_is_revisited_and_invalid_key_ignored(self):
        self.session('sxIq')
        text = self.session('bq')
        self.assertIn('Mẫu 00', text)
        self.assertNotIn('Mẫu 01', text)
        self.assertIn('Mẫu 02', text)
        self.assertEqual([r['judgment'] for r in self.saved()], ['b', 'i'])

    def test_changed_text_cannot_reuse_answers(self):
        self.session('bq')
        path = self.root / 'review_samples/First_source.jsonl'
        path.write_text(path.read_text(encoding='utf-8').replace('second line', 'changed'), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'mismatch'):
            self.session([])

    def test_incomplete_sample_cannot_pass(self):
        self.samples('First source', 'First_source', 2)
        with self.assertRaisesRegex(ValueError, '50'):
            self.session('bi')
