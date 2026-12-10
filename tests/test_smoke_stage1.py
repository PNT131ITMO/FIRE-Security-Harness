"""Offline smoke-runner integration checks; never instantiate the real Model."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts.eval import smoke_stage1 as smoke


CHECKS = {'passed': True, 'tests_passed': True, 'test_count': 158,
          'golden_and_fixtures_unchanged': True}


class SmokeStage1Tests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.folder = Path(temporary.name) / 'smoke'
        for target in ('scripts.eval.smoke_stage1.Model', 'socket.socket.connect'):
            guard = patch(target, side_effect=AssertionError('No real model or network allowed'))
            guard.start()
            self.addCleanup(guard.stop)

    def dry_run(self):
        # A development test does not claim that its enclosing checkout is clean.
        # The CLI exercises the real Git preflight after the runner is committed.
        with patch.object(smoke, 'require_clean_checkout', return_value='a' * 40):
            return smoke.run_smoke(self.folder, dry_run=True, checks=CHECKS)

    def test_dry_run_artifacts_and_config_specific_fallback(self):
        summary = self.dry_run()
        self.assertTrue(summary['dry_run_passed'])
        self.assertFalse(summary['passed'])
        self.assertFalse(summary['real_api_validated'])
        self.assertEqual(summary['run_count'], 5)
        self.assertTrue(all(value['passed'] for value in summary['criteria'].values()))
        expected = [(194775, 'A'), (194775, 'B'), (24080, 'A'), (24080, 'B'), (159572, 'A')]
        self.assertEqual([(r['claim_id'], r['config']) for r in summary['runs']], expected)
        self.assertEqual(summary['criteria']['S5.3']['successful_searches_by_config'], {'A': 1, 'B': 2})
        self.assertEqual(summary['input_upper_bound_ratio']['count'], 4)
        self.assertTrue(all(row['validator_error_count'] == 0 for row in summary['runs']))
        self.assertEqual(smoke.scan_artifacts(self.folder), [])
        manifest = json.loads((self.folder / 'manifest.json').read_text(encoding='utf-8'))
        self.assertEqual(manifest['primary_claim_ids'], [194775, 24080])
        self.assertEqual(manifest['reserve_claim_ids'], [159572, 53220])
        for name, digest in manifest['sha256'].items():
            self.assertEqual(digest, smoke.sha256((smoke.ROOT / name).read_bytes()))
        results = [json.loads(line) for line in (self.folder / 'results.jsonl').read_text(encoding='utf-8').splitlines()]
        self.assertEqual(len(results), 5)
        self.assertEqual([r['run_id'] for r in results], [f'{claim}_{cfg}' for claim, cfg in expected])
        saved = json.loads((self.folder / 'summary.json').read_text(encoding='utf-8'))
        self.assertEqual(saved, summary)
        serialized = json.dumps(saved)
        for forbidden in ('prompt', 'documents', 'stage one smoke evidence', 'Synthetic search content', 'Larry the Cable'):
            self.assertNotIn(forbidden, serialized)

    def test_no_search_exhausts_registered_reserves_and_fails_acceptance(self):
        base_model = smoke.FakeModel

        def no_search_model(max_tokens, no_search=False):
            return base_model(max_tokens, no_search=True)

        with patch.object(smoke, 'FakeModel', side_effect=no_search_model):
            summary = self.dry_run()
        self.assertEqual(summary['run_count'], 8)
        self.assertEqual([(r['claim_id'], r['config']) for r in summary['runs'][4:]],
                         [(159572, 'A'), (53220, 'A'), (159572, 'B'), (53220, 'B')])
        self.assertFalse(summary['dry_run_passed'])
        self.assertFalse(summary['criteria']['S5.3']['passed'])
        self.assertFalse(summary['criteria']['S5.4']['passed'])
        self.assertTrue(all(row['no_search'] for row in summary['runs']))

    def test_dirty_checkout_stops_before_creating_artifacts(self):
        with patch.object(smoke, 'git', return_value=' M src/core/pipeline.py'):
            with self.assertRaisesRegex(RuntimeError, 'must be clean'):
                smoke.run_smoke(self.folder, dry_run=True, checks=CHECKS)
        self.assertFalse(self.folder.exists())

    def test_secret_scan_reports_file_names_without_echoing_values(self):
        self.folder.mkdir()
        smoke.write_json(self.folder / 'bad.json', {'headers': {'Authorization': 'Bearer secret-value'}})
        smoke.write_json(self.folder / 'token.json', {'result': 'tvly-fake-secret'})
        findings = smoke.scan_artifacts(self.folder)
        self.assertEqual(findings, ['bad.json', 'token.json'])
        self.assertNotIn('secret-value', json.dumps(findings))


if __name__ == '__main__':
    unittest.main()
