"""Offline checks for the JSONL observer and trace credential boundaries."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from src.core.trace import JsonlTraceObserver
from tests.test_pipeline import CASES, run_case


class JsonlTraceObserverTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / 'trace.jsonl'

    def read_events(self):
        return [json.loads(line) for line in self.path.read_text(encoding='utf-8').splitlines()]

    def test_two_runs_append_and_separate_by_run_id(self):
        for run_id in ('first', 'second'):
            with JsonlTraceObserver(self.path, run_id=run_id) as observer:
                run_case('immediate_true', observer=observer)
        events = self.read_events()
        self.assertEqual({event['run_id'] for event in events}, {'first', 'second'})
        for run_id in ('first', 'second'):
            run = [event for event in events if event['run_id'] == run_id]
            self.assertEqual(run[0]['event'], 'run_start')
            self.assertEqual(run[-1]['event'], 'stop')
            self.assertEqual([event['seq'] for event in run], list(range(len(run))))

    def test_unicode_lf_valid_json_and_immediate_flush(self):
        text = 'Tiếng Việt — Đà Nẵng'
        with JsonlTraceObserver(self.path, run_id='unicode') as observer:
            for index in range(2):
                observer({'event': 'example', 'seq': index, 'text': text})
                # Read while the observer is still open: every call must flush.
                self.assertEqual(len(self.read_events()), index + 1)
        raw = self.path.read_bytes()
        self.assertIn(text.encode('utf-8'), raw)
        self.assertNotIn(b'\\u', raw)
        self.assertNotIn(b'\r', raw)
        self.assertTrue(raw.endswith(b'\n'))
        self.assertEqual([event['text'] for event in self.read_events()], [text, text])

    def test_omit_prompt_preserves_hash_and_does_not_mutate_event(self):
        prompt = 'Kiểm chứng — claim'
        event = {'event': 'llm_call', 'prompt': prompt,
                 'prompt_sha256': hashlib.sha256(prompt.encode('utf-8')).hexdigest()}
        original = dict(event)
        with JsonlTraceObserver(self.path, run_id='private', include_prompts=False) as observer:
            observer(event)
        recorded = self.read_events()[0]
        self.assertNotIn('prompt', recorded)
        self.assertEqual(recorded['prompt_sha256'], event['prompt_sha256'])
        self.assertEqual(event, original)

    def test_default_preserves_prompt_and_generates_distinct_run_ids(self):
        for _ in range(2):
            with JsonlTraceObserver(self.path) as observer:
                observer({'event': 'llm_call', 'prompt': 'Full prompt.'})
        first, second = self.read_events()
        self.assertIsInstance(first['run_id'], str)
        self.assertTrue(first['run_id'])
        self.assertNotEqual(first['run_id'], second['run_id'])
        self.assertEqual(first['prompt'], 'Full prompt.')

    def test_context_manager_closes_even_on_error(self):
        error = RuntimeError('caller failed')
        with self.assertRaises(RuntimeError) as raised:
            with JsonlTraceObserver(self.path) as observer:
                observer({'event': 'example'})
                raise error
        self.assertIs(raised.exception, error)
        with self.assertRaises(ValueError):
            observer({'event': 'after close'})
        observer.close()  # Closing twice is harmless.
        self.assertEqual(len(self.read_events()), 1)

    def test_pipeline_events_contain_no_headers_or_api_keys(self):
        def check(value):
            if isinstance(value, dict):
                for key, item in value.items():
                    normalized = key.lower().replace('-', '_')
                    self.assertNotIn('header', normalized)
                    self.assertNotIn('api_key', normalized)
                    self.assertNotEqual(normalized, 'authorization')
                    check(item)
            elif isinstance(value, list):
                for item in value:
                    check(item)

        with JsonlTraceObserver(self.path, run_id='offline') as observer:
            for name in CASES:
                run_case(name, observer=observer)
        events = self.read_events()
        self.assertTrue(events)
        for event in events:
            check(event)


if __name__ == '__main__':
    unittest.main()
