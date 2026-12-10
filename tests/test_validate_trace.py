"""Golden traces and deliberately corrupted events for the offline validator."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.eval.validate_trace import validate_trace
from tests.test_pipeline import CASES, GOLDEN, run_case
from tests.test_trace import RecordingObserver


class ValidateTraceTests(unittest.TestCase):
    def capture(self, name):
        observer = RecordingObserver()
        actual = run_case(name, observer=observer)
        return actual, observer.events

    def validate(self, events, actual, **kwargs):
        result = actual['result']
        return validate_trace(events, result['answer'], result['searches'], result['usage'], **kwargs)

    def test_all_16_golden_cases_are_valid(self):
        golden = json.loads(GOLDEN.read_text(encoding='utf-8'))['cases']
        self.assertEqual(len(CASES), 16)
        for name in CASES:
            with self.subTest(case=name):
                actual, events = self.capture(name)
                self.assertEqual(actual, golden[name])
                self.assertEqual(self.validate(events, actual, expected_metrics={
                    'no_search': not actual['search_calls'],
                    'early_stop': name == 'early_stop_repeated_query',
                }), [])

    def test_five_corruptions_are_detected(self):
        actual, original = self.capture('search_then_answer')
        for corruption in ('missing_stop', 'swapped_seq', 'missing_llm_call', 'wrong_verdict', 'wrong_schema'):
            with self.subTest(corruption=corruption):
                events = deepcopy(original)
                if corruption == 'missing_stop':
                    events.pop()
                    expected = 'exactly one stop'
                elif corruption == 'swapped_seq':
                    events[1]['seq'], events[2]['seq'] = events[2]['seq'], events[1]['seq']
                    expected = 'seq must be'
                elif corruption == 'missing_llm_call':
                    del events[1]
                    # Repair the envelope so the dangling reference must be detected.
                    for index, event in enumerate(events):
                        event['seq'] = index
                    expected = 'decision.call_index'
                elif corruption == 'wrong_verdict':
                    events[-1]['verdict'] = 'False'
                    expected = 'stop.verdict'
                else:
                    events[1]['schema_version'] = 1
                    expected = 'schema_version'
                errors = self.validate(events, actual)
                self.assertTrue(any(expected in error for error in errors), errors)

    def test_jsonl_selects_one_run_id(self):
        first, first_events = self.capture('immediate_true')
        second, second_events = self.capture('search_then_answer')
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'trace.jsonl'
            events = [{**event, 'run_id': run_id}
                      for run_id, run in (('first', first_events), ('second', second_events)) for event in run]
            path.write_text(''.join(json.dumps(event) + '\n' for event in events), encoding='utf-8')
            self.assertEqual(self.validate(path, first, run_id='first'), [])
            self.assertEqual(self.validate(path, second, run_id='second'), [])
            self.assertTrue(self.validate(path, first))
            self.assertTrue(self.validate(path, first, run_id='absent'))

    def test_missing_search_response_is_detected(self):
        actual, events = self.capture('search_then_answer')
        events = [event for event in events if event['event'] != 'search']
        errors = self.validate(events, actual)
        self.assertTrue(any('search_request without' in error for error in errors), errors)

    def test_incorrect_usage_and_control_flow_are_detected(self):
        actual, events = self.capture('retry_malformed_json')
        broken = deepcopy(events)
        broken[-1]['usage']['input_tokens'] += 1
        self.assertTrue(any('stop.usage' in error for error in self.validate(broken, actual)))
        wrong_output = deepcopy(actual)
        wrong_output['result']['usage']['output_tokens'] += 1
        self.assertTrue(any('pipeline usage' in error for error in self.validate(events, wrong_output)))
        self.assertTrue(self.validate(events, actual, expected_metrics={'no_search': False}))
        self.assertTrue(self.validate(events, actual, expected_metrics={'early_stop': True}))


if __name__ == '__main__':
    unittest.main()
