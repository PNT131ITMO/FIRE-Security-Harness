"""Offline request/render contract for hand-written Serper and Tavily fixtures."""
from copy import deepcopy
import json
from pathlib import Path
import unittest
from unittest.mock import patch, MagicMock

from src.core import retriever


FIXTURES = Path(__file__).parent / 'fixtures/search_responses.json'
GOLDEN = Path(__file__).parent / 'golden/retriever_outputs.json'


def load_cases():
    return json.loads(FIXTURES.read_text(encoding='utf-8'))['cases']


def case_id(case):
    return f"{case['provider']}/{case['case']}"


def run_case(case):
    sent = []

    def fake_post(url, headers=None, json=None, timeout=None):
        sent.append({'url': url, 'payload': deepcopy(json), 'timeout': timeout,
                     'header_names': sorted(headers or {})})
        response = MagicMock()
        response.raise_for_status.return_value = None
        response.json.return_value = deepcopy(case['response'])
        return response

    if case['provider'] not in {'serper', 'tavily'}:
        raise ValueError(f"Unsupported fixture provider: {case['provider']}")
    kwargs = ({'serper_api_key': 'test-key'} if case['provider'] == 'serper'
              else {'tavily_api_key': 'test-key'})
    try:
        with patch('src.core.retriever.requests.post', side_effect=fake_post), \
                patch('socket.socket.connect', side_effect=AssertionError('network')), \
                patch('src.utils.shared_config.get_api_key',
                      side_effect=AssertionError('Test must use explicit fake credentials')):
            output = retriever.call_search(case['query'], case['provider'],
                                           case['num_searches'], **kwargs)
    except ValueError as error:
        if 'expected_error' not in case:
            raise
        return {'output': None, 'requests': sent,
                'error': {'type': type(error).__name__, 'message': str(error)}}
    return {'output': output, 'requests': sent}


class RetrieverTests(unittest.TestCase):
    def test_synthetic_cases_match_current_parser_expectations(self):
        cases = load_cases()
        self.assertGreaterEqual(len(cases), 11)
        self.assertEqual(len({case_id(case) for case in cases}), len(cases))
        for case in cases:
            with self.subTest(case=case_id(case)):
                actual = run_case(case)
                self.assertEqual(len(actual['requests']), 1)
                if 'expected_error' in case:
                    self.assertIsNone(actual['output'])
                    self.assertEqual(actual.get('error'), case['expected_error'])
                else:
                    self.assertNotIn('error', actual)
                    self.assertEqual(actual['output'], case['expected_text'])

    def test_golden_requests_and_outputs_verbatim(self):
        golden = json.loads(GOLDEN.read_text(encoding='utf-8'))
        cases = load_cases()
        self.assertEqual(set(golden['cases']), {case_id(case) for case in cases})
        for case in cases:
            with self.subTest(case=case_id(case)):
                actual = run_case(case)
                # Preserve URL, complete payload, timeout, header NAMES and exact
                # rendered text. No whitespace normalization or fixture rewrites.
                self.assertEqual(actual, golden['cases'][case_id(case)])
                self.assertNotIn('test-key', json.dumps(actual))
                for request in actual['requests']:
                    self.assertEqual(set(request), {'url', 'payload', 'timeout', 'header_names'})

    def test_tavily_preserves_markdown_unicode_and_paragraph_breaks(self):
        case = next(case for case in load_cases()
                    if case_id(case) == 'tavily/three_results_markdown')
        output = run_case(case)['output']
        self.assertGreaterEqual(output.count('\n\n'), 2)
        self.assertIn('# Đà Nẵng — synthetic archive', output)
        self.assertIn('| Year | Event |\n| --- | --- |', output)
        self.assertIn('Context — café.\n\n## Notes', output)

    def test_empty_responses_use_no_result_message_for_both_providers(self):
        cases = [case for case in load_cases() if case['case'] == 'empty']
        self.assertEqual({case['provider'] for case in cases}, {'serper', 'tavily'})
        for case in cases:
            with self.subTest(provider=case['provider']):
                self.assertEqual(run_case(case)['output'], retriever.NO_RESULT_MSG)

    def test_serper_joins_segments_with_one_space_without_trimming_snippets(self):
        case = next(case for case in load_cases()
                    if case_id(case) == 'serper/organic_mixed')
        output = run_case(case)['output']
        segments = [
            '  Archive confirms 1990.  ',  # Preserve whitespace inside the source snippet.
            'Year: 1990.',
            'Source: Synthetic archive.',  # Attributes survive even without a snippet.
        ]
        self.assertEqual(output, ' '.join(segments))
        self.assertNotIn('\n', output)
        self.assertNotIn('Ignored beyond num_searches.', output)

    def test_tavily_strips_content_boundaries_but_preserves_internal_whitespace(self):
        case = next(case for case in load_cases()
                    if case_id(case) == 'tavily/whitespace_content')
        output = run_case(case)['output']
        self.assertTrue(output.startswith('Leading and trailing spaces.\n\nFirst line.'))
        self.assertIn('First line.\r\n  Indented line.  \r\nLast line.', output)
        self.assertTrue(output.endswith('Last line.'))
        self.assertEqual(output, case['expected_text'])

    def test_serper_preserves_snippet_boundaries_and_internal_line_endings(self):
        case = next(case for case in load_cases()
                    if case_id(case) == 'serper/whitespace_snippet')
        snippets = [item['snippet'] for item in case['response']['organic']]
        output = run_case(case)['output']
        self.assertEqual(output, ' '.join(snippets))
        self.assertTrue(output.startswith('  Leading'))
        self.assertTrue(output.endswith('  \n'))
        self.assertIn('\r\n  Indented continuation.', output)


if __name__ == '__main__':
    unittest.main()
