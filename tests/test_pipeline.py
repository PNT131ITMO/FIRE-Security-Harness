"""Sixteen scripted regression cases and an immutable golden-prompt comparison.

No Model client, credentials, network or embedding weights are needed. Do not
regenerate the golden fixture automatically when a test fails: review the diff.
"""
from collections import deque
from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from src.core.pipeline import verify_atomic_claim
from src.core.types import VerificationError


CLAIM = 'The Example Bridge opened in 1990.'
TRUE = '{"final_answer": "True"}'
FALSE = '{"final_answer": "False"}'
QUERY = '{"search_query": "Example Bridge opening"}'
QUERY2 = '{"search_query": "Example Bridge archive"}'
UNIT_USAGE = {'input_tokens': 10, 'output_tokens': 2}
EVIDENCE = 'The Example Bridge opened in 1990.\n\n# Archive\n| Year | 1990 |'
GOLDEN = Path(__file__).parent / 'golden/pipeline_prompts.json'


def steps(*responses):
    return [(response, dict(UNIT_USAGE)) for response in responses]


CASES = {
    'immediate_true': {'script': steps(TRUE)},
    'immediate_false_normalized': {'script': steps('{"final_answer": false}')},
    'search_then_answer': {'script': steps(QUERY, TRUE), 'search': [EVIDENCE]},
    'two_searches_then_answer': {'script': steps(QUERY, QUERY2, FALSE),
                                'search': [EVIDENCE, 'A second source disagrees.']},
    'retry_malformed_json': {'script': steps('not JSON', TRUE)},
    'retry_ambiguous_actions': {'script': steps(
        '{"final_answer":"True","search_query":"unwanted"}', FALSE)},
    'retry_invalid_verdict': {'script': steps('{"final_answer":"Unknown"}', TRUE)},
    'retry_empty_query': {'script': steps('{"search_query":"  "}', TRUE)},
    'fallback_without_decision_rounds': {'script': steps(FALSE), 'options': {'max_steps': 0}},
    'fallback_after_decision_retries': {'script': steps('broken', 'still broken', TRUE)},
    'fallback_at_step_limit': {'script': steps(QUERY, FALSE), 'search': [EVIDENCE],
                             'options': {'max_steps': 1}},
    'retry_invalid_fallback': {'script': steps('{"search_query":"not allowed"}', TRUE),
                               'options': {'max_steps': 0}},
    'exhausted_fallback_returns_none': {'script': steps('broken', '{"final_answer":"Unknown"}'),
                                       'options': {'max_steps': 0}},
    'early_stop_repeated_query': {'script': steps(QUERY, QUERY, TRUE), 'search': [EVIDENCE]},
    'search_error_preserves_history_and_usage': {'script': steps(QUERY, QUERY2),
        'search': [EVIDENCE, TimeoutError('offline search timeout')]},
    'usage_includes_invalid_and_missing_metadata': {
        'script': [('broken', None), (QUERY, {'input_tokens': 7}),
                   (TRUE, {'output_tokens': 9})], 'search': [EVIDENCE]},
}


class ScriptedModel:
    def __init__(self, script):
        self.script = deque(deepcopy(script))
        self.prompts = []

    def generate(self, prompt):
        self.prompts.append(prompt)
        if not self.script:
            raise AssertionError('Unexpected extra LLM call')
        return self.script.popleft()


def run_case(name, *, search_fn=None, observer=None):
    case = CASES[name]
    model = ScriptedModel(case['script'])
    search_script = deque(case.get('search', []))
    search_calls = []
    similarities = []

    def fake_search(**kwargs):
        search_calls.append(kwargs)
        if not search_script:
            raise AssertionError('Unexpected search')
        value = search_script.popleft()
        if isinstance(value, Exception):
            raise value
        return value

    def exact_similarity(new_sent, sentences, threshold=0.9):
        similarities.append({'new_sent': new_sent, 'sentences': list(sentences),
                             'threshold': threshold})
        return sum(new_sent == sentence for sentence in sentences)

    options = dict(max_steps=5, max_retries=1, tolerance=2, diverse_prompt=False,
                   search_type='tavily', num_searches=3)
    options.update(case.get('options', {}))
    if search_fn is not None:
        options['search_fn'] = search_fn
    if observer is not None:
        options['observer'] = observer
    with patch('src.core.retriever.call_search', side_effect=fake_search), \
            patch('src.core.decision_module.get_sentence_similarity', side_effect=exact_similarity), \
            patch('socket.socket.connect', side_effect=AssertionError('Offline test attempted network')):
        try:
            answer, searches, usage = verify_atomic_claim(CLAIM, model, **options)
            result = {'answer': asdict(answer) if answer else None,
                      'searches': searches, 'usage': usage, 'error': None}
        except VerificationError as error:
            if isinstance(error.__cause__, AssertionError):
                raise error.__cause__
            result = {'answer': None, 'searches': error.searches, 'usage': error.usage,
                      'error': {'type': type(error).__name__, 'message': str(error),
                                'cause_type': type(error.__cause__).__name__}}
    assert not model.script, f'{name}: model script not consumed'
    assert not search_script, f'{name}: search script not consumed'
    return {'prompts': model.prompts, 'search_calls': search_calls,
            'similarity_calls': similarities, 'result': result}


class PipelineTests(unittest.TestCase):
    def test_01_immediate_true(self):
        actual = run_case('immediate_true')
        self.assertEqual(actual['result']['answer']['answer'], 'True')
        self.assertEqual(actual['search_calls'], [])
        self.assertIn('KNOWLEDGE:\nN/A', actual['prompts'][0])

    def test_02_immediate_false_normalized(self):
        self.assertEqual(run_case('immediate_false_normalized')['result']['answer']['answer'], 'False')

    def test_03_search_then_answer(self):
        actual = run_case('search_then_answer')
        self.assertEqual(actual['search_calls'], [{'search_query': 'Example Bridge opening',
                                                  'search_type': 'tavily', 'num_searches': 3}])
        self.assertIn(EVIDENCE, actual['prompts'][1])
        self.assertEqual(actual['result']['searches']['google_searches'][0]['result'], EVIDENCE)

    def test_04_two_searches_then_answer(self):
        actual = run_case('two_searches_then_answer')
        self.assertIn(EVIDENCE + '\nA second source disagrees.', actual['prompts'][-1])
        self.assertEqual(len(actual['result']['searches']['google_searches']), 2)
        self.assertEqual(actual['result']['answer']['answer'], 'False')

    def test_05_retry_malformed_json(self):
        actual = run_case('retry_malformed_json')
        self.assertEqual(actual['prompts'][0], actual['prompts'][1])
        self.assertEqual(actual['result']['usage'], {'input_tokens': 20, 'output_tokens': 4,
                                                   'unreported_calls': 0})

    def test_06_retry_ambiguous_actions(self):
        actual = run_case('retry_ambiguous_actions')
        self.assertEqual(actual['search_calls'], [])
        self.assertEqual(actual['result']['answer']['answer'], 'False')

    def test_07_retry_invalid_verdict(self):
        actual = run_case('retry_invalid_verdict')
        self.assertEqual(len(actual['prompts']), 2)
        self.assertEqual(actual['result']['answer']['answer'], 'True')

    def test_08_retry_empty_query(self):
        actual = run_case('retry_empty_query')
        self.assertEqual(actual['search_calls'], [])
        self.assertEqual(actual['result']['answer']['answer'], 'True')

    def test_09_fallback_without_decision_rounds(self):
        actual = run_case('fallback_without_decision_rounds')
        self.assertIn('Your final answer should be either', actual['prompts'][0])
        self.assertIn('KNOWLEDGE:\n\n\nSTATEMENT:', actual['prompts'][0])
        self.assertEqual(actual['search_calls'], [])

    def test_10_fallback_after_decision_retries(self):
        actual = run_case('fallback_after_decision_retries')
        self.assertEqual(actual['prompts'][0], actual['prompts'][1])
        self.assertNotEqual(actual['prompts'][1], actual['prompts'][2])
        self.assertIn('Your final answer should be either', actual['prompts'][2])
        self.assertEqual(actual['result']['usage']['input_tokens'], 30)

    def test_11_fallback_at_step_limit(self):
        actual = run_case('fallback_at_step_limit')
        self.assertIn('Your final answer should be either', actual['prompts'][-1])
        self.assertIn(EVIDENCE, actual['prompts'][-1])
        self.assertEqual(actual['result']['answer']['answer'], 'False')

    def test_12_retry_invalid_fallback(self):
        actual = run_case('retry_invalid_fallback')
        self.assertEqual(actual['prompts'][0], actual['prompts'][1])
        self.assertEqual(actual['search_calls'], [])
        self.assertEqual(actual['result']['answer']['answer'], 'True')

    def test_13_exhausted_fallback_returns_none(self):
        actual = run_case('exhausted_fallback_returns_none')
        self.assertIsNone(actual['result']['answer'])
        self.assertIsNone(actual['result']['error'])
        self.assertEqual(len(actual['prompts']), 2)
        self.assertEqual(actual['result']['usage']['output_tokens'], 4)

    def test_14_early_stop_repeated_query(self):
        actual = run_case('early_stop_repeated_query')
        self.assertEqual(len(actual['search_calls']), 1)
        self.assertEqual(actual['similarity_calls'][0]['sentences'], ['Example Bridge opening'])
        self.assertIn('Your final answer should be either', actual['prompts'][-1])
        self.assertEqual(actual['result']['usage']['input_tokens'], 30)

    def test_15_search_error_preserves_history_and_usage(self):
        actual = run_case('search_error_preserves_history_and_usage')
        self.assertEqual(actual['result']['error']['cause_type'], 'TimeoutError')
        self.assertEqual(len(actual['search_calls']), 2)
        self.assertEqual(len(actual['result']['searches']['google_searches']), 1)
        self.assertEqual(actual['result']['usage'], {'input_tokens': 20, 'output_tokens': 4,
                                                   'unreported_calls': 0})
        self.assertEqual(len(actual['prompts']), 2)  # No LLM fallback after search exception.

    def test_16_usage_includes_invalid_and_missing_metadata(self):
        actual = run_case('usage_includes_invalid_and_missing_metadata')
        self.assertEqual(actual['result']['usage'], {'input_tokens': 7, 'output_tokens': 9,
                                                   'unreported_calls': 3})
        self.assertEqual(actual['result']['answer']['answer'], 'True')

    def test_golden_prompts_and_results_verbatim(self):
        golden = json.loads(GOLDEN.read_text(encoding='utf-8'))
        self.assertEqual(set(golden['cases']), set(CASES))
        for name in CASES:
            with self.subTest(case=name):
                # Literal string comparison: no strip, whitespace or JSON-output normalization.
                self.assertEqual(run_case(name), golden['cases'][name])


if __name__ == '__main__':
    unittest.main()
