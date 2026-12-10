"""Test-first contracts for ROADMAP 1.3.5; no production budget code yet."""
import json
import unittest
from unittest.mock import patch

from src.core import types
from src.core.agent import SYS_PROMT
from src.core.pipeline import _UsageTrackingModel, verify_atomic_claim
from src.core.trace import TraceEmitter
from src.core.types import VerificationError
from tests import test_pipeline
from tests.test_pipeline import CASES, CLAIM, GOLDEN, ScriptedModel, steps
from tests.test_trace import RecordingObserver


RESERVE = 2048


def projection(prompt, reserve=RESERVE):
    # Independent specification oracle: do not call production budget helpers.
    return len(SYS_PROMT.encode('utf-8')) + len(prompt.encode('utf-8')) + 64 + reserve


class UsageTrackingBudgetTests(unittest.TestCase):
    def test_blocked_call_does_not_change_index_usage_or_events(self):
        from src.core.budget import TokenBudget
        prompt = 'A prompt.'
        budget = TokenBudget(projection(prompt), RESERVE, SYS_PROMT)
        model = ScriptedModel([('response', None), ('unused', None)])
        observer = RecordingObserver()
        tracker = _UsageTrackingModel(model, TraceEmitter(observer), budget=budget)
        tracker.generate(prompt)
        original_usage = tracker.usage.copy()
        with self.assertRaises(types.BudgetExhaustedError):
            tracker.generate(prompt)
        self.assertEqual(model.prompts, [prompt])
        self.assertEqual(tracker.call_index, 1)
        self.assertEqual(tracker.usage, original_usage)
        self.assertEqual([e['call_index'] for e in observer.events], [1])
        self.assertEqual(budget.charged_tokens, projection(prompt))
        self.assertEqual(budget.estimated_calls, 1)

    def test_success_and_missing_usage_are_charged_before_observer(self):
        from src.core.budget import TokenBudget
        for usage in ({'input_tokens': 7, 'output_tokens': 3}, None,
                      {'input_tokens': 7}, {'output_tokens': 3}):
            with self.subTest(usage=usage):
                budget = TokenBudget(10**9, RESERVE, SYS_PROMT)
                expected = 10 if usage and len(usage) == 2 else projection('Prompt.')
                observer_error = RuntimeError('observer failed')
                events = []

                def observer(event):
                    events.append(event)
                    self.assertEqual(budget.charged_tokens, expected)
                    raise observer_error

                tracker = _UsageTrackingModel(ScriptedModel([('response', usage)]),
                                              TraceEmitter(observer), budget=budget)
                with self.assertRaises(RuntimeError) as raised:
                    tracker.generate('Prompt.')
                self.assertIs(raised.exception, observer_error)
                self.assertEqual([e['status'] for e in events], ['ok'])
                self.assertEqual(budget.estimated_calls, int(expected != 10))
                self.assertEqual(tracker.usage, {
                    'input_tokens': (usage or {}).get('input_tokens', 0),
                    'output_tokens': (usage or {}).get('output_tokens', 0),
                    'unreported_calls': int(expected != 10),
                })

    def test_model_error_charged_before_error_event(self):
        from src.core.budget import TokenBudget
        from unittest.mock import Mock
        budget = TokenBudget(10**9, RESERVE, SYS_PROMT)
        original = RuntimeError('model failed')
        model = Mock()
        model.generate.side_effect = original
        events = []

        def observer(event):
            self.assertEqual(budget.charged_tokens, projection('Prompt.'))
            events.append(event)

        tracker = _UsageTrackingModel(model, TraceEmitter(observer), budget=budget)
        with self.assertRaises(RuntimeError) as raised:
            tracker.generate('Prompt.')
        self.assertIs(raised.exception, original)
        model.generate.assert_called_once_with('Prompt.')
        self.assertEqual([e['status'] for e in events], ['error'])
        self.assertEqual(budget.estimated_calls, 1)
        self.assertEqual(tracker.usage, dict(input_tokens=0, output_tokens=0, unreported_calls=1))


class BudgetTests(unittest.TestCase):
    def setUp(self):
        for target in ('socket.socket.connect', 'src.core.retriever.requests.post',
                       'src.utils.similarity._get_sbert_model'):
            guard = patch(target, side_effect=AssertionError('Budget tests must remain offline'))
            guard.start()
            self.addCleanup(guard.stop)
        similarity = patch('src.core.decision_module.get_sentence_similarity',
                           side_effect=lambda new, old, threshold=0.9: sum(new == value for value in old))
        similarity.start()
        self.addCleanup(similarity.stop)
        self.golden = json.loads(GOLDEN.read_text(encoding='utf-8'))['cases']

    def budget_error(self):
        error = getattr(types, 'BudgetExhaustedError', None)
        self.assertIsNotNone(error, 'types.BudgetExhaustedError must be implemented')
        self.assertTrue(issubclass(error, VerificationError))
        return error

    def model(self, script):
        model = ScriptedModel(script)
        model.max_tokens = RESERVE
        return model

    def stop(self, observer):
        stops = [event for event in observer.events if event['event'] == 'stop']
        self.assertEqual(len(stops), 1)
        self.assertIs(stops[0], observer.events[-1])
        return stops[0]

    def assert_golden_with_budget(self, budget):
        self.assertEqual(set(CASES), set(self.golden))
        for name in CASES:
            with self.subTest(case=name):
                observer = RecordingObserver()

                def verify(*args, **kwargs):
                    args[1].max_tokens = RESERVE
                    return verify_atomic_claim(*args, **kwargs, token_budget=budget)

                with patch('tests.test_pipeline.verify_atomic_claim', side_effect=verify):
                    actual = test_pipeline.run_case(name, observer=observer)
                self.assertEqual(actual, self.golden[name])
                stop = self.stop(observer)
                if budget is None:
                    self.assertIsNone(stop['budget'])
                else:
                    self.assertEqual(stop['budget']['limit'], budget)
                    self.assertLessEqual(stop['budget']['charged_tokens'], budget)

    def test_no_budget_is_unchanged(self):
        self.assert_golden_with_budget(None)

    def test_large_budget_is_unchanged(self):
        self.assert_golden_with_budget(10**9)

    def test_input_upper_bound_is_bytes(self):
        from src.core.budget import input_upper_bound
        system, prompt = 'Hệ thống — kiểm chứng', 'Tiếng Việt: Đà Nẵng 🧪🙂'
        expected = len(system.encode('utf-8')) + len(prompt.encode('utf-8')) + 64
        self.assertEqual(input_upper_bound(system, prompt), expected)
        self.assertGreater(expected, len(system) + len(prompt) + 64)
        self.assertEqual(input_upper_bound('', ''), 64)
        self.assertEqual(input_upper_bound('', prompt), len(prompt.encode('utf-8')) + 64)

    def test_blocks_before_call(self):
        error_type = self.budget_error()
        model = self.model(steps('{"final_answer":"True"}'))
        observer = RecordingObserver()
        expected_projection = projection(self.golden['immediate_true']['prompts'][0])
        with self.assertRaises(error_type) as raised:
            verify_atomic_claim(CLAIM, model, token_budget=expected_projection - 1, observer=observer)
        self.assertEqual(model.prompts, [])
        self.assertFalse(any(event['event'] == 'llm_call' for event in observer.events))
        stop = self.stop(observer)
        self.assertEqual(stop['reason'], 'budget_exhausted')
        self.assertEqual(stop['budget']['charged_tokens'], 0)
        self.assertEqual(stop['budget']['blocked_call_projection'], expected_projection)
        self.assertEqual(raised.exception.searches, {'google_searches': []})
        self.assertEqual(raised.exception.usage, dict(input_tokens=0, output_tokens=0, unreported_calls=0))

    def test_blocks_mid_run(self):
        error_type = self.budget_error()
        golden = self.golden['two_searches_then_answer']
        prompts = golden['prompts']
        limit = 24 + projection(prompts[2]) - 1
        self.assertLessEqual(projection(prompts[0]), limit)
        self.assertLessEqual(12 + projection(prompts[1]), limit)
        model = self.model(CASES['two_searches_then_answer']['script'])
        observer = RecordingObserver()
        with patch('src.core.retriever.call_search', side_effect=CASES['two_searches_then_answer']['search']) as search:
            with self.assertRaises(error_type) as raised:
                verify_atomic_claim(CLAIM, model, token_budget=limit, observer=observer)
        self.assertEqual(model.prompts, prompts[:2])
        self.assertEqual(search.call_count, 2)
        self.assertEqual(raised.exception.searches, golden['result']['searches'])
        self.assertEqual(raised.exception.usage, dict(input_tokens=20, output_tokens=4, unreported_calls=0))
        calls = [event for event in observer.events if event['event'] == 'llm_call']
        self.assertEqual([event['call_index'] for event in calls], [1, 2])
        stop = self.stop(observer)
        self.assertEqual(stop['budget']['charged_tokens'], 24)
        self.assertEqual(stop['budget']['blocked_call_projection'], projection(prompts[2]))
        self.assertEqual(stop['num_agent_searches'], 2)

    def test_never_exceeds_limit(self):
        error_type = self.budget_error()
        first = projection(self.golden['immediate_true']['prompts'][0])
        for limit in (1, first - 1, first, first + 11, first + 12, 2 * first, 10**9):
            for missing_usage in (False, True):
                with self.subTest(limit=limit, missing_usage=missing_usage):
                    script = steps('broken', 'broken', 'broken', '{"final_answer":"True"}')
                    if missing_usage:
                        script = [(response, None) for response, _ in script]
                    model, observer = self.model(script), RecordingObserver()
                    try:
                        verify_atomic_claim(CLAIM, model, max_steps=1, max_retries=2,
                                            token_budget=limit, observer=observer)
                    except error_type:
                        pass
                    stop = self.stop(observer)
                    self.assertLessEqual(stop['budget']['charged_tokens'], limit)
                    self.assertGreaterEqual(stop['budget']['charged_tokens'], 0)
                    calls = [e for e in observer.events if e['event'] == 'llm_call']
                    expected = sum(projection(e['prompt']) if missing_usage else 12 for e in calls)
                    self.assertEqual(stop['budget']['charged_tokens'], expected)
                    if limit == first:
                        self.assertEqual(len(calls), 1)  # Equality permits the first call.

    def test_missing_usage_charges_projection(self):
        for reported in (None, {}, {'input_tokens': 7}, {'output_tokens': 9}):
            with self.subTest(usage=reported):
                model = self.model([('{"final_answer":"True"}', reported)])
                observer = RecordingObserver()
                _, _, usage = verify_atomic_claim(CLAIM, model, token_budget=10**9, observer=observer)
                stop = self.stop(observer)
                self.assertEqual(stop['budget']['charged_tokens'], projection(model.prompts[0]))
                self.assertEqual(stop['budget']['estimated_calls'], 1)
                self.assertEqual(usage, dict(input_tokens=(reported or {}).get('input_tokens', 0),
                                             output_tokens=(reported or {}).get('output_tokens', 0),
                                             unreported_calls=1))

    def test_provider_overrun_is_flagged(self):
        reported = {'input_tokens': 5000, 'output_tokens': 99999}
        actual = sum(reported.values())
        first_projection = projection(self.golden['immediate_true']['prompts'][0])
        limit = 6000
        self.assertLessEqual(first_projection, limit)
        for response in ('broken', '{"final_answer":"True"}'):
            with self.subTest(response=response):
                model = self.model([(response, reported), ('{"final_answer":"False"}', None)])
                observer = RecordingObserver()
                if response == 'broken':
                    with self.assertRaises(self.budget_error()) as raised:
                        verify_atomic_claim(CLAIM, model, token_budget=limit, observer=observer)
                    self.assertEqual(raised.exception.usage, {**reported, 'unreported_calls': 0})
                    self.assertEqual(raised.exception.searches, {'google_searches': []})
                    self.assertEqual(self.stop(observer)['reason'], 'budget_exhausted')
                else:
                    answer, _, usage = verify_atomic_claim(CLAIM, model, token_budget=limit, observer=observer)
                    self.assertEqual(answer.answer, 'True')
                    self.assertEqual(usage, {**reported, 'unreported_calls': 0})
                    self.assertEqual(self.stop(observer)['reason'], 'answer')
                self.assertEqual(len(model.prompts), 1)
                calls = [e for e in observer.events if e['event'] == 'llm_call']
                self.assertEqual([e['call_index'] for e in calls], [1])
                self.assertEqual(calls[0]['usage'], reported)
                summary = self.stop(observer)['budget']
                self.assertEqual(summary['charged_tokens'], actual)
                self.assertGreater(summary['charged_tokens'], limit)
                self.assertEqual(summary['projection_overruns'], 1)
                self.assertEqual(summary['overrun_tokens'], actual - first_projection)
                self.assertEqual(summary['estimated_calls'], 0)
                self.assertEqual(summary['blocked_call_projection'],
                                 first_projection if response == 'broken' else None)

    def test_model_error_charges_projection(self):
        original = RuntimeError('model failed')
        model = self.model([])

        def fail(prompt):
            model.prompts.append(prompt)
            raise original

        model.generate = fail
        observer = RecordingObserver()
        with self.assertRaises(VerificationError) as raised:
            verify_atomic_claim(CLAIM, model, token_budget=10**9, observer=observer)
        self.assertIs(raised.exception.__cause__, original)
        stop = self.stop(observer)
        self.assertEqual(stop['reason'], 'error')
        self.assertEqual(stop['budget']['charged_tokens'], projection(model.prompts[0]))
        self.assertEqual(stop['budget']['estimated_calls'], 1)
        self.assertEqual(raised.exception.usage, dict(input_tokens=0, output_tokens=0, unreported_calls=1))

    def test_no_final_prompt_after_exhaustion(self):
        error_type = self.budget_error()
        prompt = self.golden['retry_malformed_json']['prompts'][0]
        model = self.model(steps('broken', '{"final_answer":"True"}'))
        observer = RecordingObserver()
        with self.assertRaises(error_type):
            verify_atomic_claim(CLAIM, model, max_retries=1, token_budget=projection(prompt), observer=observer)
        self.assertEqual(model.prompts, [prompt])
        calls = [e for e in observer.events if e['event'] == 'llm_call']
        self.assertEqual([e['stage'] for e in calls], ['decision'])
        self.assertEqual(self.stop(observer)['reason'], 'budget_exhausted')

    def test_reserve_from_model_or_param(self):
        for explicit, expected in ((None, RESERVE), (RESERVE + 100, RESERVE + 100)):
            with self.subTest(reserve=explicit):
                model, observer = self.model(steps('{"final_answer":"True"}')), RecordingObserver()
                verify_atomic_claim(CLAIM, model, token_budget=10**9,
                                    token_budget_output_reserve=explicit, observer=observer)
                self.assertEqual(self.stop(observer)['budget']['output_reserve'], expected)
                self.assertEqual(observer.events[0]['event'], 'run_start')
                self.assertEqual(observer.events[0]['params']['token_budget'], 10**9)
                self.assertEqual(observer.events[0]['params']['token_budget_output_reserve'], expected)
        model, observer = ScriptedModel(steps('{"final_answer":"True"}')), RecordingObserver()
        with self.assertRaises(ValueError):
            verify_atomic_claim(CLAIM, model, token_budget=10**9, observer=observer)
        self.assertEqual(model.prompts, [])
        self.assertEqual(observer.events, [])
        # An explicit reserve also supports scripted models without max_tokens.
        verify_atomic_claim(CLAIM, model, token_budget=10**9,
                            token_budget_output_reserve=RESERVE, observer=observer)
        self.assertEqual(self.stop(observer)['budget']['output_reserve'], RESERVE)

    def test_invalid_budget_values(self):
        for value in (0, -1, True, 1.5):
            for parameter in ('token_budget', 'token_budget_output_reserve'):
                with self.subTest(parameter=parameter, value=value):
                    model, observer = self.model(steps('{"final_answer":"True"}')), RecordingObserver()
                    options = {'token_budget': 10**9, parameter: value}
                    with self.assertRaises(ValueError):
                        verify_atomic_claim(CLAIM, model, observer=observer, **options)
                    self.assertEqual(model.prompts, [])
                    self.assertEqual(observer.events, [])

    def test_exception_is_verification_error(self):
        error_type = self.budget_error()
        observer = RecordingObserver()
        with self.assertRaises(error_type) as raised:
            verify_atomic_claim(CLAIM, self.model(steps('{"final_answer":"True"}')),
                                token_budget=1, observer=observer)
        self.assertIsInstance(raised.exception, VerificationError)
        stop = self.stop(observer)
        self.assertEqual(stop['reason'], 'budget_exhausted')
        self.assertIsNone(stop['verdict'])
        self.assertIsNone(stop['error_type'])
        self.assertIsNone(stop['fallback_reason'])

    def test_retry_derivation_from_trace(self):
        observer = RecordingObserver()
        # Run through the explicit no-budget API as well as deriving retries.
        def verify(*args, **kwargs):
            return verify_atomic_claim(*args, **kwargs, token_budget=None)

        with patch('tests.test_pipeline.verify_atomic_claim', side_effect=verify):
            actual = test_pipeline.run_case('retry_malformed_json', observer=observer)
        self.assertEqual(actual, self.golden['retry_malformed_json'])
        calls = [e for e in observer.events if e['event'] == 'llm_call']
        retries = [e for e in calls if e['attempt'] > 1]
        self.assertEqual(len(retries), 1)
        self.assertEqual([(e['stage'], e['step'], e['attempt']) for e in calls],
                         [('decision', 1, 1), ('decision', 1, 2)])
        self.assertEqual(calls[0]['prompt_sha256'], calls[1]['prompt_sha256'])


if __name__ == '__main__':
    unittest.main()
