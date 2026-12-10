"""Test-first event contracts for docs/trace_schema.md, version 2.

Tracker and pipeline integration tests are offline. Golden files are read-only.
"""
import hashlib
import json
import unittest
from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import Mock, patch

from src.core import decision_module, verifier
from src.core.documents import EvidenceDocument
from src.core.pipeline import _UsageTrackingModel, verify_atomic_claim
from src.core.trace import TraceEmitter
from src.core.types import GoogleSearchResult, VerificationError
from tests.test_pipeline import CASES, CLAIM, GOLDEN, ScriptedModel, run_case, steps


def sha256(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


class RecordingObserver:
    def __init__(self):
        self.events = []

    def __call__(self, event):
        self.events.append(event)


class ObserverFailure(RuntimeError):
    pass


class UsageTrackingTraceTests(unittest.TestCase):
    def test_success_emits_context_hash_latency_and_counts_usage(self):
        observer = RecordingObserver()
        model = ScriptedModel(steps('{"final_answer":"True"}', '{"final_answer":"False"}'))
        tracker = _UsageTrackingModel(model, TraceEmitter(observer))
        tracker.context = {'stage': 'decision', 'step': 2, 'attempt': 3}
        clock = SimpleNamespace(perf_counter=Mock(side_effect=[10.0, 10.25, 20.0, 20.75]))
        with patch('src.core.pipeline.time', clock):
            response, usage = tracker.generate('First prompt.')
            tracker.context = {'stage': 'final', 'step': None, 'attempt': 1}
            tracker.generate('Final prompt.')
        self.assertEqual(response, '{"final_answer":"True"}')
        self.assertEqual(usage, {'input_tokens': 10, 'output_tokens': 2})
        self.assertEqual([e['call_index'] for e in observer.events], [1, 2])
        self.assertEqual([e['latency_s'] for e in observer.events], [0.25, 0.75])
        self.assertEqual([(e['stage'], e['step'], e['attempt']) for e in observer.events],
                         [('decision', 2, 3), ('final', None, 1)])
        for event, prompt in zip(observer.events, model.prompts):
            self.assertEqual(event['event'], 'llm_call')
            self.assertEqual(event['status'], 'ok')
            self.assertIsNone(event['error_type'])
            self.assertEqual(event['prompt'], prompt)
            self.assertEqual(event['prompt_sha256'], sha256(prompt))
            json.dumps(event)
        self.assertEqual(tracker.usage, {'input_tokens': 20, 'output_tokens': 4, 'unreported_calls': 0})

    def test_model_error_emits_before_reraising_and_does_not_add_tokens(self):
        error = RuntimeError('model failed')
        observer = RecordingObserver()
        model = Mock()
        model.generate.side_effect = error
        tracker = _UsageTrackingModel(model, TraceEmitter(observer))
        tracker.context = {'stage': 'final', 'step': None, 'attempt': 2}
        with patch('src.core.pipeline.time', SimpleNamespace(perf_counter=Mock(side_effect=[10.0, 10.5]))):
            with self.assertRaises(RuntimeError) as raised:
                tracker.generate('Error prompt.')
        self.assertIs(raised.exception, error)
        self.assertEqual(len(observer.events), 1)
        event = observer.events[0]
        self.assertEqual((event['status'], event['error_type']), ('error', 'RuntimeError'))
        self.assertEqual((event['stage'], event['step'], event['attempt']), ('final', None, 2))
        self.assertEqual(event['latency_s'], 0.5)
        self.assertIsNone(event['response'])
        self.assertIsNone(event['usage'])
        self.assertEqual(tracker.usage, {'input_tokens': 0, 'output_tokens': 0, 'unreported_calls': 1})

    def test_missing_usage_is_recorded_without_inventing_token_counts(self):
        for reported in (None, {}, {'input_tokens': 7}, {'output_tokens': 9}):
            with self.subTest(reported=reported):
                observer = RecordingObserver()
                tracker = _UsageTrackingModel(ScriptedModel([('response', reported)]), TraceEmitter(observer))
                tracker.generate('Prompt.')
                self.assertEqual(observer.events[0]['usage'], reported)
                self.assertEqual(observer.events[0]['status'], 'ok')
                self.assertEqual(tracker.usage, {
                    'input_tokens': (reported or {}).get('input_tokens', 0),
                    'output_tokens': (reported or {}).get('output_tokens', 0), 'unreported_calls': 1})

    def test_observer_failure_after_success_is_not_a_model_error(self):
        error = ObserverFailure('cannot write event')
        observer = RecordingObserver()

        def broken(event):
            observer(event)
            raise error

        tracker = _UsageTrackingModel(ScriptedModel(steps('response')), TraceEmitter(broken))
        with self.assertRaises(ObserverFailure) as raised:
            tracker.generate('Prompt.')
        self.assertIs(raised.exception, error)
        self.assertEqual([event['status'] for event in observer.events], ['ok'])
        self.assertEqual(tracker.usage, {'input_tokens': 10, 'output_tokens': 2, 'unreported_calls': 0})

    def test_pipeline_sets_context_per_attempt_and_final_stage(self):
        contexts = []

        class RecordingTracker(_UsageTrackingModel):
            def generate(self, prompt):
                contexts.append(dict(self.context))
                return super().generate(prompt)

        model = ScriptedModel(steps('invalid', '{"search_query":"one"}', '{"final_answer":"True"}'))
        with patch('src.core.pipeline._UsageTrackingModel', RecordingTracker), \
                patch('socket.socket.connect', side_effect=AssertionError('network')):
            verify_atomic_claim(CLAIM, model, max_steps=1,
                                search_fn=lambda query, **kwargs: GoogleSearchResult(query, 'Evidence.'))
        self.assertEqual(contexts, [
            {'stage': 'decision', 'step': 1, 'attempt': 1},
            {'stage': 'decision', 'step': 1, 'attempt': 2},
            {'stage': 'final', 'step': None, 'attempt': 1},
        ])


class DecisionAndSearchTraceTests(unittest.TestCase):
    def setUp(self):
        for target in ('socket.socket.connect', 'src.core.retriever.requests.post',
                       'src.utils.similarity._get_sbert_model'):
            guard = patch(target, side_effect=AssertionError('Offline trace test'))
            self.addCleanup(guard.stop)
            guard.start()

    def tracked(self, response, stage='decision'):
        observer = RecordingObserver()
        trace = TraceEmitter(observer)
        tracker = _UsageTrackingModel(ScriptedModel(steps(response)), trace)
        tracker.context = {'stage': stage, 'step': 1 if stage == 'decision' else None, 'attempt': 1}
        return tracker, trace, observer

    def test_decision_invalid_reasons_preserve_returns(self):
        for response, reason in [('bad JSON', 'no_json'), ('{}', 'not_exactly_one_action'),
                ('{"final_answer":"True","search_query":"one"}', 'not_exactly_one_action'),
                ('{"final_answer":"unknown"}', 'invalid_final_answer'),
                ('{"search_query":" "}', 'invalid_search_query')]:
            with self.subTest(reason=reason, response=response):
                tracker, trace, observer = self.tracked(response)
                answer, usage = decision_module.final_answer_or_next_search(CLAIM, [], tracker, trace=trace)
                self.assertIsNone(answer)
                self.assertEqual(usage, {'input_tokens': 10, 'output_tokens': 2})
                self.assertEqual([e['event'] for e in observer.events], ['llm_call', 'decision'])
                decision = observer.events[-1]
                self.assertEqual((decision['stage'], decision['outcome'], decision['reason']),
                                 ('decision', 'invalid', reason))
                self.assertIsNone(decision['query'])
                self.assertIsNone(decision['verdict'])

    def test_final_reasons_preserve_empty_object_semantics(self):
        for response, reason in [('bad JSON', 'no_json'), ('{}', 'no_json'),
                ('{"search_query":"one","final_answer":"True"}', 'search_query_in_final'),
                ('{"final_answer":"unknown"}', 'invalid_final_answer'),
                ('{"final_answer":true}', None)]:
            with self.subTest(response=response):
                tracker, trace, observer = self.tracked(response, 'final')
                answer, usage = verifier.must_get_final_answer(CLAIM, [], tracker, trace=trace)
                decision = observer.events[-1]
                self.assertEqual(decision['stage'], 'final')
                self.assertEqual(decision['reason'], reason)
                self.assertEqual(decision['outcome'], 'invalid' if reason else 'final_answer')
                self.assertEqual(decision['verdict'], None if reason else 'True')
                self.assertIsNone(decision['query'])
                self.assertEqual(answer is None, reason is not None)
                self.assertEqual(usage, {'input_tokens': 10, 'output_tokens': 2})

    def test_successful_search_is_summarized_after_request(self):
        documents = [EvidenceDocument('  Đà Nẵng\r\nEvidence.  ', provider='tavily', rank=3)]
        result = GoogleSearchResult('one', 'Custom rendered evidence.', documents=documents)
        tracker, trace, observer = self.tracked('{"search_query":" one "}')
        callback = Mock(return_value=result)
        actual, _ = decision_module.final_answer_or_next_search(
            CLAIM, [], tracker, trace=trace, search_fn=callback, search_type='tavily')
        self.assertIs(actual, result)
        callback.assert_called_once_with('one', search_type='tavily', num_searches=3, retrieval_index=1)
        self.assertEqual([e['event'] for e in observer.events], ['llm_call', 'decision', 'search'])
        self.assertEqual(observer.events[1]['outcome'], 'search_request')
        self.assertEqual(observer.events[1]['query'], 'one')
        search = observer.events[2]
        self.assertEqual(search['status'], 'ok')
        self.assertEqual(search['result_sha256'], sha256(result.result))
        self.assertEqual(search['result_chars'], len(result.result))
        self.assertGreaterEqual(search['latency_s'], 0)
        self.assertEqual(search['documents'][0]['doc_id'], documents[0].doc_id)
        self.assertEqual(search['documents'][0]['text_sha256'], sha256(documents[0].text))
        self.assertEqual(search['documents'][0]['text_chars'], len(documents[0].text))
        self.assertNotIn('text', search['documents'][0])
        self.assertNotIn('result', search)
        json.dumps(search)

    def test_both_early_stop_reasons_emit_without_executing_search(self):
        scenarios = [([GoogleSearchResult('old', 'Evidence.')], [1], 'repeated_query'),
                     ([GoogleSearchResult('old', 'Same.'), GoogleSearchResult('older', 'Same.')],
                      [0, 1], 'repeated_evidence')]
        for history, similarities, reason in scenarios:
            with self.subTest(reason=reason):
                tracker, trace, observer = self.tracked('{"search_query":"one"}')
                callback = Mock(side_effect=AssertionError('Early stop must not search'))
                with patch('src.core.decision_module.get_sentence_similarity', side_effect=similarities):
                    result, _ = decision_module.final_answer_or_next_search(
                        CLAIM, history, tracker, tolerance=2, trace=trace, search_fn=callback)
                self.assertEqual(result, '_Early_Stop')
                callback.assert_not_called()
                self.assertEqual([e['event'] for e in observer.events], ['llm_call', 'decision'])
                self.assertEqual(observer.events[-1]['outcome'], 'early_stop')
                self.assertEqual(observer.events[-1]['reason'], reason)
                self.assertEqual(observer.events[-1]['query'], 'one')

    def test_search_errors_include_callback_contract_violations(self):
        callbacks = [(Mock(side_effect=TimeoutError('offline')), TimeoutError),
                     (Mock(return_value='text'), TypeError),
                     (Mock(return_value=GoogleSearchResult('one', None)), TypeError),
                     (Mock(return_value=GoogleSearchResult('one', 'r', origin='seeded')), ValueError),
                     (Mock(return_value=GoogleSearchResult('captured', 'r')), ValueError)]
        for callback, error_type in callbacks:
            with self.subTest(error_type=error_type):
                tracker, trace, observer = self.tracked('{"search_query":"one"}')
                with self.assertRaises(error_type):
                    decision_module.final_answer_or_next_search(
                        CLAIM, [], tracker, trace=trace, search_fn=callback)
                self.assertEqual([e['event'] for e in observer.events], ['llm_call', 'decision', 'search'])
                event = observer.events[-1]
                self.assertEqual(event['status'], 'error')
                self.assertEqual(event['error_type'], error_type.__name__)
                self.assertEqual(event['query'], 'one')
                self.assertIsNone(event['result_sha256'])
                self.assertIsNone(event['documents'])
                self.assertEqual(tracker.usage['unreported_calls'], 0)

    def test_observer_failure_after_search_success_does_not_emit_search_error(self):
        events = []
        failure = ObserverFailure('search observer failed')

        def observer(event):
            events.append(event)
            if event['event'] == 'search':
                raise failure

        trace = TraceEmitter(observer)
        tracker = _UsageTrackingModel(ScriptedModel(steps('{"search_query":"one"}')), trace)
        with self.assertRaises(ObserverFailure) as raised:
            decision_module.final_answer_or_next_search(CLAIM, [], tracker, trace=trace,
                search_fn=Mock(return_value=GoogleSearchResult('one', 'Evidence.')))
        self.assertIs(raised.exception, failure)
        self.assertEqual([e['status'] for e in events if e['event'] == 'search'], ['ok'])

    def test_decisions_link_to_latest_model_call(self):
        observer = RecordingObserver()
        trace = TraceEmitter(observer)
        tracker = _UsageTrackingModel(ScriptedModel(steps('bad JSON', '{"final_answer":"True"}')), trace)
        for attempt in (1, 2):
            tracker.context = {'stage': 'decision', 'step': 1, 'attempt': attempt}
            decision_module.final_answer_or_next_search(CLAIM, [], tracker, trace=trace)
        self.assertEqual([e['call_index'] for e in observer.events], [1, 1, 2, 2])
        self.assertEqual([e['event'] for e in observer.events],
                         ['llm_call', 'decision', 'llm_call', 'decision'])


class TraceTests(unittest.TestCase):
    def test_invalid_observer_rejected_before_model_or_search(self):
        model = Mock()
        search = Mock()
        with self.assertRaisesRegex(TypeError, 'observer must be None or callable'):
            verify_atomic_claim(CLAIM, model, search_fn=search, observer=123)
        model.generate.assert_not_called()
        search.assert_not_called()

    def test_run_start_parameters_and_utc(self):
        for callback, expected_name in [(None, 'legacy_search_fn'), (Mock(), 'Mock')]:
            with self.subTest(search_fn=expected_name):
                observer = RecordingObserver()
                verify_atomic_claim(CLAIM, ScriptedModel(steps('{"final_answer":"True"}')),
                                    max_steps=2, max_retries=3, tolerance=4, diverse_prompt=True,
                                    num_searches=5, search_type='tavily', search_fn=callback,
                                    observer=observer)
                event = observer.events[0]
                self.assertEqual(event['claim'], CLAIM)
                self.assertEqual(event['params'], dict(max_steps=2, max_retries=3, tolerance=4,
                                                     diverse_prompt=True, num_searches=5,
                                                     token_budget=None, token_budget_output_reserve=None))
                self.assertEqual((event['search_type'], event['search_fn'], event['num_seeds']),
                                 ('tavily', expected_name, 0))
                self.assertEqual(datetime.fromisoformat(event['started_at']).utcoffset(), timedelta(0))

    def test_seed_event_hashes_and_document_summary(self):
        observer = RecordingObserver()
        doc = EvidenceDocument(text=' Seed evidence.\n', provider='tavily', rank=2)
        seed = GoogleSearchResult('', 'Rendered seed.\n', documents=[doc])
        verify_atomic_claim(CLAIM, ScriptedModel(steps('{"final_answer":"True"}')),
                            initial_searches=[seed], observer=observer)
        event = observer.events[1]
        self.assertEqual((event['event'], event['origin'], event['query']), ('search', 'seeded', ''))
        self.assertEqual(event['result_sha256'], sha256(seed.result))
        self.assertEqual(event['result_chars'], len(seed.result))
        self.assertEqual(event['documents'][0]['doc_id'], doc.doc_id)
        self.assertEqual(event['documents'][0]['text_sha256'], sha256(doc.text))
        self.assertEqual(event['documents'][0]['text_chars'], len(doc.text))
        self.assertNotIn('text', event['documents'][0])

    def test_stop_observer_error_preserves_original_cause(self):
        for stage in ('decision', 'final', 'search'):
            with self.subTest(stage=stage):
                original = RuntimeError('original failure')
                seen = []

                def observer(event):
                    seen.append(event)
                    if event['event'] == 'stop':
                        raise ObserverFailure('cannot write stop')

                model = Mock()
                options = {}
                if stage == 'search':
                    model = ScriptedModel(steps('{"search_query":"one"}'))
                    options['search_fn'] = Mock(side_effect=original)
                else:
                    model.generate.side_effect = original
                    if stage == 'final':
                        options['max_steps'] = 0
                with self.assertLogs('src.core.pipeline', level='ERROR'), \
                        self.assertRaises(VerificationError) as raised:
                    verify_atomic_claim(CLAIM, model, observer=observer, **options)
                self.assertIs(raised.exception.__cause__, original)
                stop = self.stop(seen)
                self.assertEqual((stop['reason'], stop['error_type']), ('error', 'RuntimeError'))
                self.assertEqual(stop['fallback_reason'], 'no_steps' if stage == 'final' else None)

    def setUp(self):
        for target in ('socket.socket.connect', 'src.core.retriever.requests.post',
                       'src.utils.similarity._get_sbert_model'):
            guard = patch(target, side_effect=AssertionError('Trace tests must remain offline'))
            self.addCleanup(guard.stop)
            guard.start()
        similarity = patch('src.core.decision_module.get_sentence_similarity',
                           side_effect=lambda new, old, threshold=0.9: sum(new == value for value in old))
        self.addCleanup(similarity.stop)
        similarity.start()

    def capture_case(self, name):
        observer = RecordingObserver()
        actual = run_case(name, observer=observer)
        return actual, observer.events

    def stop(self, events):
        stops = [event for event in events if event['event'] == 'stop']
        self.assertEqual(len(stops), 1)
        self.assertIs(stops[0], events[-1])
        return stops[0]

    def test_observer_does_not_change_golden(self):
        golden = json.loads(GOLDEN.read_text(encoding='utf-8'))['cases']
        self.assertEqual(set(golden), set(CASES))
        for name in CASES:
            with self.subTest(case=name):
                actual, _ = self.capture_case(name)
                self.assertEqual(actual, golden[name])

    def test_reconstruct_from_trace(self):
        for name in CASES:
            with self.subTest(case=name):
                actual, events = self.capture_case(name)
                stop = self.stop(events)
                # Reconstruction uses events only; compare afterwards with the actual run.
                searches = [e for e in events if e['event'] == 'search' and e['origin'] == 'search']
                completed = [e for e in searches if e['status'] == 'ok']
                calls = [e for e in events if e['event'] == 'llm_call']
                totals = {'input_tokens': 0, 'output_tokens': 0, 'unreported_calls': 0}
                for call in calls:
                    usage = call['usage'] or {}
                    if call['status'] == 'ok':
                        for key in ('input_tokens', 'output_tokens'):
                            totals[key] += usage.get(key) or 0
                        totals['unreported_calls'] += any(usage.get(key) is None
                                                         for key in ('input_tokens', 'output_tokens'))
                    else:
                        totals['unreported_calls'] += 1
                early = any(e['event'] == 'decision' and e['outcome'] == 'early_stop' for e in events)
                real = actual['result']
                self.assertEqual(stop['verdict'], real['answer']['answer'] if real['answer'] else None)
                self.assertEqual(len(completed), len(real['searches']['google_searches']))
                self.assertEqual(stop['num_agent_searches'], len(completed))
                self.assertEqual(stop['num_seeds'], 0)
                self.assertEqual(not searches, not actual['search_calls'])
                self.assertEqual(early, name == 'early_stop_repeated_query')
                self.assertEqual(totals, real['usage'])
                self.assertEqual(stop['usage'], totals)

    def test_envelope(self):
        for name in CASES:
            with self.subTest(case=name):
                _, events = self.capture_case(name)
                self.assertTrue(events)
                self.assertEqual([e['seq'] for e in events], list(range(len(events))))
                self.assertEqual(events[0]['event'], 'run_start')
                self.assertEqual(sum(e['event'] == 'run_start' for e in events), 1)
                self.stop(events)
                times = []
                for event in events:
                    self.assertIs(type(event['seq']), int)
                    self.assertIs(type(event['schema_version']), int)
                    self.assertEqual(event['schema_version'], 2)
                    self.assertIsInstance(event['t'], float)
                    self.assertGreaterEqual(event['t'], 0)
                    self.assertIn(event['event'], {'run_start', 'llm_call', 'decision', 'search', 'stop'})
                    json.dumps(event, ensure_ascii=False, allow_nan=False)
                    times.append(event['t'])
                self.assertTrue(all(a <= b for a, b in zip(times, times[1:])))
                calls = [e for e in events if e['event'] == 'llm_call']
                self.assertEqual([e['call_index'] for e in calls], list(range(1, len(calls) + 1)))
                for event in (e for e in events if e['event'] == 'decision'):
                    previous = [e for e in calls if e['call_index'] == event['call_index']]
                    self.assertEqual(len(previous), 1)
                    self.assertLess(previous[0]['seq'], event['seq'])
                    self.assertEqual(previous[0]['status'], 'ok')
                    self.assertEqual(previous[0]['stage'], event['stage'])

    def test_invalid_reasons(self):
        reasons = {'retry_malformed_json': 'no_json',
                   'retry_ambiguous_actions': 'not_exactly_one_action',
                   'retry_invalid_verdict': 'invalid_final_answer',
                   'retry_empty_query': 'invalid_search_query'}
        for name, reason in reasons.items():
            with self.subTest(case=name):
                _, events = self.capture_case(name)
                invalid = [e for e in events if e['event'] == 'decision' and e['outcome'] == 'invalid']
                self.assertEqual(len(invalid), 1)
                self.assertEqual(invalid[0]['stage'], 'decision')
                self.assertEqual(invalid[0]['reason'], reason)
                self.assertIsNone(invalid[0]['verdict'])
                self.assertIsNone(invalid[0]['query'])

    def test_early_stop_reason(self):
        expectations = {
            'immediate_true': ('answer', None),
            'fallback_at_step_limit': ('fallback_answer', 'max_steps'),
            'fallback_after_decision_retries': ('fallback_answer', 'decision_retries_exhausted'),
            'exhausted_fallback_returns_none': ('no_verdict', 'no_steps'),
            'search_error_preserves_history_and_usage': ('error', None),
            'early_stop_repeated_query': ('fallback_answer', 'early_stop'),
        }
        for name, expected in expectations.items():
            with self.subTest(case=name):
                _, events = self.capture_case(name)
                stop = self.stop(events)
                self.assertEqual((stop['reason'], stop['fallback_reason']), expected)
                if name == 'early_stop_repeated_query':
                    decisions = [e for e in events if e['event'] == 'decision' and e['outcome'] == 'early_stop']
                    self.assertEqual(len(decisions), 1)
                    self.assertEqual(decisions[0]['reason'], 'repeated_query')
                    # The repeated request is stopped before executing a second search.
                    self.assertEqual(sum(e['event'] == 'search' for e in events), 1)

    def test_search_error_event(self):
        _, events = self.capture_case('search_error_preserves_history_and_usage')
        searches = [e for e in events if e['event'] == 'search']
        self.assertEqual([e['status'] for e in searches], ['ok', 'error'])
        self.assertEqual([e['retrieval_index'] for e in searches], [1, 2])
        self.assertEqual(searches[-1]['error_type'], 'TimeoutError')
        self.assertIsNone(searches[-1]['result_sha256'])
        self.assertIsNone(searches[-1]['documents'])
        requests = [e for e in events if e['event'] == 'decision' and e['outcome'] == 'search_request']
        self.assertEqual(len(requests), 2)
        self.assertLess(requests[-1]['seq'], searches[-1]['seq'])
        stop = self.stop(events)
        self.assertLess(searches[-1]['seq'], stop['seq'])
        self.assertEqual((stop['reason'], stop['error_type']), ('error', 'TimeoutError'))
        self.assertEqual(stop['num_agent_searches'], 1)

    def test_model_error_event(self):
        error = RuntimeError('scripted model failure')

        class RaisingModel(ScriptedModel):
            def generate(self, prompt):
                self.prompts.append(prompt)
                raise error

        observer = RecordingObserver()
        with self.assertRaises(VerificationError) as raised:
            verify_atomic_claim(CLAIM, RaisingModel([]), observer=observer)
        self.assertIs(raised.exception.__cause__, error)
        calls = [e for e in observer.events if e['event'] == 'llm_call']
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]['status'], 'error')
        self.assertEqual(calls[0]['error_type'], 'RuntimeError')
        self.assertIsNone(calls[0]['response'])
        self.assertIsNone(calls[0]['usage'])
        self.assertFalse(any(e['event'] == 'decision' for e in observer.events))
        stop = self.stop(observer.events)
        self.assertLess(calls[0]['seq'], stop['seq'])
        self.assertEqual((stop['reason'], stop['error_type']), ('error', 'RuntimeError'))
        self.assertEqual(stop['usage'], {'input_tokens': 0, 'output_tokens': 0, 'unreported_calls': 1})

    def test_seed_and_index_events(self):
        model = ScriptedModel(steps('{"search_query":"one"}', '{"search_query":"two"}',
                                    '{"final_answer":"True"}'))
        observer = RecordingObserver()

        def fake_search(query, *, search_type, num_searches, retrieval_index):
            return GoogleSearchResult(query, f'Evidence {retrieval_index}.')

        verify_atomic_claim(CLAIM, model, observer=observer, search_fn=fake_search,
                            initial_searches=[GoogleSearchResult('', 'Seed evidence.')])
        searches = [e for e in observer.events if e['event'] == 'search']
        self.assertEqual([e['origin'] for e in searches], ['seeded', 'search', 'search'])
        self.assertEqual([e['retrieval_index'] for e in searches], [None, 1, 2])
        self.assertEqual([e['query'] for e in searches], ['', 'one', 'two'])
        self.assertIsNone(searches[0]['search_fn'])
        self.assertIsNone(searches[0]['latency_s'])
        self.assertEqual(observer.events[1]['event'], 'search')
        first_call = next(e for e in observer.events if e['event'] == 'llm_call')
        self.assertLess(searches[0]['seq'], first_call['seq'])
        self.assertIn('Seed evidence.', first_call['prompt'])
        stop = self.stop(observer.events)
        self.assertEqual((stop['num_seeds'], stop['num_agent_searches']), (1, 2))

    def test_documents_in_search_event(self):
        documents = [EvidenceDocument('  Đà Nẵng\r\nEvidence.  ', url='https://source.example/a',
                                     title='First', provider='tavily', rank=1, kind='tavily_result'),
                     EvidenceDocument('Second evidence.', provider='tavily', rank=3, kind='tavily_result')]
        text = '\n\n'.join(document.text for document in documents)

        def structured_search_fn(query, *, search_type, num_searches, retrieval_index):
            return GoogleSearchResult(query, text, documents=documents)

        observer = RecordingObserver()
        verify_atomic_claim(CLAIM, ScriptedModel(steps('{"search_query":"one"}', '{"final_answer":"True"}')),
                            search_fn=structured_search_fn, observer=observer)
        searches = [e for e in observer.events if e['event'] == 'search']
        self.assertEqual(len(searches), 1)
        event = searches[0]
        self.assertEqual(event['search_fn'], 'structured_search_fn')
        self.assertEqual(event['result_sha256'], sha256(text))
        self.assertEqual(event['result_chars'], len(text))
        self.assertNotIn('result', event)
        self.assertEqual(len(event['documents']), len(documents))
        for summary, document in zip(event['documents'], documents):
            self.assertEqual(summary, {
                'doc_id': document.doc_id, 'url': document.url, 'title': document.title,
                'rank': document.rank, 'kind': document.kind, 'provider': document.provider,
                'text_sha256': sha256(document.text), 'text_chars': len(document.text),
            })

    def test_observer_failure_propagates(self):
        for trigger in ('run_start', 'llm_call', 'stop'):
            with self.subTest(trigger=trigger):
                error = ObserverFailure(f'observer failed at {trigger}')
                seen = []

                def observer(event):
                    seen.append(event)
                    if event['event'] == trigger:
                        raise error

                model = ScriptedModel(steps('{"final_answer":"True"}'))
                with self.assertRaises(Exception) as raised:
                    verify_atomic_claim(CLAIM, model, observer=observer)
                # Direct propagation or pipeline wrapping are both allowed; the
                # original observer exception object must remain in the cause chain.
                cause, chain = raised.exception, []
                while cause is not None and not any(cause is item for item in chain):
                    chain.append(cause)
                    cause = cause.__cause__
                self.assertTrue(any(item is error for item in chain))
                self.assertTrue(any(e['event'] == trigger for e in seen))
                self.assertLessEqual(sum(e['event'] == 'stop' for e in seen), 1)

    def test_prompt_hash_matches_prompt(self):
        for name in CASES:
            with self.subTest(case=name):
                actual, events = self.capture_case(name)
                calls = [e for e in events if e['event'] == 'llm_call']
                self.assertEqual([e['prompt'] for e in calls], actual['prompts'])
                for event in calls:
                    self.assertEqual(event['prompt_sha256'], sha256(event['prompt']))

    def test_final_empty_object_is_no_json(self):
        observer = RecordingObserver()
        verify_atomic_claim(CLAIM, ScriptedModel(steps('{}', '{"final_answer":"True"}')),
                            max_steps=0, max_retries=1, observer=observer)
        first = next(e for e in observer.events if e['event'] == 'decision')
        self.assertEqual((first['stage'], first['outcome'], first['reason']), ('final', 'invalid', 'no_json'))

    def test_decision_empty_object_is_not_exactly_one_action(self):
        observer = RecordingObserver()
        verify_atomic_claim(CLAIM, ScriptedModel(steps('{}', '{"final_answer":"True"}')),
                            max_retries=1, observer=observer)
        first = next(e for e in observer.events if e['event'] == 'decision')
        self.assertEqual((first['stage'], first['outcome'], first['reason']),
                         ('decision', 'invalid', 'not_exactly_one_action'))


if __name__ == '__main__':
    unittest.main()
