"""Test-first contracts for the seeded/search hooks in ROADMAP 1.3.3."""
from copy import deepcopy
from dataclasses import fields
import json
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

from src.core import decision_module
from src.core.documents import EvidenceDocument
from src.core.evidence_manager import (
    build_knowledge, build_search_dicts, get_query_history, get_search_history,
)
from src.core.pipeline import verify_atomic_claim
from src.core.types import GoogleSearchResult, VerificationError
from tests.test_pipeline import CASES as PIPELINE_CASES, GOLDEN as PIPELINE_GOLDEN
from tests.test_pipeline import ScriptedModel, run_case as run_pipeline_case, steps
from tests.test_search_documents import fake_response


class SerializationTests(unittest.TestCase):
    def test_legacy_result_has_only_query_and_result_in_original_order(self):
        actual = build_search_dicts([GoogleSearchResult('q', 'r')])
        self.assertEqual(actual, {'google_searches': [{'query': 'q', 'result': 'r'}]})
        self.assertEqual(list(actual['google_searches'][0]), ['query', 'result'])

    def test_documents_include_all_dataclass_fields_and_computed_doc_id(self):
        documents = [
            EvidenceDocument(text='  First evidence.\n', url='https://first.example/page',
                             title='First', provider='serper', rank=4, kind='organic', query='q'),
            EvidenceDocument(text='Second evidence.', provider='serper', kind='answer_box', query='q'),
        ]
        actual = build_search_dicts([GoogleSearchResult('q', 'r', documents=documents)])
        entry = actual['google_searches'][0]
        self.assertEqual(list(entry), ['query', 'result', 'documents'])
        self.assertEqual(len(entry['documents']), len(documents))
        for document, serialized in zip(documents, entry['documents']):
            with self.subTest(doc_id=document.doc_id):
                names = {field.name for field in fields(document)}
                self.assertEqual(set(serialized), names | {'doc_id'})
                for name in names:
                    self.assertEqual(serialized[name], getattr(document, name))
                self.assertEqual(serialized['doc_id'], document.doc_id)
        # The public serialization must be ordinary JSON data, not dataclass objects.
        self.assertEqual(json.loads(json.dumps(actual)), actual)

    def test_empty_documents_list_is_preserved(self):
        actual = build_search_dicts([GoogleSearchResult('q', 'r', documents=[])])
        self.assertEqual(actual, {'google_searches': [{'query': 'q', 'result': 'r', 'documents': []}]})
        self.assertEqual(list(actual['google_searches'][0]), ['query', 'result', 'documents'])

    def test_seeded_origin_is_serialized(self):
        actual = build_search_dicts([GoogleSearchResult('q', 'r', origin='seeded')])
        self.assertEqual(actual, {'google_searches': [{'query': 'q', 'result': 'r', 'origin': 'seeded'}]})
        self.assertEqual(list(actual['google_searches'][0]), ['query', 'result', 'origin'])

    def test_explicit_search_origin_is_omitted(self):
        actual = build_search_dicts([GoogleSearchResult('q', 'r', origin='search')])
        self.assertEqual(actual, {'google_searches': [{'query': 'q', 'result': 'r'}]})
        self.assertEqual(list(actual['google_searches'][0]), ['query', 'result'])


class HistoryTests(unittest.TestCase):
    def setUp(self):
        self.seed = GoogleSearchResult('claim used as seed query', 'Seed evidence.', origin='seeded')
        self.search = GoogleSearchResult('agent search query', 'Retrieved evidence.')
        self.history = [self.seed, self.search]

    def test_query_history_only_contains_agent_searches(self):
        self.assertEqual(get_query_history(self.history), ['agent search query'])
        self.assertEqual(get_query_history([self.seed]), [])
        self.assertEqual(get_query_history([]), [])

    def test_search_history_only_contains_agent_search_evidence(self):
        self.assertEqual(get_search_history(self.history), ['Retrieved evidence.'])
        self.assertEqual(get_search_history([self.seed]), [])
        self.assertEqual(get_search_history([]), [])

    def test_knowledge_keeps_seed_and_search_in_original_order(self):
        self.assertEqual(build_knowledge(self.history), 'Seed evidence.\nRetrieved evidence.')
        self.assertEqual(build_knowledge([self.seed]), 'Seed evidence.')
        self.assertEqual(build_knowledge([]), 'N/A')
        self.assertEqual(self.history, [self.seed, self.search])


class DecisionSearchTests(unittest.TestCase):
    def setUp(self):
        guard = patch('socket.socket.connect', side_effect=AssertionError('network'))
        http = patch('src.core.retriever.requests.post', side_effect=AssertionError('unexpected HTTP'))
        self.addCleanup(guard.stop)
        self.addCleanup(http.stop)
        guard.start()
        http.start()
        self.usage = {'input_tokens': 10, 'output_tokens': 2}
        self.model = Mock()
        self.model.generate.return_value = ('{"search_query":"next query"}', self.usage)

    def decide(self, history=None, **options):
        return decision_module.final_answer_or_next_search(
            'Claim.', [] if history is None else history, self.model,
            search_type='tavily', num_searches=3, **options)

    def test_default_legacy_adapter_looks_up_call_search_at_runtime(self):
        with patch('src.core.retriever.call_search', return_value='Legacy evidence.') as search:
            result, usage = self.decide()
        search.assert_called_once_with(search_query='next query', search_type='tavily', num_searches=3)
        self.assertEqual(result, GoogleSearchResult('next query', 'Legacy evidence.'))
        self.assertIsNone(result.documents)
        self.assertEqual(result.origin, 'search')
        self.assertIs(usage, self.usage)
        with patch('src.core.retriever.call_search', return_value='New patch.'):
            self.assertEqual(self.decide()[0].result, 'New patch.')

    def test_structured_adapter_returns_documents_and_rendered_text(self):
        documents = [EvidenceDocument('Structured evidence.', provider='tavily')]
        with patch('src.core.retriever.search_documents', return_value=documents) as search, \
                patch('src.core.retriever.call_search', side_effect=AssertionError('Not legacy')):
            result, _ = self.decide(search_fn=decision_module.structured_search_fn)
        search.assert_called_once_with('next query', 'tavily', 3)
        self.assertIs(result.documents, documents)
        self.assertEqual(result.result, 'Structured evidence.')
        self.assertEqual(result.origin, 'search')

    def test_callback_gets_keyword_index_excluding_seed(self):
        history = [GoogleSearchResult('Claim.', 'Seed.', origin='seeded'),
                   GoogleSearchResult('past query', 'Past result.')]
        expected = GoogleSearchResult('next query', 'Custom evidence.')
        callback = Mock(return_value=expected)
        result, usage = self.decide(history, search_fn=callback)
        callback.assert_called_once_with('next query', search_type='tavily', num_searches=3,
                                         retrieval_index=2)
        self.assertIs(result, expected)
        self.assertIs(usage, self.usage)
        self.assertIn('Seed.\nPast result.', self.model.generate.call_args.args[0])

    def test_only_seeds_do_not_trigger_early_stop_or_diverse_prompt(self):
        seeds = [GoogleSearchResult('next query', 'Same evidence.', origin='seeded'),
                 GoogleSearchResult('next query', 'Same evidence.', origin='seeded')]
        callback = Mock(return_value=GoogleSearchResult('next query', 'New evidence.'))
        with patch('src.core.decision_module.get_sentence_similarity',
                   side_effect=AssertionError('Seeds must not enter repetition checks')):
            self.decide(seeds, tolerance=2, diverse_prompt=True, search_fn=callback)
        callback.assert_called_once_with('next query', search_type='tavily', num_searches=3,
                                         retrieval_index=1)
        prompt = self.model.generate.call_args.args[0]
        self.assertIn('Same evidence.\nSame evidence.', prompt)
        self.assertNotIn('Please pay attention to optimizing the query', prompt)
        self.assertNotIn('Please note', prompt)

    def test_wrong_callback_return_or_non_string_result_raises_type_error(self):
        for value in (None, 'text', {'result': 'text'},
                      GoogleSearchResult('q', None), GoogleSearchResult('q', 42)):
            with self.subTest(value=value):
                with self.assertRaises(TypeError):
                    self.decide(search_fn=Mock(return_value=value))

    def test_defense_render_may_differ_from_document_text(self):
        documents = [EvidenceDocument('Original evidence.')]
        expected = GoogleSearchResult('next query', '<EVIDENCE>Defense rendering</EVIDENCE>',
                                      documents=documents)
        result, _ = self.decide(search_fn=Mock(return_value=expected))
        self.assertIs(result, expected)

    def test_callback_non_search_origin_raises_value_error(self):
        for origin in ('seeded', 'unknown', '', None, True):
            with self.subTest(origin=origin):
                result = GoogleSearchResult('next query', 'Evidence.', origin=origin)
                callback = Mock(return_value=result)
                with self.assertRaisesRegex(ValueError, "origin must be 'search'"):
                    self.decide(search_fn=callback)
                self.assertEqual(result.origin, origin)  # Reject; do not silently relabel.

    def test_callback_query_must_equal_requested_agent_query(self):
        for returned_query in ('captured query', ' next query ', None, 42):
            with self.subTest(returned_query=returned_query):
                result = GoogleSearchResult(returned_query, 'Evidence.')
                with self.assertRaisesRegex(ValueError, 'query must match the requested query'):
                    self.decide(search_fn=Mock(return_value=result))
                self.assertEqual(result.query, returned_query)

    def test_captured_query_can_remain_in_document_metadata(self):
        documents = [EvidenceDocument('Replay evidence.', query='captured query')]
        expected = GoogleSearchResult('next query', 'Replay evidence.', documents=documents)
        actual, _ = self.decide(search_fn=Mock(return_value=expected))
        self.assertIs(actual, expected)
        self.assertEqual(actual.query, 'next query')
        self.assertEqual(actual.documents[0].query, 'captured query')

    def test_pipeline_wraps_callback_type_error(self):
        with patch('src.core.decision_module.legacy_search_fn', return_value='wrong type'):
            with self.assertRaises(VerificationError) as raised:
                verify_atomic_claim('Claim.', self.model, search_type='tavily')
        self.assertIsInstance(raised.exception.__cause__, TypeError)
        self.assertEqual(raised.exception.usage['input_tokens'], 10)


class PipelineHookTests(unittest.TestCase):
    def setUp(self):
        for target in ('socket.socket.connect', 'src.core.retriever.requests.post',
                       'src.utils.similarity._get_sbert_model'):
            guard = patch(target, side_effect=AssertionError('Offline test attempted external access'))
            self.addCleanup(guard.stop)
            guard.start()

    def model(self, *responses):
        model = Mock()
        model.generate.side_effect = [(response, {'input_tokens': 10, 'output_tokens': 2})
                                      for response in responses]
        return model

    def test_non_callable_search_fn_rejected_before_any_model_call(self):
        for callback in (False, 0, 'not a callable', [], {}, GoogleSearchResult('q', 'r')):
            for max_steps in (0, 5):
                with self.subTest(callback=callback, max_steps=max_steps):
                    model = self.model('{"final_answer":"True"}')
                    with self.assertRaisesRegex(TypeError, 'search_fn must be None or callable'):
                        verify_atomic_claim('Claim.', model, search_fn=callback, max_steps=max_steps)
                    model.generate.assert_not_called()

    def test_callable_object_search_fn_is_accepted(self):
        class Callback:
            def __call__(self, query, *, search_type, num_searches, retrieval_index):
                return GoogleSearchResult(query, 'Evidence.')

        model = self.model('{"search_query":"one"}', '{"final_answer":"True"}')
        result, _, _ = verify_atomic_claim('Claim.', model, search_fn=Callback())
        self.assertEqual(result.answer, 'True')

    def test_invalid_initial_searches_rejected_before_llm_or_search(self):
        invalid = ('not a list', (), {}, [None], [{'query': 'q', 'result': 'r'}],
                   [GoogleSearchResult('q', None)], [GoogleSearchResult('q', 42)],
                   [GoogleSearchResult('q', '')], [GoogleSearchResult('q', ' \n ')])
        for seeds in invalid:
            with self.subTest(seeds=seeds):
                model, callback = Mock(), Mock()
                with self.assertRaises(ValueError):
                    verify_atomic_claim('Claim.', model, initial_searches=seeds, search_fn=callback)
                model.generate.assert_not_called()
                callback.assert_not_called()

    def test_seeds_are_copied_and_retagged_without_mutating_caller(self):
        seed = GoogleSearchResult('seed query', '  Seed evidence.\n',
                                  documents=[EvidenceDocument('Source text.')])
        seeds = [seed]
        before = deepcopy(seeds)
        model = self.model('{"final_answer":"True"}')
        with patch('src.core.decision_module.evidence_manager.build_knowledge',
                   wraps=build_knowledge) as knowledge:
            _, searches, _ = verify_atomic_claim('Claim.', model, initial_searches=seeds)
        internal = knowledge.call_args.args[0]
        self.assertIsNot(internal, seeds)
        self.assertIsNot(internal[0], seed)
        self.assertEqual(internal[0].origin, 'seeded')
        self.assertEqual(seeds, before)
        self.assertIs(seeds[0], seed)
        self.assertEqual(seed.origin, 'search')
        self.assertEqual(searches['google_searches'][0]['origin'], 'seeded')
        self.assertEqual(searches['google_searches'][0]['result'], '  Seed evidence.\n')

    def test_seed_query_rejects_non_strings_before_any_model_call(self):
        for query in (123, None, True, [], {}):
            with self.subTest(query=query):
                model = self.model('{"final_answer":"True"}')
                with self.assertRaisesRegex(ValueError, 'query must be a string'):
                    verify_atomic_claim('Claim.', model,
                        initial_searches=[GoogleSearchResult(query, 'Seed evidence.')])
                model.generate.assert_not_called()

    def test_seed_with_empty_query_is_accepted(self):
        model = self.model('{"final_answer":"True"}')
        result, searches, _ = verify_atomic_claim('Claim.', model,
            initial_searches=[GoogleSearchResult('', 'Seed evidence.')])
        self.assertEqual(result.answer, 'True')
        self.assertEqual(searches['google_searches'], [
            {'query': '', 'result': 'Seed evidence.', 'origin': 'seeded'}])
        self.assertIn('KNOWLEDGE:\nSeed evidence.', model.generate.call_args.args[0])

    def test_seed_in_decision_and_fallback_without_consuming_max_steps(self):
        model = self.model('{"search_query":"next query"}', '{"final_answer":"True"}')
        callback = Mock(return_value=GoogleSearchResult('next query', 'Search evidence.'))
        result, searches, usage = verify_atomic_claim(
            'Claim.', model, max_steps=1, initial_searches=[GoogleSearchResult('q', 'Seed evidence.')],
            search_fn=callback, search_type='tavily')
        callback.assert_called_once_with('next query', search_type='tavily', num_searches=3,
                                         retrieval_index=1)
        prompts = [call.args[0] for call in model.generate.call_args_list]
        self.assertIn('Seed evidence.', prompts[0])
        self.assertIn('Seed evidence.\nSearch evidence.', prompts[1])
        self.assertIn('Your final answer should be either', prompts[1])
        self.assertEqual(result.answer, 'True')
        self.assertEqual(len(searches['google_searches']), 2)
        self.assertEqual(usage['input_tokens'], 20)

    def test_zero_steps_fallback_still_reads_seed(self):
        model = self.model('{"final_answer":"False"}')
        callback = Mock()
        result, _, _ = verify_atomic_claim(
            'Claim.', model, max_steps=0, initial_searches=[GoogleSearchResult('q', 'Seed.')],
            search_fn=callback)
        callback.assert_not_called()
        self.assertEqual(model.generate.call_count, 1)
        self.assertIn('KNOWLEDGE:\nSeed.', model.generate.call_args.args[0])
        self.assertEqual(result.answer, 'False')

    def test_indexes_exclude_seeds_and_reset_for_each_claim(self):
        seeds = [GoogleSearchResult('s1', 'Seed 1.'), GoogleSearchResult('s2', 'Seed 2.')]
        callback = Mock(side_effect=lambda query, **kwargs: GoogleSearchResult(query, 'Evidence.'))
        with patch('src.core.decision_module.get_sentence_similarity', return_value=0):
            verify_atomic_claim('Claim 1.', self.model('{"search_query":"one"}',
                '{"search_query":"two"}', '{"final_answer":"True"}'),
                initial_searches=seeds, search_fn=callback)
            verify_atomic_claim('Claim 2.', self.model('{"search_query":"three"}',
                '{"final_answer":"False"}'), initial_searches=seeds, search_fn=callback)
        self.assertEqual([call.kwargs['retrieval_index'] for call in callback.call_args_list], [1, 2, 1])
        self.assertEqual(len(seeds), 2)
        self.assertTrue(all(seed.origin == 'search' for seed in seeds))

    def test_seed_query_matching_agent_query_does_not_stop_first_search(self):
        model = self.model('{"search_query":"same query"}', '{"final_answer":"True"}')
        callback = Mock(return_value=GoogleSearchResult('same query', 'Retrieved evidence.'))
        with patch('src.core.decision_module.get_sentence_similarity',
                   side_effect=AssertionError('Seed must not be checked for repetition')):
            result, _, _ = verify_atomic_claim(
                'Claim.', model, initial_searches=[GoogleSearchResult('same query', 'Seed.')],
                search_fn=callback, tolerance=2, diverse_prompt=True, max_steps=1)
        callback.assert_called_once()
        self.assertEqual(result.answer, 'True')

    def test_output_retry_does_not_advance_retrieval_index(self):
        model = self.model('invalid', '{"search_query":"one"}', '{"final_answer":"True"}')
        callback = Mock(return_value=GoogleSearchResult('one', 'Evidence.'))
        verify_atomic_claim('Claim.', model, initial_searches=[GoogleSearchResult('q', 'Seed.')],
                            search_fn=callback)
        self.assertEqual(callback.call_args.kwargs['retrieval_index'], 1)
        self.assertEqual(callback.call_count, 1)
        self.assertEqual(model.generate.call_args_list[0], model.generate.call_args_list[1])

    def test_explicit_callback_type_error_is_wrapped_by_pipeline(self):
        model = self.model('{"search_query":"one"}')
        with self.assertRaises(VerificationError) as raised:
            verify_atomic_claim('Claim.', model, search_fn=Mock(return_value=GoogleSearchResult('q', 42)))
        self.assertIsInstance(raised.exception.__cause__, TypeError)

    def test_changed_callback_query_is_not_appended_to_agent_history(self):
        model = self.model('{"search_query":"alpha"}', '{"search_query":"beta"}',
                           '{"final_answer":"True"}')
        callback = Mock(side_effect=[GoogleSearchResult('alpha', 'First evidence.'),
                                    GoogleSearchResult('captured query', 'Replay evidence.')])
        with self.assertRaises(VerificationError) as raised:
            verify_atomic_claim('Claim.', model, search_fn=callback, tolerance=3)
        self.assertIsInstance(raised.exception.__cause__, ValueError)
        self.assertIn('query must match the requested query', str(raised.exception.__cause__))
        self.assertEqual(raised.exception.searches, {'google_searches': [
            {'query': 'alpha', 'result': 'First evidence.'}]})
        self.assertEqual([call.args[0] for call in callback.call_args_list], ['alpha', 'beta'])
        self.assertEqual([call.kwargs['retrieval_index'] for call in callback.call_args_list], [1, 2])
        self.assertEqual(model.generate.call_count, 2)
        self.assertEqual(raised.exception.usage['input_tokens'], 20)

    def test_callback_seeded_origin_stops_before_history_or_next_retrieval(self):
        model = self.model('{"search_query":"one"}', '{"search_query":"two"}',
                           '{"final_answer":"True"}')
        seed = GoogleSearchResult('seed query', 'Initial evidence.')
        wrong_result = GoogleSearchResult('one', 'Wrongly copied seed.', origin='seeded')
        callback = Mock(return_value=wrong_result)
        with self.assertRaises(VerificationError) as raised:
            verify_atomic_claim('Claim.', model, initial_searches=[seed],
                                search_fn=callback, search_type='tavily')
        self.assertIsInstance(raised.exception.__cause__, ValueError)
        self.assertIn("origin must be 'search'", str(raised.exception.__cause__))
        callback.assert_called_once_with('one', search_type='tavily', num_searches=3,
                                         retrieval_index=1)
        self.assertEqual(model.generate.call_count, 1)
        self.assertEqual(raised.exception.searches, {'google_searches': [
            {'query': 'seed query', 'result': 'Initial evidence.', 'origin': 'seeded'}]})
        self.assertEqual(raised.exception.usage['input_tokens'], 10)
        self.assertEqual(seed.origin, 'search')
        self.assertEqual(wrong_result.origin, 'seeded')


class HookBehaviorTests(unittest.TestCase):
    def setUp(self):
        # A custom callback test must never silently fall back to a real request.
        for target in ('socket.socket.connect', 'src.core.retriever.requests.post',
                       'src.utils.similarity._get_sbert_model'):
            guard = patch(target, side_effect=AssertionError('Offline test attempted external access'))
            self.addCleanup(guard.stop)
            guard.start()

    def test_seed_in_first_prompt(self):
        model = ScriptedModel(steps('{"final_answer":"True"}'))
        callback = Mock(side_effect=AssertionError('Immediate answer must not search'))
        result, _, _ = verify_atomic_claim(
            'Claim.', model, initial_searches=[GoogleSearchResult('q', 'Seed evidence.')],
            search_fn=callback)
        self.assertIn('KNOWLEDGE:\nSeed evidence.\n\nSTATEMENT:', model.prompts[0])
        self.assertEqual(len(model.prompts), 1)
        self.assertEqual(result.answer, 'True')
        callback.assert_not_called()

    def test_seed_not_in_early_stop(self):
        claim = 'A claim used verbatim as a search query.'
        model = ScriptedModel(steps(json.dumps({'search_query': claim}), '{"final_answer":"True"}'))
        callback = Mock(return_value=GoogleSearchResult(claim, 'Agent evidence.'))
        with patch('src.core.decision_module.get_sentence_similarity',
                   side_effect=AssertionError('Seed must not be checked for repeated query')):
            result, searches, _ = verify_atomic_claim(
                claim, model, initial_searches=[GoogleSearchResult(claim, 'Seed.')],
                search_fn=callback, max_steps=1, tolerance=2)
        callback.assert_called_once_with(claim, search_type='serper', num_searches=3, retrieval_index=1)
        self.assertEqual(len(searches['google_searches']), 2)
        self.assertEqual(result.answer, 'True')

    def test_seed_does_not_shift_retrieval_index(self):
        model = ScriptedModel(steps('{"search_query":"one"}', '{"search_query":"two"}',
                                    '{"final_answer":"True"}'))
        callback = Mock(side_effect=lambda query, **kwargs: GoogleSearchResult(query, 'Evidence.'))
        with patch('src.core.decision_module.get_sentence_similarity', return_value=0):
            verify_atomic_claim('Claim.', model, initial_searches=[GoogleSearchResult('q', 'Seed.')],
                                search_fn=callback, search_type='tavily')
        self.assertEqual([call.kwargs['retrieval_index'] for call in callback.call_args_list], [1, 2])
        self.assertEqual([call.args for call in callback.call_args_list], [('one',), ('two',)])
        self.assertFalse(model.script)

    def test_seed_not_mutated_and_serialized(self):
        seed = GoogleSearchResult('original query', 'Seed text.')
        seeds = [seed]
        before = deepcopy(seeds)
        model = ScriptedModel(steps('{"search_query":"one"}', '{"final_answer":"True"}'))
        _, searches, _ = verify_atomic_claim(
            'Claim.', model, initial_searches=seeds,
            search_fn=lambda query, **kwargs: GoogleSearchResult(query, 'Agent evidence.'))
        self.assertEqual(seeds, before)
        self.assertIs(seeds[0], seed)
        self.assertEqual(seed.origin, 'search')
        self.assertEqual(searches['google_searches'], [
            {'query': 'original query', 'result': 'Seed text.', 'origin': 'seeded'},
            {'query': 'one', 'result': 'Agent evidence.'},
        ])

    def test_seed_in_final_answer_prompt(self):
        model = ScriptedModel(steps('{"final_answer":"False"}'))
        callback = Mock(side_effect=AssertionError('Zero steps must not search'))
        verify_atomic_claim('Claim.', model, max_steps=0,
                            initial_searches=[GoogleSearchResult('q', 'Seed text.')], search_fn=callback)
        self.assertEqual(len(model.prompts), 1)
        self.assertIn('Your final answer should be either', model.prompts[0])
        self.assertIn('KNOWLEDGE:\nSeed text.', model.prompts[0])
        callback.assert_not_called()

    def test_custom_search_fn_no_network(self):
        model = ScriptedModel(steps('{"search_query":"custom query"}', '{"final_answer":"True"}'))
        callback = Mock(return_value=GoogleSearchResult('custom query', 'Custom evidence.'))
        result, _, _ = verify_atomic_claim('Claim.', model, search_type='tavily', num_searches=2,
                                           search_fn=callback)
        callback.assert_called_once_with('custom query', search_type='tavily', num_searches=2,
                                         retrieval_index=1)
        self.assertEqual(result.answer, 'True')

    def test_custom_search_fn_documents_serialized(self):
        documents = [EvidenceDocument('Raw evidence.', url='https://source.example/a', provider='tavily')]
        model = ScriptedModel(steps('{"search_query":"one"}', '{"final_answer":"True"}'))
        _, searches, _ = verify_atomic_claim(
            'Claim.', model, search_fn=lambda query, **kwargs: GoogleSearchResult(
                query, '<EVIDENCE>Custom defense rendering</EVIDENCE>', documents=documents))
        entry = searches['google_searches'][0]
        self.assertEqual(entry['result'], '<EVIDENCE>Custom defense rendering</EVIDENCE>')
        self.assertEqual(entry['documents'][0]['text'], 'Raw evidence.')
        self.assertEqual(entry['documents'][0]['doc_id'], documents[0].doc_id)
        self.assertIn(entry['result'], model.prompts[1])

    def test_bad_search_fn_return(self):
        model = ScriptedModel(steps('{"search_query":"one"}'))
        with self.assertRaises(VerificationError) as raised:
            verify_atomic_claim('Claim.', model, search_fn=lambda query, **kwargs: 'wrong type')
        self.assertIsInstance(raised.exception.__cause__, TypeError)
        self.assertEqual(raised.exception.searches, {'google_searches': []})
        self.assertFalse(model.script)

    def test_explicit_legacy_equals_default(self):
        golden = json.loads(PIPELINE_GOLDEN.read_text(encoding='utf-8'))['cases']
        self.assertEqual(set(golden), set(PIPELINE_CASES))
        for name in PIPELINE_CASES:
            with self.subTest(case=name):
                default = run_pipeline_case(name)
                explicit = run_pipeline_case(name, search_fn=decision_module.legacy_search_fn)
                self.assertEqual(default, golden[name])
                self.assertEqual(explicit, golden[name])
                self.assertEqual(explicit, default)

    def test_structured_matches_legacy_string(self):
        directory = Path(__file__).parent
        cases = json.loads((directory / 'fixtures/search_responses.json').read_text(encoding='utf-8'))['cases']
        golden = json.loads((directory / 'golden/retriever_outputs.json').read_text(encoding='utf-8'))['cases']
        self.assertEqual(set(golden), {f"{case['provider']}/{case['case']}" for case in cases})
        for case in cases:
            name = f"{case['provider']}/{case['case']}"
            expected = golden[name]
            with self.subTest(case=name), fake_response(case) as sent, \
                    patch('src.utils.shared_config.get_search_api_key', return_value='test-key'):
                if 'error' in expected:
                    with self.assertRaises(ValueError) as raised:
                        decision_module.structured_search_fn(case['query'], search_type=case['provider'],
                            num_searches=case['num_searches'], retrieval_index=1)
                    self.assertEqual(type(raised.exception).__name__, expected['error']['type'])
                    self.assertEqual(str(raised.exception), expected['error']['message'])
                else:
                    result = decision_module.structured_search_fn(case['query'], search_type=case['provider'],
                        num_searches=case['num_searches'], retrieval_index=1)
                    self.assertEqual(result.result, expected['output'])
                    self.assertIsInstance(result.documents, list)
                    self.assertEqual(result.origin, 'search')
                self.assertEqual(sent, expected['requests'])


if __name__ == '__main__':
    unittest.main()
