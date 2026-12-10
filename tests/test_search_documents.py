"""Offline metadata, rendering and request contracts for ROADMAP 1.3.2."""
from contextlib import contextmanager
from copy import deepcopy
import json
from pathlib import Path
import unittest
from unittest.mock import patch, MagicMock

from src.core import retriever
from src.core.documents import EvidenceDocument


FIXTURE = Path(__file__).parent / 'fixtures/search_documents.json'
CASES = {f"{case['provider']}/{case['case']}": case
         for case in json.loads(FIXTURE.read_text(encoding='utf-8'))['cases']}


@contextmanager
def fake_response(case):
    sent = []

    def fake_post(url, headers=None, json=None, timeout=None):
        sent.append({'url': url, 'payload': deepcopy(json), 'timeout': timeout,
                     'header_names': sorted(headers or {})})
        response = MagicMock()
        response.raise_for_status.return_value = None
        response.json.return_value = deepcopy(case['response'])
        return response

    with patch('src.core.retriever.requests.post', side_effect=fake_post), \
            patch('socket.socket.connect', side_effect=AssertionError('network')), \
            patch('src.utils.shared_config.get_api_key',
                  side_effect=AssertionError('Use explicit fake credentials')):
        yield sent


def fake_key(case):
    return ({'serper_api_key': 'test-key'} if case['provider'] == 'serper'
            else {'tavily_api_key': 'test-key'})


class SearchDocumentsTests(unittest.TestCase):
    def check_case(self, name):
        case = CASES[name]
        before = deepcopy(case)
        with fake_response(case) as sent:
            documents = retriever.search_documents(case['query'], case['provider'],
                                                    case['num_searches'], **fake_key(case))

        self.assertIsInstance(documents, list)
        self.assertEqual(len(sent), 1)
        self.assertNotIn('test-key', json.dumps(sent))
        actual = []
        for document in documents:
            self.assertIsInstance(document, EvidenceDocument)
            self.assertEqual(document.provider, case['provider'])
            self.assertEqual(document.query, case['query'])
            actual.append({field: getattr(document, field)
                           for field in ('text', 'url', 'title', 'rank', 'kind')})
        self.assertEqual(actual, case['expected_documents'])
        self.assertEqual(case, before)

    def test_serper_organic_with_links(self):
        self.check_case('serper/organic_with_links')

    def test_serper_organic_position_mapping(self):
        self.check_case('serper/organic_position_mapping')

    def test_serper_answer_box_and_kg_metadata(self):
        self.check_case('serper/answer_box_and_kg_metadata')

    def test_serper_answer_box_and_kg_invalid_metadata(self):
        self.check_case('serper/answer_box_and_kg_invalid_metadata')

    def test_serper_all_sections(self):
        self.check_case('serper/all_sections')

    def test_serper_answer_box_no_valid_parts_r2(self):
        self.check_case('serper/answer_box_no_valid_parts')

    def test_serper_organic_over_k(self):
        self.check_case('serper/organic_over_k')

    def test_tavily_with_urls(self):
        self.check_case('tavily/with_urls')

    def test_tavily_skip_middle_keeps_original_ranks_r3(self):
        self.check_case('tavily/skip_middle')

    def test_tavily_over_k_limits_before_filtering(self):
        self.check_case('tavily/over_k')

    def test_render_empty_returns_no_result_for_both_providers(self):
        for provider in ('serper', 'tavily'):
            with self.subTest(provider=provider):
                self.assertEqual(retriever.render_documents([], provider), retriever.NO_RESULT_MSG)

    def test_structured_search_render_and_request_match_all_legacy_golden_cases(self):
        directory = Path(__file__).parent
        cases = json.loads((directory / 'fixtures/search_responses.json').read_text(encoding='utf-8'))['cases']
        golden = json.loads((directory / 'golden/retriever_outputs.json').read_text(encoding='utf-8'))['cases']
        self.assertEqual(set(golden), {f"{c['provider']}/{c['case']}" for c in cases})
        for case in cases:
            name = f"{case['provider']}/{case['case']}"
            expected = golden[name]
            with self.subTest(case=name), fake_response(case) as sent:
                if 'error' in expected:
                    with self.assertRaises(ValueError) as raised:
                        retriever.search_documents(case['query'], case['provider'],
                                                   case['num_searches'], **fake_key(case))
                    self.assertEqual(type(raised.exception).__name__, expected['error']['type'])
                    self.assertEqual(str(raised.exception), expected['error']['message'])
                else:
                    documents = retriever.search_documents(case['query'], case['provider'],
                                                            case['num_searches'], **fake_key(case))
                    self.assertEqual(retriever.render_documents(documents, case['provider']),
                                     expected['output'])
                    self.assertTrue(all(document.query == case['query'] for document in documents))
                self.assertEqual(len(sent), 1)
                self.assertEqual(sent, expected['requests'])

    def test_document_query_matches_payload_after_postamble_exactly_once(self):
        for name in ('serper/organic_with_links', 'tavily/with_urls'):
            case = CASES[name]
            expected_query = case['query'] + ' archive'
            payload_key = 'q' if case['provider'] == 'serper' else 'query'
            with self.subTest(provider=case['provider']), fake_response(case) as sent:
                documents = retriever.search_documents(
                    case['query'], case['provider'], case['num_searches'],
                    search_postamble='archive', **fake_key(case))
                self.assertTrue(documents)
                self.assertTrue(all(document.query == expected_query for document in documents))
                self.assertEqual(len(sent), 1)
                self.assertEqual(sent[0]['payload'][payload_key], expected_query)
            with self.subTest(provider=case['provider'], wrapper='call_search'), fake_response(case) as sent:
                output = retriever.call_search(
                    case['query'], case['provider'], case['num_searches'],
                    search_postamble='archive', **fake_key(case))
                self.assertEqual(output, retriever.render_documents(documents, case['provider']))
                self.assertEqual(len(sent), 1)
                self.assertEqual(sent[0]['payload'][payload_key], expected_query)

    def test_call_search_delegates_to_structured_search_and_renderer(self):
        documents = [EvidenceDocument(text='Test evidence.', provider='tavily')]
        with patch.object(retriever, 'search_documents', return_value=documents) as search, \
                patch.object(retriever, 'render_documents', return_value='Rendered evidence.') as render, \
                patch('src.core.retriever.requests.post', side_effect=AssertionError('unexpected HTTP')), \
                patch('socket.socket.connect', side_effect=AssertionError('network')):
            output = retriever.call_search('query', 'tavily', 2, search_postamble='archive',
                                           tavily_api_key='test-key')
        self.assertEqual(output, 'Rendered evidence.')
        search.assert_called_once_with('query', 'tavily', 2, None, 'archive', tavily_api_key='test-key')
        render.assert_called_once_with(documents, 'tavily')


if __name__ == '__main__':
    unittest.main()
