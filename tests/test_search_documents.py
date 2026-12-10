"""Test-first contract for ROADMAP 1.3.2; search_documents is not implemented yet."""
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


class SearchDocumentsTests(unittest.TestCase):
    def check_case(self, name):
        case = CASES[name]
        before = deepcopy(case)
        sent = []

        def fake_post(url, headers=None, json=None, timeout=None):
            sent.append({'url': url, 'payload': deepcopy(json), 'timeout': timeout,
                         'header_names': sorted(headers or {})})
            response = MagicMock()
            response.raise_for_status.return_value = None
            response.json.return_value = deepcopy(case['response'])
            return response

        kwargs = ({'serper_api_key': 'test-key'} if case['provider'] == 'serper'
                  else {'tavily_api_key': 'test-key'})
        with patch('src.core.retriever.requests.post', side_effect=fake_post), \
                patch('socket.socket.connect', side_effect=AssertionError('network')), \
                patch('src.utils.shared_config.get_api_key',
                      side_effect=AssertionError('Use explicit fake credentials')):
            documents = retriever.search_documents(case['query'], case['provider'],
                                                    case['num_searches'], **kwargs)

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


if __name__ == '__main__':
    unittest.main()
