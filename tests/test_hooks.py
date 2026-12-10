"""Test-first contracts for the seeded/search hooks in ROADMAP 1.3.3."""
from dataclasses import fields
import json
import unittest

from src.core.documents import EvidenceDocument
from src.core.evidence_manager import build_search_dicts
from src.core.types import GoogleSearchResult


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


if __name__ == '__main__':
    unittest.main()
