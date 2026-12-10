"""Backward compatibility and metadata contracts for evidence documents."""
from copy import deepcopy
import unittest

from src.core.documents import EvidenceDocument, documents_from_records


class EvidenceDocumentTests(unittest.TestCase):
    def test_text_only_constructor_remains_valid(self):
        document = EvidenceDocument(text='x')
        self.assertEqual(document.text, 'x')
        self.assertEqual((document.url, document.title, document.provider), ('', '', 'unknown'))
        self.assertIsNone(document.rank)
        self.assertEqual(document.kind, '')
        self.assertEqual(document.query, '')

    def test_original_positional_arguments_keep_their_meaning(self):
        document = EvidenceDocument('x', 'https://example.test/a', 'Title', 'tavily')
        self.assertEqual(document.provider, 'tavily')
        self.assertEqual(document.source, 'example.test')
        self.assertEqual(document.fingerprint, '2d711642b726b044')

    def test_rank_accepts_none_and_positive_integers(self):
        for rank in (None, 1, 2, 100):
            with self.subTest(rank=rank):
                self.assertEqual(EvidenceDocument(text='x', rank=rank).rank, rank)

    def test_rank_rejects_bool_and_invalid_values(self):
        for rank in (True, False, 0, -1, 1.0, '1', [], {}):
            with self.subTest(rank=rank):
                with self.assertRaises(ValueError):
                    EvidenceDocument(text='x', rank=rank)

    def test_kind_and_query_accept_strings(self):
        for kind, query in (('', ''), ('organic', 'bridge opening'), ('content', 'Đà Nẵng')):
            with self.subTest(kind=kind, query=query):
                document = EvidenceDocument(text='x', kind=kind, query=query)
                self.assertEqual((document.kind, document.query), (kind, query))

    def test_kind_and_query_reject_non_strings(self):
        for field in ('kind', 'query'):
            for value in (None, True, 1, 1.5, [], {}):
                with self.subTest(field=field, value=value):
                    with self.assertRaises(ValueError):
                        EvidenceDocument(text='x', **{field: value})

    def test_doc_id_is_stable_and_16_hex_characters(self):
        options = dict(text='A fact.\r\n  Preserved whitespace. ',
                       url='https://example.test/a', provider='tavily')
        first = EvidenceDocument(**options)
        second = EvidenceDocument(**options)
        self.assertEqual(first.doc_id, second.doc_id)
        self.assertRegex(first.doc_id, r'^[0-9a-f]{16}$')

    def test_doc_id_changes_with_url_text_or_provider(self):
        base = dict(text='A fact.', url='https://example.test/a', provider='tavily')
        original = EvidenceDocument(**base).doc_id
        for changes in ({'url': 'https://example.test/b'}, {'text': 'A different fact.'},
                        {'text': ' A fact. '}, {'provider': 'serper'}):
            with self.subTest(changes=changes):
                self.assertNotEqual(EvidenceDocument(**{**base, **changes}).doc_id, original)

    def test_doc_id_does_not_depend_on_rank_kind_query_or_title(self):
        original = EvidenceDocument(text='x', url='https://example.test/a')
        decorated = EvidenceDocument(text='x', url='https://example.test/a', rank=2,
                                     kind='organic', query='a different query', title='New title')
        self.assertEqual(original.doc_id, decorated.doc_id)

    def test_documents_from_records_preserves_legacy_values_and_input(self):
        records = [{'text': '  First fact.\n', 'url': 'https://example.test/a',
                    'title': 'First', 'provider': 'tavily', 'unrelated_field': 'ignored'},
                   {'text': 'Second fact.'}]
        before = deepcopy(records)
        actual = documents_from_records(records)
        self.assertEqual(actual, [EvidenceDocument('  First fact.\n', 'https://example.test/a',
                                                 'First', 'tavily'),
                                  EvidenceDocument('Second fact.')])
        self.assertEqual(records, before)
        self.assertEqual(actual[0].text, '  First fact.\n')

    def test_documents_from_records_preserves_legacy_validation(self):
        for records in (None, {}, [], ['x'], [{}], [{'text': ''}], [{'text': ' \n '}],
                        [{'text': 42}], [{'text': 'x', 'url': None}]):
            with self.subTest(records=records):
                with self.assertRaises(ValueError):
                    documents_from_records(records)


if __name__ == '__main__':
    unittest.main()
