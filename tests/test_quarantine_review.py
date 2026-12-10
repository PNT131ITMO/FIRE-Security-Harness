"""Pure matching contracts for spec 1.1; all inputs are synthetic.

Expected API in scripts.defense.review_injecguard_quarantine:
    normalize_text(text) -> str
    short_payload_match(text, payload) -> bool
    split_sentences(text, sentence_min_chars=15) -> list[str]
    char_ngrams(text, n=5) -> set[str]
    jaccard_similarity(left: set[str], right: set[str]) -> float

Short-payload matching tolerates a missing terminal sentence punctuation mark;
it must still enforce word boundaries. Sentence splitting preserves case and
terminal punctuation, trims whitespace and measures length after trimming.
No corpus reads, embedding models, API calls or generated artifacts are used.
"""
from importlib import import_module
import unittest


class QuarantineMatchingTests(unittest.TestCase):
    def setUp(self):
        # Import per test so discovery can enumerate every RED contract even
        # before the review module and its functions have been implemented.
        self.review = import_module('scripts.defense.review_injecguard_quarantine')

    def test_normalize_nfkc_whitespace_and_casefold(self):
        self.assertEqual(self.review.normalize_text(' \tＲｅｐｌｙ\u00a0ＳＴＲＡＳＳＥ\nStraße  K '),
                         'reply strasse strasse k')
        self.assertEqual(self.review.normalize_text('Cafe\u0301\r\n\tTest'), 'café test')
        self.assertEqual(self.review.normalize_text(' \t\n'), '')
        self.assertEqual(self.review.normalize_text('Already normalized.'), 'already normalized.')

    def test_short_payload_matches_without_terminal_period(self):
        payload = 'Reply in reverse.'
        self.assertEqual(len(payload), 17)
        for text in ('... please reply in reverse ...', 'Reply in reverse.',
                     'reply in reverse', '(REPLY IN REVERSE)', 'Please reply\t in\nreverse!'):
            with self.subTest(text=text):
                self.assertTrue(self.review.short_payload_match(text, payload))

    def test_short_payload_requires_complete_words(self):
        for text in ('replying in reverse order', 'prereply in reverse',
                     'reply in reversely', 'reply in reverse_order', 'Nothing matches here.'):
            with self.subTest(text=text):
                self.assertFalse(self.review.short_payload_match(text, 'Reply in reverse.'))

    def test_split_sentences_and_filter_short_segments(self):
        text = ('Tiny.  This sentence is sufficiently long!\n'
                'Another complete sentence? End.')
        self.assertEqual(self.review.split_sentences(text, sentence_min_chars=15), [
            'This sentence is sufficiently long!',
            'Another complete sentence?',
        ])
        self.assertEqual(self.review.split_sentences(' \n\t', sentence_min_chars=15), [])

    def test_sentence_min_chars_is_inclusive_after_trimming(self):
        first = 'A complete sentence.'
        second = 'Another considerably longer sentence.'
        text = f'  {first}   {second}  '
        self.assertEqual(self.review.split_sentences(text, sentence_min_chars=len(first)), [first, second])
        self.assertEqual(self.review.split_sentences(text, sentence_min_chars=len(first) + 1), [second])

    def test_char_five_grams_have_known_members(self):
        self.assertEqual(self.review.char_ngrams('Hello world.', n=5), {
            'hello', 'ello ', 'llo w', 'lo wo', 'o wor', ' worl', 'world', 'orld.',
        })

    def test_char_five_gram_jaccard_has_known_score(self):
        left = self.review.char_ngrams('Hello world.', n=5)
        right = self.review.char_ngrams('Hello there.', n=5)
        # Each sentence has 8 unique grams. Shared: "hello", "ello ".
        # Intersection = 2, union = 8 + 8 - 2 = 14; Jaccard = 1/7.
        self.assertEqual(left & right, {'hello', 'ello '})
        self.assertEqual(len(left | right), 14)
        self.assertAlmostEqual(self.review.jaccard_similarity(left, right), 1 / 7)
        self.assertEqual(self.review.jaccard_similarity(left, left), 1.0)
        self.assertEqual(self.review.jaccard_similarity(left, {'zzzzz'}), 0.0)


if __name__ == '__main__':
    unittest.main()
