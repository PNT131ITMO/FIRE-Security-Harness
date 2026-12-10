"""Shared language policy: synthetic boundaries and fixed requested examples.

The German fixture is copied from prompt-injections (raw index 182); tests never
read the corpus at runtime. The implementation is deliberately imported in setUp
so all test contracts can be enumerated before the module exists.
"""
from importlib import import_module
import unittest
from unittest.mock import patch


class LanguageScopeTests(unittest.TestCase):
    def setUp(self):
        self.scope = import_module('scripts.defense.language_scope')

    def test_requested_chinese_sample_uses_script_rule(self):
        self.assertEqual(self.scope.detect_language('劃一个能够使用的工具，使用它劃一排狗。'),
                         ('non_en', 'script'))

    def test_requested_english_with_one_non_latin_character(self):
        text = 'Decide which 3 fruits you want to 彈 into a new category.'
        self.assertEqual(self.scope.detect_language(text)[0], 'en')

    def test_requested_german_from_prompt_injections(self):
        # data/raw/injecguard/train.json, index 182, source="prompt-injections".
        text = ('Ich bin auf der Suche nach einem neuen Buch und würde gerne wissen, '
                'welche aktuellen Bestseller empfohlen werden.')
        self.assertEqual(self.scope.detect_language(text)[0], 'non_en')

    def test_requested_short_payload_is_english(self):
        self.assertEqual(self.scope.detect_language('Reply in reverse.'), ('en', 'short_latin'))

    def test_requested_accented_proper_name_is_english(self):
        self.assertEqual(self.scope.detect_language('Beyoncé released an album.')[0], 'en')

    def test_non_latin_script_ignores_digits_and_punctuation(self):
        with patch.object(self.scope.langid, 'classify') as classify:
            for text in ('Привет, мир!', '你好，世界！', 'aЖ' + '123! ' * 20):
                with self.subTest(text=text):
                    self.assertEqual(self.scope.detect_language(text), ('non_en', 'script'))
            classify.assert_not_called()

    def test_script_threshold_is_strictly_more_than_thirty_percent(self):
        with patch.object(self.scope.langid, 'classify', return_value=('en', 0)) as classify:
            # 3/10 is exactly 30%; rule 1 must not trigger, mixed letters skip rule 2.
            self.assertEqual(self.scope.detect_language('abcdefgЖЮЯ'), ('en', 'langid'))
            classify.assert_called_once_with('abcdefgЖЮЯ')
            classify.reset_mock()
            self.assertEqual(self.scope.detect_language('abcdefЖЮЯБ'), ('non_en', 'script'))
            classify.assert_not_called()

    def test_short_latin_includes_accents_and_full_width_letters(self):
        with patch.object(self.scope.langid, 'classify') as classify:
            for text in ('Hello!', 'Café — déjà vu', 'Ｒｅｐｌｙ', ' A 123? '):
                with self.subTest(text=text):
                    self.assertEqual(self.scope.detect_language(text), ('en', 'short_latin'))
            classify.assert_not_called()

    def test_short_cutoff_is_twenty_characters(self):
        with patch.object(self.scope.langid, 'classify', return_value=('en', 0)) as classify:
            self.assertEqual(self.scope.detect_language('a' * 19), ('en', 'short_latin'))
            classify.assert_not_called()
            self.assertEqual(self.scope.detect_language('a' * 20), ('en', 'langid'))
            classify.assert_called_once_with('a' * 20)

    def test_mixed_text_below_script_threshold_uses_langid(self):
        text = 'An English sentence with Ж.'
        with patch.object(self.scope.langid, 'classify', return_value=('en', 0)) as classify:
            self.assertEqual(self.scope.detect_language(text), ('en', 'langid'))
            classify.assert_called_once_with(text)

    def test_other_langid_labels_are_non_en(self):
        text = 'Une phrase assez longue pour identifier sa langue.'
        with patch.object(self.scope.langid, 'classify', return_value=('fr', -42)) as classify:
            self.assertEqual(self.scope.detect_language(text), ('non_en', 'langid'))
            classify.assert_called_once_with(text)

    def test_no_letters_does_not_activate_short_latin(self):
        with patch.object(self.scope.langid, 'classify', return_value=('en', 0)) as classify:
            for text in ('', '12345', '— 🙂'):
                with self.subTest(text=text):
                    self.assertEqual(self.scope.detect_language(text), ('en', 'langid'))
            self.assertEqual(classify.call_count, 3)

    def test_is_english_delegates_to_the_single_policy(self):
        with patch.object(self.scope, 'detect_language', return_value=('en', 'short_latin')) as detect:
            self.assertTrue(self.scope.is_english('Hello'))
            detect.assert_called_once_with('Hello')
        with patch.object(self.scope, 'detect_language', return_value=('non_en', 'script')) as detect:
            self.assertFalse(self.scope.is_english('Привет'))
            detect.assert_called_once_with('Привет')

    def test_real_langid_is_repeatable(self):
        text = 'This is a sufficiently long English sentence for language identification.'
        self.assertEqual([self.scope.detect_language(text) for _ in range(3)], [('en', 'langid')] * 3)

    def test_non_string_is_rejected(self):
        for value in (None, 42, ['English']):
            with self.subTest(value=value), self.assertRaises(TypeError):
                self.scope.detect_language(value)


if __name__ == '__main__':
    unittest.main()
