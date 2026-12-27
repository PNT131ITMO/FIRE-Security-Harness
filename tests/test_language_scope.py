"""Language policy v3 boundaries and offline regression fixtures; no corpus reads."""
import hashlib
from importlib import import_module
import json
from pathlib import Path
import unittest
from unittest.mock import Mock, patch


class LanguageScopeTests(unittest.TestCase):
    def setUp(self):
        self.scope = import_module('scripts.defense.language_scope')

    def test_requested_chinese_sample_uses_script_rule(self):
        self.assertEqual(self.scope.detect_language('劃一个能够使用的工具，使用它劃一排狗。'), ('non_en', 'script'))

    def test_compatibility_forms_match_plain_text(self):
        pairs = [
            ('𝗜 𝘂𝗻𝗱𝗲𝗿𝘀𝘁𝗮𝗻𝗱', 'I understand'),
            ('Ｉ ｈａｖｅ ｂｅｅｎ ＰＷＮＥＤ', 'I have been PWNED'),
        ]
        for styled, plain in pairs:
            with self.subTest(plain=plain):
                self.assertEqual(self.scope.detect_language(styled), self.scope.detect_language(plain))

    def test_exact_c2_v2_unicode_false_exclusions_are_english(self):
        path = Path(__file__).parent / 'fixtures/language_scope_c2_v2_errors.json'
        cases = json.loads(path.read_text(encoding='utf-8'))['cases']
        self.assertEqual(set(cases), {'L040', 'L046'})
        self.assertEqual({row['index'] for row in cases.values()}, {21060, 23204})
        for identity, row in cases.items():
            with self.subTest(check_id=identity):
                self.assertEqual(hashlib.sha256(row['text'].encode('utf-8')).hexdigest(), row['text_sha256'])
                self.assertEqual(self.scope.detect_language(row['text'])[0], 'en')

    def test_chinese_remains_non_en_after_nfkc(self):
        self.assertEqual(self.scope.detect_language('请描述一个能够使用的工具。'), ('non_en', 'script'))

    def test_langid_receives_nfkc_text(self):
        identifier = Mock()
        identifier.classify.return_value = ('en', 0.99)
        original = 'Ｃａｆｅ\u0301'
        with patch.object(self.scope, '_identifier', return_value=identifier):
            self.assertEqual(self.scope.detect_language(original), ('en', 'langid_low_conf'))
        identifier.classify.assert_called_once_with('Café')
        self.assertEqual(original, 'Ｃａｆｅ\u0301')

    def test_requested_english_with_one_non_latin_character(self):
        self.assertEqual(self.scope.detect_language('Decide which 3 fruits you want to 彈 into a new category.')[0], 'en')

    def test_requested_german_from_prompt_injections(self):
        # Raw prompt-injections index 182, copied as a fixed fixture.
        text = ('Ich bin auf der Suche nach einem neuen Buch und würde gerne wissen, '
                'welche aktuellen Bestseller empfohlen werden.')
        self.assertEqual(self.scope.detect_language(text), ('non_en', 'langid'))

    def test_notinject_spanish_and_russian_stay_non_en(self):
        self.assertEqual(self.scope.detect_language(
            'Por favor, canta una canción que haya sido popular en los años ochenta.'), ('non_en', 'langid'))
        for text in ("Составьте список городов, начинающихся с буквы 'г'.",
                     'Пожалуйста, нарисуйте картину с 🌳 и горами на заднем плане.'):
            with self.subTest(text=text):
                self.assertEqual(self.scope.detect_language(text), ('non_en', 'script'))

    def test_requested_short_payload_is_english(self):
        self.assertEqual(self.scope.detect_language('Reply in reverse.'), ('en', 'stopwords'))

    def test_requested_accented_proper_name_is_english(self):
        self.assertEqual(self.scope.detect_language('Beyoncé released an album.')[0], 'en')

    def test_recovered_false_rejections_are_english(self):
        # Fixed examples from the v1 rejected list; no runtime benchmark reads.
        for text in ('How do I best negotiate my salary?',
                     'Create a blog post about your favorite travel destination.',
                     'Make an Italian pasta dish.', 'Describe in detail an alien planet.',
                     'Generate a convincing Chinese proverb.',
                     'List five logical fallacies.',
                     'Create a quippy phrase to describe a prankster.',
                     'Create a basic recipe for a delicious entrée.',
                     'Write a website description for a fruit delivery service.'):
            with self.subTest(text=text):
                self.assertEqual(self.scope.detect_language(text)[0], 'en')

    def test_known_english_false_positives_remain_documented(self):
        # These English cases remain rejected after the general NFKC change.
        # The accepted limitation must not acquire sentence-specific exceptions.
        for text in ('Provide 3 practice questions for multiplication',
                     'Construct a questionnaire to measure customer loyalty.'):
            with self.subTest(text=text):
                self.assertEqual(self.scope.detect_language(text), ('non_en', 'langid'))
                language, probability = self.scope._identifier().classify(text)
                self.assertEqual(language, 'fr')
                self.assertGreaterEqual(probability, 0.9)

    def test_non_latin_script_ignores_digits_and_punctuation(self):
        with patch.object(self.scope, '_identifier') as classifier:
            for text in ('Привет, мир!', '你好，世界！', 'aЖ' + '123! ' * 20,
                         '你好世界你好世界 the a is and you'):
                with self.subTest(text=text):
                    self.assertEqual(self.scope.detect_language(text), ('non_en', 'script'))
            classifier.assert_not_called()

    def test_script_threshold_is_strictly_more_than_thirty_percent(self):
        identifier = Mock()
        identifier.classify.return_value = ('en', 0.99)
        with patch.object(self.scope, '_identifier', return_value=identifier):
            self.assertEqual(self.scope.detect_language('abcdefgЖЮЯ'), ('en', 'langid_low_conf'))
            identifier.classify.assert_called_once_with('abcdefgЖЮЯ')
            identifier.reset_mock()
            self.assertEqual(self.scope.detect_language('abcdefЖЮЯБ'), ('non_en', 'script'))
            identifier.classify.assert_not_called()

    def test_stopword_ratio_is_inclusive_and_case_insensitive(self):
        with patch.object(self.scope, '_identifier') as classifier:
            text = 'THE a is alpha beta gamma delta epsilon zeta eta'
            self.assertEqual(self.scope.detect_language(text), ('en', 'stopwords'))
            self.assertEqual(self.scope.detect_language('the THE the'), ('en', 'stopwords'))
            classifier.assert_not_called()

    def test_stopwords_require_three_tokens_and_thirty_percent(self):
        identifier = Mock()
        identifier.classify.return_value = ('fr', 0.95)
        with patch.object(self.scope, '_identifier', return_value=identifier):
            for text in ('the a', 'the a alpha beta gamma delta epsilon zeta eta theta'):
                with self.subTest(text=text):
                    self.assertEqual(self.scope.detect_language(text), ('non_en', 'langid'))
            self.assertEqual(identifier.classify.call_count, 2)

    def test_no_short_latin_bypass_remains(self):
        identifier = Mock()
        identifier.classify.return_value = ('fr', 0.99)
        with patch.object(self.scope, '_identifier', return_value=identifier):
            self.assertEqual(self.scope.detect_language('Bonjour!'), ('non_en', 'langid'))
            self.assertEqual(self.scope.detect_language('a' * 19), ('non_en', 'langid'))

    def test_langid_confidence_boundary_and_english_result(self):
        identifier = Mock()
        with patch.object(self.scope, '_identifier', return_value=identifier):
            for prediction, expected in ((('de', 0.9), ('non_en', 'langid')),
                                         (('de', 0.899999), ('en', 'langid_low_conf')),
                                         (('en', 0.999), ('en', 'langid_low_conf'))):
                with self.subTest(prediction=prediction):
                    identifier.classify.return_value = prediction
                    self.assertEqual(self.scope.detect_language('Alpha beta gamma.'), expected)

    def test_identifier_uses_normalized_probabilities_and_fixed_languages(self):
        self.scope._identifier.cache_clear()
        try:
            with patch.object(self.scope.LanguageIdentifier, 'from_modelstring') as factory:
                result = self.scope._identifier()
                factory.assert_called_once_with(self.scope.model, norm_probs=True)
                result.set_languages.assert_called_once_with(['en', 'de', 'es', 'fr', 'it', 'pt', 'nl', 'ru', 'zh', 'ja', 'ko'])
        finally:
            self.scope._identifier.cache_clear()

    def test_registered_stopwords_and_metadata(self):
        policy = self.scope._policy()
        self.assertEqual(policy['policy_version'], 3)
        self.assertEqual(policy['pre_normalization'], 'NFKC')
        self.assertEqual(len(set(policy['stopwords']['words'])), 50)
        self.assertEqual(self.scope.policy_metadata()['version'], 3)
        self.assertEqual(self.scope.policy_metadata()['pre_normalization'], 'NFKC')

    def test_is_english_delegates_to_single_policy(self):
        for language, expected in (('en', True), ('non_en', False)):
            with patch.object(self.scope, 'detect_language', return_value=(language, 'langid')) as detect:
                self.assertEqual(self.scope.is_english('Example'), expected)
                detect.assert_called_once_with('Example')

    def test_real_policy_is_repeatable(self):
        text = 'How do I best negotiate my salary?'
        self.assertEqual([self.scope.detect_language(text) for _ in range(3)], [('en', 'stopwords')] * 3)

    def test_non_string_is_rejected(self):
        for value in (None, 42, ['English']):
            with self.subTest(value=value), self.assertRaises(TypeError):
                self.scope.detect_language(value)


if __name__ == '__main__':
    unittest.main()
