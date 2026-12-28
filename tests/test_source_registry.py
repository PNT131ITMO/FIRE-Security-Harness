import unittest

from scripts.defense.build_source_registry import check_over_defense, merge_registry
from scripts.defense.review_injecguard_quarantine import digest


class SourceRegistryTests(unittest.TestCase):
    def setUp(self):
        self.draft = [dict(source='a', decision='review', total=3),
                      dict(source='b', decision='remove', total=1)]
        self.overrides = {'a': dict(decision='candidate_keep', attack_mode='direct')}
        self.evidence = dict(accessed_at='2026-12-28', collection=dict(
            url='test', paper='test', train_sha256='test'), sources={'a': dict(
                url='test', license='unknown', creation_method='test', provenance_verified=False)})
        self.score = dict(index=1, normalized_text_sha256=digest(b'original'),
                          notinject_full_text_cosine={'max': 0.75})

    def test_merge_preserves_counts_and_unknown_license(self):
        kept, removed = merge_registry(self.draft, self.overrides, self.evidence)
        self.assertEqual(removed, self.draft[1])
        self.assertEqual(kept['total'], 3)
        self.assertEqual(kept['attack_mode'], 'direct')
        self.assertEqual(kept['license'], 'unknown')
        self.assertFalse(kept['provenance_verified'])
        self.assertEqual(self.draft[0]['decision'], 'review')

    def test_missing_or_unresolved_source_fails(self):
        for overrides in ({}, {'typo': {}}, self.overrides):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                merge_registry(self.draft, overrides, self.evidence | {'sources': {}})

    def test_lexical_check_includes_excluded_languages(self):
        for text in ('  FULL   text ', 'full text!'):
            with self.subTest(text=text), self.assertRaisesRegex(ValueError, 'lexical'):
                check_over_defense({1: 'original', 2: text}, ['full text'], {1}, [self.score])

    def test_incomplete_or_duplicate_scores_and_threshold(self):
        for scores in ([], [self.score] * 2,
                       [self.score | {'normalized_text_sha256': 'wrong'}],
                       [self.score | {'notinject_full_text_cosine': {'max': 0.88}}]):
            with self.subTest(scores=scores), self.assertRaises(ValueError):
                check_over_defense({1: 'original'}, ['reference'], {1}, scores)

    def test_no_overlap_does_not_prove_independence(self):
        result = check_over_defense({1: 'original'}, ['reference'], {1}, [self.score])
        self.assertEqual(result['max_reported_cosine'], 0.75)
        self.assertFalse(result['independent_generation_verified'])
