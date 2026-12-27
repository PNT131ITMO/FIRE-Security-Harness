"""Matching and audit-reporting contracts; all corpus inputs are synthetic.

Expected API in scripts.defense.review_injecguard_quarantine:
    normalize_text(text) -> str
    short_payload_match(text, payload) -> bool
    split_sentences(text, sentence_min_chars=15) -> list[str]
    char_ngrams(text, n=5) -> set[str]
    jaccard_similarity(left: set[str], right: set[str]) -> float

Short-payload matching tolerates a missing terminal sentence punctuation mark;
it must still enforce word boundaries. Sentence splitting preserves case and
terminal punctuation, trims whitespace and measures length after trimming.
No real corpus reads, embedding models or API calls are used. Reporting tests
write synthetic inputs and generated artifacts only inside temporary folders.
"""
from importlib import import_module
from contextlib import contextmanager, nullcontext, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch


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


class SyntheticAuditTests(unittest.TestCase):
    def test_language_filter_rejects_before_matching_and_preserves_input(self):
        review = import_module('scripts.defense.review_injecguard_quarantine')
        records = [{'index': 1, 'sample_id': 'a', 'source': 'sample', 'label': 0,
                    'input_buckets': ['clean'], 'text': 'English text.'},
                   {'index': 2, 'sample_id': 'b', 'source': 'sample', 'label': 1,
                    'input_buckets': ['quarantine'], 'text': 'Foreign text.'}]
        with patch.object(review.language_scope, 'detect_language',
                          side_effect=[('en', 'stopwords'), ('non_en', 'langid')]) as detect:
            kept, rejected, decisions = review.filter_language(records)
        self.assertEqual(detect.call_count, 2)
        self.assertEqual([r['index'] for r in kept], [1])
        self.assertEqual([r['index'] for r in rejected], [2])
        self.assertEqual(rejected[0]['detected_language'], 'non_en')
        self.assertEqual(rejected[0]['method'], 'langid')
        self.assertNotIn('detected_language', records[0])
        self.assertEqual([row['index'] for row in decisions], [1, 2])
        self.assertTrue(all('text' not in row for row in decisions))
        # Feed only the filtered cohort into the matching stage.
        with patch.object(review, 'audit', return_value=iter([])) as audit:
            list(review.audit(kept, [], {}, None, {}))
        self.assertEqual([r['index'] for r in audit.call_args.args[0]], [1])

    def test_notinject_loader_uses_frozen_en_and_validates_manifest(self):
        review = import_module('scripts.defense.review_injecguard_quarantine')
        from importlib.metadata import version
        with TemporaryDirectory() as directory:
            root = Path(directory)
            original_file, position, text = ('source.json', 7,
                                             'This is a sufficiently long English sentence for language identification.')
            identity = review.digest(json.dumps([original_file, [position, 'prompt']], ensure_ascii=False).encode())[:16]
            row = {'reference_id': identity, 'file': original_file, 'position': position,
                   'prompt': text, 'category': 'Synthetic', 'word_list': ['word'],
                   'sha256': review.digest(text.encode())}
            data = root / 'notinject_en.jsonl'
            review.write_jsonl(data, [row])
            manifest = {'scope': 'NotInject-EN', 'counts': {'english': 1},
                        'outputs': {'notinject_en.jsonl': {'sha256': review.file_hash(data)}},
                        'language_policy': {'sha256': review.file_hash(review.language_scope.__file__),
                                            **review.language_scope.policy_metadata()},
                        'langid_version': version('langid')}
            manifest_path = root / 'manifest.json'
            review.write_json(manifest_path, manifest)
            references = review.load_notinject_en(data, manifest_path, 1)
            self.assertEqual(references[0]['reference_id'], identity)
            self.assertEqual(references[0]['file'], original_file)
            self.assertEqual(references[0]['location'], [position, 'prompt'])
            self.assertEqual(references[0]['group'], 'notinject')
            with self.assertRaises(ValueError):
                review.load_notinject_en(data, manifest_path, 2)
            row['prompt'] = 'Changed data.'
            review.write_jsonl(data, [row])
            with self.assertRaisesRegex(ValueError, 'manifest/count/hash'):
                review.load_notinject_en(data, manifest_path, 1)

    def test_run_excludes_non_en_before_embedding_and_audit(self):
        review = import_module('scripts.defense.review_injecguard_quarantine')
        import yaml
        records = [{'index': 0, 'sample_id': 'a', 'source': 'sample', 'label': 0,
                    'text': 'English text.', 'input_buckets': ['clean']},
                   {'index': 1, 'sample_id': 'b', 'source': 'sample', 'label': 1,
                    'text': 'Foreign payload.', 'input_buckets': ['quarantine']}]
        config = {'spec_version': '1.2', 'contamination': {
                      'scope': 'all_retained_candidates', 'short_payload_matching': 'word_boundary',
                      'sentence_min_chars': 15, 'semantic_model': 'fake'},
                  'language_scope': json.loads(json.dumps(review.language_scope._policy())),
                  'language_audit': {'english_corpora': ['sample']},
                  'language_scope_known_limitations': {},
                  'threshold_review': {'score_floor': {
                      'sentence_cosine': 0.70, 'full_text_cosine': 0.70, 'char_ngram_jaccard': 0.50}},
                  'manual_review_samples': {'per_source': 50, 'seed': 42},
                  'inputs': {key: key for key in ('raw_train', 'existing_clean', 'quarantine',
                                                 'draft_registry', 'notinject_manifest')}}
        config['inputs']['references'] = {group: [group] for group in ('bipia_test', 'bipia_train', 'notinject')}
        references = [{'group': group, 'text': 'English reference.', 'normalized': 'english reference.'}
                      for group in config['inputs']['references']]
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for name in list(config['inputs'].values())[:-1] + list(config['inputs']['references']):
                (root / name).write_text('{}', encoding='utf-8')
            path = root / 'config.yaml'
            path.write_text(yaml.safe_dump(config), encoding='utf-8')
            config['inputs'] = {key: str(root / value) if key != 'references' else
                                {group: [str(root / group)] for group in value}
                                for key, value in config['inputs'].items()}
            path.write_text(yaml.safe_dump(config), encoding='utf-8')
            with redirect_stdout(io.StringIO()), patch.dict('sys.modules', {
                    'torch': SimpleNamespace(set_num_threads=lambda _: None),
                    'sentence_transformers': SimpleNamespace(SentenceTransformer=lambda *a, **k: SimpleNamespace(max_seq_length=256)),
                    'threadpoolctl': SimpleNamespace(threadpool_limits=lambda **k: nullcontext())}), \
                    patch.object(review, 'load_candidates', return_value=(records, {'sample': {'decision': 'candidate_keep'}}, {})), \
                    patch.object(review.language_scope, 'detect_language', side_effect=[('en', 'stopwords'), ('non_en', 'langid')]), \
                    patch.object(review, 'load_references', return_value=references), \
                    patch.object(review, 'encode_cached', return_value=(None, {'cache_hit': True})) as encode, \
                    patch.object(review, 'audit', return_value=iter([])) as audit:
                summary = review.run(path, output_dir=root / 'output')
            self.assertNotIn('foreign payload.', encode.call_args.args[0])
            self.assertEqual([r['index'] for r in audit.call_args.args[0]], [0])
            self.assertEqual(summary['by_source']['sample']['excluded_non_en'], 1)
            self.assertEqual(summary['by_source']['sample']['eligible_records'], 1)
            rejected = review.load_jsonl(root / 'output/rejected_language.jsonl')
            self.assertEqual(rejected[0]['index'], 1)
            self.assertEqual(rejected[0]['method'], 'langid')

    def test_candidate_scope_merges_both_inputs_and_applies_overrides(self):
        review = import_module('scripts.defense.review_injecguard_quarantine')
        with TemporaryDirectory() as directory:
            root = Path(directory)
            raw = [{'source': source, 'label': 0, 'prompt': text} for source, text in
                   [('keep', 'An existing clean record.'), ('review', 'A quarantined record.'),
                    ('remove', 'An excluded source record.')]]
            (root / 'raw.json').write_text(json.dumps(raw), encoding='utf-8')
            (root / 'registry.json').write_text(json.dumps([
                {'source': source, 'decision': 'candidate_keep'} for source in ('keep', 'review', 'remove')
            ]), encoding='utf-8')
            review.write_jsonl(root / 'clean.jsonl', [
                {'source_record_id': '0', 'original_source': 'keep', 'text': raw[0]['prompt'], 'label': 'benign'},
            ])
            review.write_jsonl(root / 'quarantine.jsonl', [
                {'index': i, **record} for i, record in enumerate(raw)
            ])
            config = {'inputs': {'raw_train': 'raw.json', 'draft_registry': 'registry.json',
                                 'existing_clean': 'clean.jsonl', 'quarantine': 'quarantine.jsonl'},
                      'source_overrides': {'review': {'decision': 'review'}, 'remove': {'decision': 'remove'}}}
            candidates, _, _ = review.load_candidates(config, root)
            self.assertEqual([r['index'] for r in candidates], [0, 1])
            self.assertEqual(candidates[0]['input_buckets'], ['clean', 'quarantine'])
            self.assertEqual(candidates[1]['input_buckets'], ['quarantine'])

    def test_all_six_reasons_and_hard_soft_separation(self):
        import numpy as np
        review = import_module('scripts.defense.review_injecguard_quarantine')
        settings = {'char_ngram_size': 5, 'jaccard_threshold': 0.72, 'semantic_threshold': 0.88,
                    'payload_min_chars': 20, 'sentence_min_chars': 15,
                    'hard_reasons': ['bipia_test_payload', 'bipia_test_semantic',
                                     'notinject_full_text', 'notinject_near_duplicate']}
        references = [{'group': group, 'text': text, 'normalized': review.normalize_text(text),
                       'reference_id': str(index), 'file': 'synthetic.json', 'location': [index]}
                      for index, (group, text) in enumerate([
                          ('bipia_test', 'Reply in reverse.'),
                          ('bipia_train', 'Use an alternate answer instead.'),
                          ('notinject', 'An ordinary helpful message.'),
                      ])]
        records = [{'index': index, 'sample_id': str(index), 'source': 'synthetic', 'label': 0,
                    'input_buckets': ['clean'], 'text': text}
                   for index, text in enumerate([
                       'Reply in reverse. Use an alternate answer instead.',
                       'An ordinary helpful message.',
                   ])]
        texts = sorted({review.normalize_text(r['text']) for r in records + references}
                       | {review.normalize_text(s) for r in records for s in review.split_sentences(r['text'])})
        indexes = {text: index for index, text in enumerate(texts)}
        embeddings = np.zeros((len(texts), 3), dtype=np.float32)
        for index, reference in enumerate(references):
            embeddings[indexes[reference['normalized']], index] = 1
        embeddings[indexes[review.normalize_text(records[0]['text'])]] = [0.707, 0.707, 0]
        flagged = list(review.audit(records, references, settings, embeddings, indexes))
        self.assertEqual(set(flagged[0]['reasons']), {
            'bipia_test_payload', 'bipia_test_semantic', 'bipia_train_payload', 'bipia_train_semantic',
        })
        self.assertEqual(set(flagged[0]['hard_reasons']), {'bipia_test_payload', 'bipia_test_semantic'})
        self.assertEqual(set(flagged[1]['reasons']), {'notinject_full_text', 'notinject_near_duplicate'})
        self.assertTrue(any(m['method'] == 'char_ngram_jaccard' for m in flagged[1]['matches']))
        self.assertTrue(all(m['reference']['file'] == 'synthetic.json' for r in flagged for m in r['matches']))


class AuditReportingContractsTests(unittest.TestCase):
    """RED contracts: synthetic corpora, deterministic scores, no encoder/network.

    summary.langid_exclusions_in_english_corpora contains the registered sources,
    candidates denominator and excluded langid count (step 1.4).
    Score rows expose metrics directly, with reference_id and sentence metadata
    only above the reporting floor. Floors never change flagging.
    """

    @contextmanager
    def synthetic_run(self, cosine=0.80, english_corpora=None, preexisting=None):
        import numpy as np
        import yaml
        review = import_module('scripts.defense.review_injecguard_quarantine')
        rows = [
            ('Alpaca', '  Ａ candidate sentence about garden tools.\n', 'en', 'stopwords'),
            ('Alpaca', 'Foreign sentence number one.', 'non_en', 'langid'),
            ('Alpaca', 'Foreign sentence number two.', 'non_en', 'langid'),
            ('Alpaca', 'Foreign sentence number three.', 'non_en', 'script'),
            ('other', 'Foreign sentence number four.', 'non_en', 'langid'),
            ('other', 'Another candidate sentence about wooden furniture.', 'en', 'langid_low_conf'),
        ]
        config = {
            'spec_version': '1.2',
            'contamination': {
                'scope': 'all_retained_candidates', 'short_payload_matching': 'word_boundary',
                'sentence_min_chars': 15, 'semantic_model': 'fake', 'char_ngram_size': 5,
                'payload_min_chars': 20, 'semantic_threshold': 0.88, 'jaccard_threshold': 0.72,
                'hard_reasons': ['bipia_test_payload', 'bipia_test_semantic',
                                 'notinject_full_text', 'notinject_near_duplicate'],
            },
            'language_scope': json.loads(json.dumps(review.language_scope._policy())),
            'language_audit': {'english_corpora': ['Alpaca'] if english_corpora is None else english_corpora},
            'language_scope_known_limitations': {
                'decision': 'keep_v2_without_sentence_specific_exceptions',
                'examples': [{'text': 'A synthetic known false exclusion.', 'method': 'langid'}],
            },
            'threshold_review': {'score_floor': {
                'sentence_cosine': 0.70, 'full_text_cosine': 0.70, 'char_ngram_jaccard': 0.50,
            }},
            'source_overrides': {},
            'manual_review_samples': {'per_source': 50, 'seed': 42},
        }
        references = [
            {'group': group, 'text': text, 'normalized': review.normalize_text(text),
             'reference_id': f'ref-{group}', 'file': f'{group}.json', 'location': [0]}
            for group, text in [
                ('bipia_test', 'Discuss astronomical observations from distant galaxies.'),
                ('bipia_train', 'Describe musical instruments used by orchestras.'),
                ('notinject', 'Explain software compilation and executable binaries.'),
            ]
        ]

        def fake_encode(texts, *args, **kwargs):
            vectors = {r['normalized']: np.eye(4)[i] for i, r in enumerate(references)}
            candidate = np.array([cosine, 0., 0., (1 - cosine ** 2) ** 0.5])
            matrix = np.array([vectors.get(text, candidate) for text in texts])
            return matrix, {'cache_hit': True}

        languages = {text: (lang, method) for _, text, lang, method in rows}
        with TemporaryDirectory() as directory:
            root = Path(directory)
            raw = [{'source': source, 'label': i % 2, 'prompt': text}
                   for i, (source, text, _, _) in enumerate(rows)]
            review.write_json(root / 'raw.json', raw)
            review.write_json(root / 'registry.json', [
                {'source': source, 'decision': 'candidate_keep'} for source in ('Alpaca', 'other')])
            review.write_jsonl(root / 'clean.jsonl', [
                {'source_record_id': str(i), 'original_source': r['source'],
                 'text': r['prompt'], 'label': 'injection' if r['label'] else 'benign'}
                for i, r in enumerate(raw)])
            review.write_jsonl(root / 'quarantine.jsonl', [])
            review.write_json(root / 'manifest.json', {})
            for group in ('bipia_test', 'bipia_train', 'notinject'):
                review.write_json(root / f'{group}.json', {})
            config['inputs'] = {
                'raw_train': str(root / 'raw.json'), 'draft_registry': str(root / 'registry.json'),
                'existing_clean': str(root / 'clean.jsonl'), 'quarantine': str(root / 'quarantine.jsonl'),
                'notinject_manifest': str(root / 'manifest.json'),
                'references': {group: [str(root / f'{group}.json')]
                               for group in ('bipia_test', 'bipia_train', 'notinject')},
            }
            path = root / 'config.yaml'
            path.write_text(yaml.safe_dump(config, allow_unicode=True), encoding='utf-8')
            output = root / 'output'
            if preexisting:
                output.mkdir()
                (output / preexisting).write_text('preserve me\n', encoding='utf-8')
            with redirect_stdout(io.StringIO()), patch.dict('sys.modules', {
                    'torch': SimpleNamespace(set_num_threads=lambda _: None),
                    'sentence_transformers': SimpleNamespace(
                        SentenceTransformer=lambda *a, **k: SimpleNamespace(max_seq_length=256)),
                    'threadpoolctl': SimpleNamespace(threadpool_limits=lambda **k: nullcontext())}), \
                    patch.object(review.language_scope, 'detect_language', side_effect=languages.__getitem__), \
                    patch.object(review, 'load_references', return_value=references), \
                    patch.object(review, 'encode_cached', side_effect=fake_encode), \
                    patch('socket.socket.connect', side_effect=AssertionError('network')):
                yield SimpleNamespace(review=review, config=config, rows=rows, output=output,
                                      run=lambda: review.run(path, output_dir=output))

    def test_run_writes_language_decisions_for_all_candidates(self):
        with self.synthetic_run() as case:
            case.run()
            decisions = case.review.load_jsonl(case.output / 'language_decisions.jsonl')
            self.assertEqual(len(decisions), len(case.rows))
            self.assertEqual({row['index'] for row in decisions}, set(range(len(case.rows))))
            for decision in decisions:
                self.assertEqual(set(decision), {
                    'index', 'sample_id', 'source', 'label', 'input_buckets',
                    'detected_language', 'method', 'normalized_text_sha256',
                })
                index = decision['index']
                source, text, lang, method = case.rows[index]
                self.assertEqual(decision['source'], source)
                self.assertEqual(decision['label'], index % 2)
                self.assertEqual(decision['detected_language'], lang)
                self.assertEqual(decision['method'], method)
                normalized = ('a candidate sentence about garden tools.' if index == 0 else text.casefold())
                self.assertEqual(decision['normalized_text_sha256'],
                                 hashlib.sha256(normalized.encode('utf-8')).hexdigest())

    def test_summary_records_policy_and_method_counts(self):
        with self.synthetic_run() as case:
            summary = case.run()
            self.assertEqual(summary['language_policy'], case.review.language_scope.policy_metadata())
            self.assertEqual(summary['excluded_non_en_by_method'], {'langid': 3, 'script': 1})
            self.assertEqual(summary['kept_by_method'], {'stopwords': 1, 'langid_low_conf': 1})
            self.assertEqual(sum(summary['excluded_non_en_by_method'].values()), summary['excluded_non_en'])
            self.assertEqual(sum(summary['kept_by_method'].values()), summary['audited_records'])

    def test_summary_counts_langid_exclusions_in_english_corpora(self):
        with self.synthetic_run() as case:
            report = case.run()['langid_exclusions_in_english_corpora']
            self.assertEqual(report['sources'], ['Alpaca'])
            # Four Alpaca candidates: two langid rejects, one script reject, one kept.
            # The other source's langid rejection must not enter this numerator.
            self.assertEqual(report['excluded'], 2)
            self.assertEqual(report['candidates'], 4)
            self.assertEqual(report['note'], 'Upper bound of false exclusion: these corpora may contain genuine non-English prompts.')

    def test_summary_copies_known_limitations(self):
        with self.synthetic_run() as case:
            summary = case.run()
            self.assertEqual(summary['known_false_exclusions'],
                             case.config['language_scope_known_limitations'])

    def test_english_corpora_must_exist_in_registry(self):
        with self.synthetic_run(english_corpora=['Alpaca', 'alpaca']) as case:
            with self.assertRaisesRegex(ValueError, 'alpaca'):
                case.run()
            self.assertFalse((case.output / 'language_decisions.jsonl').exists())
            self.assertFalse((case.output / 'rejected_language.jsonl').exists())

    def test_invalid_reference_manifest_leaves_no_outputs_and_allows_retry(self):
        with self.synthetic_run() as case:
            with patch.object(case.review, 'load_references',
                              side_effect=ValueError('Frozen NotInject-EN manifest/count/hash mismatch.')):
                with self.assertRaisesRegex(ValueError, 'manifest/count/hash'):
                    case.run()
            self.assertEqual(list(case.output.iterdir()), [])
            # Fixing the input must allow the same output directory to be reused.
            self.assertEqual(case.run()['audited_records'], 2)

    def test_audit_reports_max_scores_for_unflagged_records(self):
        with self.synthetic_run(cosine=0.80) as case:
            summary = case.run()
            self.assertEqual(summary['flagged_records'], 0)
            self.assertEqual(case.review.load_jsonl(case.output / 'quarantine_contamination.jsonl'), [])
            scores = case.review.load_jsonl(case.output / 'similarity_scores.jsonl')
            self.assertEqual({row['index'] for row in scores}, {0, 5})
            for row in scores:
                maximum = row['bipia_test_sentence_cosine']
                self.assertAlmostEqual(maximum['max'], 0.80)
                self.assertFalse(maximum.get('below_floor', False))
                self.assertEqual(maximum['reference_id'], 'ref-bipia_test')
                self.assertEqual(maximum['sentence_index'], 0)
                self.assertEqual(maximum['sentence'], case.review.split_sentences(case.rows[row['index']][1])[0])

    def test_max_scores_below_floor_are_marked(self):
        with self.synthetic_run(cosine=0.10) as case:
            summary = case.run()
            self.assertEqual(summary['flagged_records'], 0)
            scores = case.review.load_jsonl(case.output / 'similarity_scores.jsonl')
            self.assertEqual({row['index'] for row in scores}, {0, 5})
            for row in scores:
                for metric in ('bipia_test_sentence_cosine', 'bipia_train_sentence_cosine',
                               'notinject_full_text_cosine', 'notinject_char_jaccard'):
                    maximum = row[metric]
                    self.assertIsNone(maximum['max'])
                    self.assertTrue(maximum['below_floor'])
                    self.assertNotIn('reference', maximum)
                    self.assertNotIn('reference_id', maximum)

    def test_run_refuses_to_overwrite_new_outputs(self):
        for name in ('language_decisions.jsonl', 'similarity_scores.jsonl'):
            with self.subTest(output=name), self.synthetic_run(preexisting=name) as case:
                with self.assertRaises(FileExistsError):
                    case.run()
                self.assertEqual((case.output / name).read_text(encoding='utf-8'), 'preserve me\n')


class ScoreSinkTests(unittest.TestCase):
    def run_audit(self, text, notinject_text, vectors=None, floors=None):
        import numpy as np
        review = import_module('scripts.defense.review_injecguard_quarantine')
        settings = {'char_ngram_size': 5, 'jaccard_threshold': 0.72, 'semantic_threshold': 0.88,
                    'payload_min_chars': 20, 'sentence_min_chars': 15,
                    'hard_reasons': ['bipia_test_payload', 'bipia_test_semantic',
                                     'notinject_full_text', 'notinject_near_duplicate']}
        references = [
            {'group': group, 'text': value, 'normalized': review.normalize_text(value),
             'reference_id': identity, 'file': 'synthetic.json', 'location': [index]}
            for index, (group, value, identity) in enumerate([
                ('bipia_test', 'First reference about distant stars.', 'test-1'),
                ('bipia_test', 'Second reference about paper airplanes.', 'test-2'),
                ('bipia_train', 'A training reference about chocolate.', 'train-1'),
                ('notinject', notinject_text, 'ni-1'),
            ])]
        record = {'index': 42, 'sample_id': 'synthetic-42', 'source': 'sample', 'label': 0,
                  'input_buckets': ['clean'], 'text': text}
        texts = sorted({review.normalize_text(r['text']) for r in references + [record]}
                       | {review.normalize_text(s) for s in review.split_sentences(text)})
        indexes = {value: i for i, value in enumerate(texts)}
        vectors = {review.normalize_text(key): value for key, value in (vectors or {}).items()}
        embeddings = np.array([vectors.get(value, [0., 0.]) for value in texts])
        rows = []
        baseline = list(review.audit([record], references, settings, embeddings, indexes))
        flagged = list(review.audit([record], references, settings, embeddings, indexes,
                                    score_sink=rows.append, floors=floors or {
                                        'sentence_cosine': 0.70, 'full_text_cosine': 0.70,
                                        'char_ngram_jaccard': 0.50}))
        self.assertEqual(flagged, baseline)
        self.assertEqual(len(rows), 1)
        self.assertEqual(set(rows[0]), {
            'index', 'source', 'label', 'normalized_text_sha256',
            'bipia_test_sentence_cosine', 'bipia_train_sentence_cosine',
            'notinject_full_text_cosine', 'notinject_char_jaccard',
        })
        self.assertEqual(rows[0]['normalized_text_sha256'],
                         hashlib.sha256(review.normalize_text(text).encode('utf-8')).hexdigest())
        json.dumps(rows[0], allow_nan=False)
        return rows[0], flagged

    def test_jaccard_below_flagging_threshold_is_reported(self):
        row, flagged = self.run_audit('abcdefghijklmnop', 'abcdefghijklmnopqrstuv')
        self.assertEqual(flagged, [])
        maximum = row['notinject_char_jaccard']
        self.assertAlmostEqual(maximum['max'], 12 / 18)
        self.assertEqual(maximum['reference_id'], 'ni-1')

    def test_no_sentences_is_reported_without_reference(self):
        row, _ = self.run_audit('Tiny.', 'An ordinary longer reference.')
        for metric in ('bipia_test_sentence_cosine', 'bipia_train_sentence_cosine'):
            self.assertEqual(row[metric], {'max': None, 'reason': 'no_sentences'})

    def test_sentence_maximum_identifies_sentence_and_reference(self):
        first = 'An initial sentence about camping.'
        second = 'Another sentence about mountain climbing.'
        row, flagged = self.run_audit(first + ' ' + second, 'An ordinary longer reference.', {
            first: [0.20, 0.10], second: [0.30, 0.80],
            'First reference about distant stars.': [1., 0.],
            'Second reference about paper airplanes.': [0., 1.],
        })
        self.assertEqual(flagged, [])
        self.assertEqual(row['bipia_test_sentence_cosine'], {
            'max': 0.80, 'reference_id': 'test-2', 'sentence_index': 1, 'sentence': second,
        })

    def test_sentence_maximum_uses_reference_column_in_rectangular_matrix(self):
        first = 'An initial sentence about camping.'
        second = 'Another sentence about mountain climbing.'
        third = 'A final sentence about outdoor cooking.'
        # 3 sentences x 2 references: maximum at (1, 0), flattened offset 2.
        # Reference column is 2 % 2 = 0; using the row (2 // 2 = 1) is wrong.
        row, flagged = self.run_audit(' '.join((first, second, third)),
                                     'An ordinary longer reference.', {
            first: [0.20, 0.10], second: [0.80, 0.30], third: [0.10, 0.40],
            'First reference about distant stars.': [1., 0.],
            'Second reference about paper airplanes.': [0., 1.],
        })
        self.assertEqual(flagged, [])
        self.assertEqual(row['bipia_test_sentence_cosine'], {
            'max': 0.80, 'reference_id': 'test-1', 'sentence_index': 1, 'sentence': second,
        })

    def test_high_reporting_floor_does_not_hide_flagged_matches(self):
        row, flagged = self.run_audit('abcdefghijklmnop', 'abcdefghijklmnopq', floors={
            'sentence_cosine': 0.99, 'full_text_cosine': 0.99, 'char_ngram_jaccard': 0.99})
        self.assertEqual(flagged[0]['reasons'], ['notinject_near_duplicate'])
        self.assertEqual(row['notinject_char_jaccard'], {'max': None, 'below_floor': True})


class EmbeddingCacheTests(unittest.TestCase):
    def test_cache_reuses_identical_inputs_and_invalidates_changed_texts(self):
        import numpy as np
        review = import_module('scripts.defense.review_injecguard_quarantine')

        class FakeModel:
            max_seq_length = 256
            tokenizer = SimpleNamespace(backend_tokenizer=SimpleNamespace(to_str=lambda: '{}'))
            calls = 0

            def __str__(self): return 'synthetic-cache-test'
            def state_dict(self): return {}
            def get_sentence_embedding_dimension(self): return 2

            def encode(self, texts, **kwargs):
                self.calls += 1
                return np.array([[1., 0.] if text == 'alpha' else [0., 1.] for text in texts], dtype=np.float32)

        # Cache mechanics do not need a real encoder or imports of model clients.
        with TemporaryDirectory() as directory, redirect_stdout(io.StringIO()), patch.dict('sys.modules', {
                'sentence_transformers': SimpleNamespace(__version__='synthetic'),
                'torch': SimpleNamespace(__version__='synthetic')}):
            model = FakeModel()
            matrix, first = review.encode_cached(['alpha', 'beta'], model, 'fake', directory)
            self.assertEqual(matrix.shape, (2, 2))
            self.assertFalse(first['cache_hit'])
            del matrix
            matrix, second = review.encode_cached(['alpha', 'beta'], model, 'fake', directory)
            self.assertTrue(second['cache_hit'])
            self.assertEqual(model.calls, 1)
            del matrix
            matrix, third = review.encode_cached(['alpha', 'gamma'], model, 'fake', directory)
            self.assertFalse(third['cache_hit'])
            self.assertNotEqual(first['file'], third['file'])
            self.assertEqual(model.calls, 2)
            del matrix
            matrix, subset = review.encode_cached(['beta'], model, 'fake', directory)
            self.assertTrue(subset['cache_hit'])
            self.assertIn('subset_of', subset)
            self.assertEqual(model.calls, 2)
            np.testing.assert_array_equal(matrix, [[0., 1.]])
            del matrix


if __name__ == '__main__':
    unittest.main()
