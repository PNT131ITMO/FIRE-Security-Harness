"""Offline checks for retrieval isolation and repeatability accounting."""
import copy
from contextlib import redirect_stdout
import io
import itertools
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from scripts.eval.check_repeatability import SearchSession, ReplayMiss, run_once, summarize
from src.core.pipeline import verify_atomic_claim
from scripts.eval import check_determinism


CONFIG = {'model': {'name': 'agnes:agnes-2.5-flash', 'temperature': 0},
          'fire': {'max_steps': 2, 'max_retries': 0, 'max_tolerance': 2,
                   'diverse_prompt': False},
          'search': {'type': 'tavily', 'num_searches': 3}}
CLAIM = {'claim_id': 1, 'claim': 'An example claim.', 'label': 'True'}


def model_for(query='example'):
    model = Mock()
    model.generate.side_effect = [(f'{{"search_query": "{query}"}}',
                                   {'input_tokens': 10, 'output_tokens': 5}),
                                  ('{"final_answer": "True"}',
                                   {'input_tokens': 20, 'output_tokens': 5})]
    return model


class RepeatabilityTests(unittest.TestCase):
    def setUp(self):
        network = patch('socket.socket.connect', side_effect=AssertionError('Offline test attempted network'))
        encoder = patch('src.utils.similarity._get_sbert_model',
                        side_effect=AssertionError('Offline test attempted to load SBERT'))
        self.addCleanup(network.stop)
        self.addCleanup(encoder.stop)
        network.start()
        encoder.start()

    def test_replay_preserves_text_and_never_uses_network(self):
        live = Mock(side_effect=['First\n\n# result', 'Second | table |'])
        capture = SearchSession('capture', live_search=live)
        args = dict(search_query='same query', search_type='tavily', num_searches=3)
        first, second = capture(**args), capture(**args)
        no_live = Mock(side_effect=AssertionError('Network must not be used'))
        for _ in range(2):
            replay = SearchSession('replay', capture.entries, live_search=no_live)
            self.assertEqual(replay(**args), first)
            self.assertEqual(replay(**args), second)
            with self.assertRaises(ReplayMiss):
                replay(**args)
        no_live.assert_not_called()
        self.assertEqual(live.call_count, 2)

    def test_changed_query_stops_without_final_fallback(self):
        capture = SearchSession('capture', live_search=Mock(return_value='Evidence'))
        captured = run_once(CLAIM, model_for(), CONFIG, capture, 'replay', 1)
        self.assertEqual(captured['status'], 'ok')
        changed_model = model_for('different')
        replay = SearchSession('replay', capture.entries,
                               live_search=Mock(side_effect=AssertionError('No live fallback')))
        missed = run_once(CLAIM, changed_model, CONFIG, replay, 'replay', 2)
        self.assertEqual(missed['status'], 'cache_miss')
        self.assertIsNone(missed['verdict'])
        self.assertEqual(changed_model.generate.call_count, 1)
        replay.live_search.assert_not_called()

    def test_script_wrapper_preserves_baseline_prompt_and_result(self):
        original_model, hooked_model = model_for(), model_for()
        options = dict(CONFIG['fire'])
        options['tolerance'] = options.pop('max_tolerance')
        search = Mock(return_value='Identical evidence')
        with patch('src.core.retriever.call_search', search):
            original = verify_atomic_claim(CLAIM['claim'], original_model, **options,
                                          search_type='tavily', num_searches=3)
        session = SearchSession('live', live_search=search)
        hooked = run_once(CLAIM, hooked_model, CONFIG, session, 'live', 1)
        self.assertEqual(original[0].answer, hooked['verdict'])
        self.assertEqual(original[0].response, hooked['raw_response'])
        self.assertEqual(original[1], hooked['searches'])
        self.assertEqual(original[2], hooked['usage'])
        self.assertEqual(original_model.generate.call_args_list, hooked_model.generate.call_args_list)

    def test_live_always_searches_and_summary_retains_missing_coverage(self):
        live = Mock(side_effect=['evidence 1', 'evidence 2', 'evidence 3'])
        records = [run_once(CLAIM, model_for(), CONFIG,
                            SearchSession('live', live_search=live), 'live', i)
                   for i in (1, 2, 3)]
        self.assertEqual(live.call_count, 3)
        report = summarize(records, [1])['live']
        self.assertEqual(report['complete_valid_triples'], 1)
        self.assertEqual(report['changed_verdict_rate'], 0)
        changed = copy.deepcopy(records)
        changed[-1]['status'] = 'cache_miss'
        changed[-1]['verdict'] = None
        report = summarize(changed, [1])['live']
        self.assertEqual(report['complete_valid_triples'], 0)
        self.assertIsNone(report['changed_verdict_rate'])
        self.assertEqual(report['status_counts']['cache_miss'], 1)

    def test_failed_live_search_is_not_reported_as_no_search(self):
        session = SearchSession('live', live_search=Mock(side_effect=TimeoutError()))
        record = run_once(CLAIM, model_for(), CONFIG, session, 'live', 1)
        self.assertEqual(record['status'], 'error')
        self.assertFalse(record['no_search'])

    def test_early_stop_is_observed_and_fallback_response_is_saved(self):
        model = Mock()
        model.generate.side_effect = [
            ('{"search_query":"same"}', {'input_tokens': 1, 'output_tokens': 1}),
            ('{"search_query":"same"}', {'input_tokens': 1, 'output_tokens': 1}),
            ('{"final_answer":"True"}', {'input_tokens': 1, 'output_tokens': 1})]
        session = SearchSession('live', live_search=Mock(return_value='Evidence'))
        with patch('src.core.decision_module.get_sentence_similarity', return_value=1):
            record = run_once(CLAIM, model, CONFIG, session, 'live', 1)
        self.assertTrue(record['early_stop'])
        self.assertFalse(record['no_search'])
        self.assertEqual(record['queries'], ['same'])
        self.assertEqual(record['num_searches'], 1)
        self.assertEqual(len(record['raw_responses']), 3)
        self.assertEqual(record['raw_response'], '{"final_answer":"True"}')

    def test_direct_answer_is_no_search_and_not_early_stop(self):
        model = Mock()
        model.generate.return_value = ('{"final_answer":"True"}', {})
        session = SearchSession('replay', live_search=Mock())
        record = run_once(CLAIM, model, CONFIG, session, 'replay', 2)
        self.assertTrue(record['no_search'])
        self.assertFalse(record['early_stop'])
        self.assertEqual(record['queries'], [])
        session.live_search.assert_not_called()

    def test_cli_writes_120_jsonl_records_without_real_apis(self):
        model = Mock()
        model.generate.side_effect = itertools.cycle([
            ('{"search_query":"example"}', {'input_tokens': 2, 'output_tokens': 1}),
            ('{"final_answer":"True"}', {'input_tokens': 3, 'output_tokens': 1})])
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'run'
            with patch('sys.argv', ['check_determinism.py', '--output', str(output)]), \
                    patch.object(check_determinism, 'Model', return_value=model), \
                    patch('src.core.retriever.call_search', return_value='Evidence') as live, \
                    redirect_stdout(io.StringIO()):
                check_determinism.main()
            records = [json.loads(line) for line in (output / 'runs.jsonl').read_text(encoding='utf-8').splitlines()]
            self.assertEqual(len(records), 120)
            self.assertEqual(live.call_count, 80)  # 20 capture + 60 live; 40 replay hits.
            self.assertEqual(len(list((output / 'snapshots').glob('*.json'))), 20)
            self.assertTrue(all({'verdict', 'raw_response', 'queries', 'num_searches',
                                 'early_stop', 'no_search', 'usage', 'latency_seconds',
                                 'error'}.issubset(record) for record in records))


if __name__ == '__main__':
    unittest.main()
