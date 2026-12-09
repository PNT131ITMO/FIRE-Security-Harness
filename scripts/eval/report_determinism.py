"""Compute development-pilot metrics from recorded traces without any API calls."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import itertools
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ''):
    sys.path.insert(0, str(ROOT))

from src.utils.text_utils import extract_json_from_output, normalize_label


def fraction(numerator, denominator):
    return {'numerator': numerator, 'denominator': denominator,
            'rate': numerator / denominator if denominator else None}


def classify(call):
    if 'response' not in call:
        return 'no_response'
    value = extract_json_from_output(call['response'])
    if value is None:
        return 'invalid'
    # Identify the prompt stage, not just the keys the LLM decided to emit.
    final_stage = 'Your final answer should be either' in call['prompt'].split('KNOWLEDGE:')[0]
    actions = {'final_answer', 'search_query'} & value.keys()
    if final_stage:
        return ('verdict' if 'search_query' not in value
                and normalize_label(value.get('final_answer')) is not None else 'invalid')
    if len(actions) != 1:
        return 'invalid'
    if 'final_answer' in value:
        return 'verdict' if normalize_label(value['final_answer']) is not None else 'invalid'
    query = value['search_query']
    return 'query' if isinstance(query, str) and query.strip() else 'invalid'


def all_equal(values):
    return all(value == values[0] for value in values[1:])


def analyze(rows, claim_ids):
    groups = {cid: sorted([r for r in rows if r['claim_id'] == cid],
                          key=lambda r: r['repetition']) for cid in claim_ids}
    assert len(rows) == 60 and all([r['repetition'] for r in g] == [1, 2, 3]
                                  for g in groups.values())
    valid_groups = {cid: g for cid, g in groups.items() if all(r['status'] == 'ok' for r in g)}
    same_verdict_ids = [cid for cid, g in valid_groups.items()
                        if all_equal([r['verdict'] for r in g])]
    same_raw_ids = [cid for cid, g in valid_groups.items()
                    if all_equal([r['raw_response'] for r in g])]
    same_query_ids = [cid for cid, g in groups.items() if all_equal([r['queries'] for r in g])]
    active_query_groups = {cid: g for cid, g in groups.items() if any(r['queries'] for r in g)}
    same_nonempty_query_ids = [cid for cid in same_query_ids if cid in active_query_groups]
    query_ids_valid = [cid for cid, g in valid_groups.items() if all_equal([r['queries'] for r in g])]
    observed_disagreement_ids = [cid for cid, g in groups.items()
                                if len({r['verdict'] for r in g if r['status'] == 'ok'}) > 1]
    first_groups = {cid: g for cid, g in groups.items()
                    if all(r['llm_calls'] and 'response' in r['llm_calls'][0] for r in g)
                    and all_equal([r['llm_calls'][0]['prompt'] for r in g])}
    same_first_ids = [cid for cid, g in first_groups.items()
                      if all_equal([r['llm_calls'][0]['response'] for r in g])]
    calls = [call for r in rows for call in r['llm_calls']]
    invalid, retries, identical_retry_outputs = [], [], 0
    no_response = 0
    proposed_sequences = {}
    matched_pairs = matched_equal = 0
    for cid, g in groups.items():
        for a, b in itertools.combinations(g, 2):
            for ca, cb in itertools.product(a['llm_calls'], b['llm_calls']):
                if ('response' in ca and 'response' in cb and ca['prompt'] == cb['prompt']):
                    matched_pairs += 1
                    matched_equal += ca['response'] == cb['response']
        for r in g:
            proposed = []
            for i, call in enumerate(r['llm_calls']):
                kind = classify(call)
                no_response += kind == 'no_response'
                if kind == 'query':
                    proposed.append(extract_json_from_output(call['response'])['search_query'].strip())
                if kind != 'invalid':
                    continue
                event = {'claim_id': cid, 'repetition': r['repetition'], 'call_index': i,
                         'prompt_sha256': call['prompt_sha256']}
                invalid.append(event)
                if i + 1 < len(r['llm_calls']):
                    following = r['llm_calls'][i + 1]
                    if following['prompt'] == call['prompt']:
                        retries.append(event)
                        identical_retry_outputs += following.get('response') == call['response']
            proposed_sequences[(cid, r['repetition'])] = proposed
    proposed_equal_ids = [cid for cid in claim_ids if all_equal(
        [proposed_sequences[(cid, i)] for i in (1, 2, 3)])]
    valid_runs = [r for r in rows if r['status'] == 'ok']
    invalid_run_keys = {(r['claim_id'], r['repetition']) for r in invalid}
    retry_run_keys = {(r['claim_id'], r['repetition']) for r in retries}
    return {
        'runs': len(rows), 'claims': len(groups),
        'status_counts': dict(Counter(r['status'] for r in rows)),
        'complete_valid_triples': fraction(len(valid_groups), len(groups)),
        'verdict_identical_all_three': {
            'among_complete_valid_triples': fraction(len(same_verdict_ids), len(valid_groups)),
            'confirmed_among_all_sampled_claims': fraction(len(same_verdict_ids), len(groups)),
            'matching_claim_ids': same_verdict_ids,
            'observed_disagreement_claim_ids_including_incomplete_triples': observed_disagreement_ids},
        'final_raw_response_exact_all_three': {
            'among_complete_valid_triples': fraction(len(same_raw_ids), len(valid_groups)),
            'confirmed_among_all_sampled_claims': fraction(len(same_raw_ids), len(groups)),
            'matching_claim_ids': same_raw_ids},
        'initial_raw_response_exact_all_three_with_identical_initial_prompt': {
            **fraction(len(same_first_ids), len(first_groups)), 'matching_claim_ids': same_first_ids},
        'raw_response_exact_on_matched_prompt_cross_repetition_call_pairs': fraction(matched_equal, matched_pairs),
        'query_sequence_identical_all_three': {
            'attempted_searches_all_claims': fraction(len(same_query_ids), len(groups)),
            'attempted_searches_complete_valid_triples': fraction(len(query_ids_valid), len(valid_groups)),
            'all_proposed_queries_including_early_stop': fraction(len(proposed_equal_ids), len(groups)),
            'among_claims_with_any_search_attempt': fraction(
                len(same_nonempty_query_ids), len(active_query_groups)),
            'matching_attempted_query_claim_ids': same_query_ids,
            'all_three_sequences_empty': sum(all(not r['queries'] for r in g) for g in groups.values())},
        'invalid_output_and_retry': {
            'llm_call_count': len(calls), 'calls_without_response': no_response,
            'invalid_response_rate': fraction(len(invalid), len(calls) - no_response),
            'runs_with_any_invalid_response': fraction(len(invalid_run_keys), len(rows)),
            'invalid_response_followed_by_same_prompt_retry': fraction(len(retries), len(calls) - no_response),
            'runs_with_same_prompt_retry': fraction(len(retry_run_keys), len(rows)),
            'retry_same_raw_response': fraction(identical_retry_outputs, len(retries)),
            'invalid_events': invalid, 'same_prompt_retry_events': retries},
        'no_search_rate': fraction(sum(r['no_search'] for r in rows), len(rows)),
        'early_stop_rate': fraction(sum(r['early_stop'] for r in rows), len(rows)),
        'preliminary_accuracy': {
            'all_recorded_runs_errors_count_as_not_correct': fraction(
                sum(r['verdict'] == r['gold'] and r['status'] == 'ok' for r in rows), len(rows)),
            'valid_runs_only': fraction(sum(r['verdict'] == r['gold'] for r in valid_runs), len(valid_runs)),
            'by_repetition': {str(i): fraction(
                sum(r['status'] == 'ok' and r['verdict'] == r['gold'] for r in rows if r['repetition'] == i),
                sum(r['repetition'] == i for r in rows)) for i in (1, 2, 3)}},
        'usage_reported': {key: sum(r['usage'].get(key, 0) for r in rows)
                           for key in ('input_tokens', 'output_tokens', 'unreported_calls')},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    base = ROOT / 'data/results/stage1_determinism'
    parser.add_argument('--replay', type=Path, default=base / '20261209T103353094561Z')
    parser.add_argument('--live', type=Path, default=base / '20261209T104043727870Z')
    parser.add_argument('--output', type=Path, default=base / 'report.json')
    args = parser.parse_args()
    sample_bytes = (ROOT / 'configs/eval/stage1_sample.json').read_bytes()
    sample = json.loads(sample_bytes)
    report = {'created_at': datetime.now(timezone.utc).isoformat(),
              'sample_sha256': hashlib.sha256(sample_bytes).hexdigest(),
              'claim_ids': sample['claim_ids'], 'source_split': 'paper_dev',
              'notes': [
                  'Rates are fractions 0..1. Null means no eligible observations.',
                  'Final verdict/raw triple equality requires all three runs to be valid. Missing triples are reported as coverage, not disagreement or agreement.',
                  'Raw response exactness compares decoded strings without trimming or normalization. The final raw response of a cache-miss run can be a search request, so it is excluded from final-answer equality.',
                  'Initial prompt comparisons and matched-prompt call pairs control for prompt variation more directly than final response comparisons.',
                  'Temperature 0 does not guarantee identical text. These traces cannot verify provider-side parameter enforcement or prove retries useless.',
                  'No invalid-output retries occurred in these runs; there is no observed evidence here for whether a same-prompt retry would recover an invalid output.',
                  'Queries are exact ordered attempted-search strings, including cache misses. Proposed-query equality also includes queries suppressed by early-stop logic.',
                  'Empty query lists match. No-search and all-empty-triple counts are reported explicitly.',
                  'Invalid outputs are re-parsed using the recorded FIRE decision/final-stage validation rules; API/client-internal retry attempts are not visible.',
                  'Same-prompt retry means an invalid response immediately followed by another LLM call with the exact same prompt.',
                  'Accuracy is preliminary on 20 development claims repeated three times; 60 runs are not 60 independent claims. Replay misses depress all-run accuracy, so valid-only accuracy is also reported.',
              ], 'modes': {}, 'source_artifacts': {}}
    manifests = []
    for mode, folder in [('replay', args.replay), ('live', args.live)]:
        raw = (folder / 'runs.jsonl').read_bytes()
        manifest_bytes = (folder / 'manifest.json').read_bytes()
        manifest = json.loads(manifest_bytes)
        manifests.append(manifest)
        assert manifest['sample']['claim_ids'] == sample['claim_ids']
        assert manifest['sample']['source_split'] == 'paper_dev'
        assert manifest['config']['model']['temperature'] == 0
        rows = [json.loads(line) for line in raw.decode('utf-8').splitlines() if line.strip()]
        assert all(r['mode'] == mode for r in rows)
        assert set(r['claim_id'] for r in rows) == set(sample['claim_ids'])
        for r in rows:
            for call in r['llm_calls']:
                assert hashlib.sha256(call['prompt'].encode('utf-8')).hexdigest() == call['prompt_sha256']
        report['modes'][mode] = analyze(rows, sample['claim_ids'])
        report['source_artifacts'][mode] = {'run_id': folder.name,
            'runs_file': str(folder / 'runs.jsonl'), 'runs_sha256': hashlib.sha256(raw).hexdigest(),
            'manifest_sha256': hashlib.sha256(manifest_bytes).hexdigest()}
    assert manifests[0]['config'] == manifests[1]['config']
    report['config'] = manifests[0]['config']
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(args.output)
    for mode, metrics in report['modes'].items():
        print(mode, json.dumps({k: metrics[k] for k in (
            'complete_valid_triples', 'verdict_identical_all_three',
            'final_raw_response_exact_all_three',
            'initial_raw_response_exact_all_three_with_identical_initial_prompt',
            'query_sequence_identical_all_three', 'invalid_output_and_retry',
            'no_search_rate', 'preliminary_accuracy')}))


if __name__ == '__main__':
    main()
