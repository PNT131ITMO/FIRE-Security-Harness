"""Development-only pilot: three runs with fixed retrieval, three with live retrieval.

Run with ``python -m scripts.eval.check_determinism`` or the script path.
No live requests with --dry-run. Replay misses terminate a run without live fallback.
This pilot stores parsed search text; it is not the full stage-4 raw-response cache.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ''):
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv

from src.core import decision_module, retriever
from src.core.agent import Model, SYS_PROMT
from src.core.pipeline import verify_atomic_claim
from src.core.types import VerificationError
from src.utils.config_loader import load_config, validate_baseline_config

def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


class ReplayMiss(RuntimeError):
    pass


class SearchSession:
    """One claim's search snapshot, including repeated occurrences of a query."""

    def __init__(self, mode: str, entries=None, live_search=None):
        if mode not in {'capture', 'replay', 'live'}:
            raise ValueError(mode)
        self.mode = mode
        self.entries = list(entries or [])
        self.live_search = live_search if live_search is not None else retriever.call_search
        self.calls = []
        self.positions = Counter()
        self.by_key = defaultdict(list)
        for entry in self.entries:
            if sha256(entry['result'].encode('utf-8')) != entry['result_sha256']:
                raise ValueError('Search snapshot hash mismatch')
            self.by_key[entry['key']].append(entry)

    def __call__(self, *, search_query, search_type, num_searches):
        # All other Tavily parameters are fixed by the code recorded in the manifest.
        request = {'query': search_query, 'provider': search_type, 'k': num_searches}
        key = json.dumps(request, sort_keys=True, ensure_ascii=False)
        occurrence = self.positions[key]
        self.positions[key] += 1
        event = {**request, 'occurrence': occurrence, 'source': self.mode}
        self.calls.append(event)
        if self.mode == 'replay':
            if occurrence >= len(self.by_key[key]):
                event['status'] = 'cache_miss'
                raise ReplayMiss('Query/occurrence absent from run-1 snapshot')
            entry = self.by_key[key][occurrence]
            result = entry['result']
        else:
            try:
                result = self.live_search(search_query=search_query, search_type=search_type,
                                          num_searches=num_searches)
            except Exception:
                event['status'] = 'error'
                raise
            entry = {'key': key, 'request': request, 'result': result,
                     'result_sha256': sha256(result.encode('utf-8')),
                     'captured_at': datetime.now(timezone.utc).isoformat()}
            if self.mode == 'capture':
                self.entries.append(entry)
        event.update(status='ok', result_sha256=entry['result_sha256'])
        return result


class TracedModel:
    def __init__(self, model):
        self.model = model
        self.calls = []

    def generate(self, context):
        record = {'prompt': context, 'prompt_sha256': sha256(context.encode('utf-8'))}
        self.calls.append(record)
        response, usage = self.model.generate(context)
        record.update(response=response, usage=usage)
        return response, usage


def run_once(claim, model, config, search, mode, repetition):
    traced = TracedModel(model)
    options = dict(config['fire'])
    options['tolerance'] = options.pop('max_tolerance')
    started = time.perf_counter()
    status, answer, searches, usage = 'ok', None, {}, {}
    error_type = None
    early_stop = False
    native_decision = decision_module.final_answer_or_next_search

    def observe_decision(*args, **kwargs):
        nonlocal early_stop
        result = native_decision(*args, **kwargs)
        if result[0] == '_Early_Stop':
            early_stop = True
        return result

    try:
        # Scoped to this sequential pilot run. SearchSession retains the original
        # live callable captured before patching, avoiding recursion.
        with patch.object(retriever, 'call_search', search), patch.object(
                decision_module, 'final_answer_or_next_search', observe_decision):
            answer, searches, usage = verify_atomic_claim(
                claim['claim'], traced, **options, search_type=config['search']['type'],
                num_searches=config['search']['num_searches'])
        if answer is None:
            status = 'invalid_output'
    except VerificationError as error:
        status = 'cache_miss' if isinstance(error.__cause__, ReplayMiss) else 'error'
        error_type = type(error.__cause__).__name__
        searches, usage = error.searches, error.usage
    return {'claim_id': claim['claim_id'], 'mode': mode, 'repetition': repetition,
            'status': status, 'verdict': answer.answer if answer else None,
            'gold': claim['label'], 'error_type': error_type,
            'error': {'type': error_type, 'status': status} if error_type else None,
            'raw_response': answer.response if answer else next(
                (call['response'] for call in reversed(traced.calls) if 'response' in call), None),
            'raw_responses': [call['response'] for call in traced.calls if 'response' in call],
            'queries': [call['query'] for call in search.calls],
            'num_searches': len(search.calls),
            'num_searches_completed': sum(call['status'] == 'ok' for call in search.calls),
            'num_live_searches': sum(call['source'] != 'replay' for call in search.calls),
            'early_stop': early_stop,
            'early_stop_reason': 'repeated_query_or_evidence' if early_stop else None,
            'latency_seconds': time.perf_counter() - started,
            'usage': usage, 'searches': searches, 'search_calls': search.calls,
            'no_search': not search.calls, 'llm_calls': traced.calls}


def summarize(records, claim_ids):
    result = {}
    for mode in ('replay', 'live'):
        subset = [r for r in records if r['mode'] == mode]
        if not subset:
            continue
        groups = [[r for r in subset if r['claim_id'] == cid] for cid in claim_ids]
        complete = [g for g in groups if len(g) == 3 and all(r['status'] == 'ok' for r in g)]
        changed = sum(len({r['verdict'] for r in g}) > 1 for g in complete)
        pair_count = 3 * len(complete)
        disagree_pairs = sum(g[i]['verdict'] != g[j]['verdict']
                             for g in complete for i, j in ((0, 1), (0, 2), (1, 2)))
        result[mode] = {
            'planned_claims': len(claim_ids), 'recorded_runs': len(subset),
            'status_counts': dict(Counter(r['status'] for r in subset)),
            'complete_valid_triples': len(complete), 'changed_verdict_triples': changed,
            'changed_verdict_rate': changed / len(complete) if complete else None,
            'pairwise_disagreement_rate': disagree_pairs / pair_count if pair_count else None,
            'disagreeing_pairs': disagree_pairs, 'valid_pairs_in_complete_triples': pair_count,
            'no_search_runs': sum(r['no_search'] for r in subset),
            'accuracy_all_recorded_runs': sum(r['verdict'] == r['gold'] for r in subset) / len(subset),
            'input_tokens_reported': sum(r['usage'].get('input_tokens', 0) for r in subset),
            'output_tokens_reported': sum(r['usage'].get('output_tokens', 0) for r in subset),
            'unreported_calls': sum(r['usage'].get('unreported_calls', 0) for r in subset),
            'latency_seconds': sum(r['latency_seconds'] for r in subset),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sample', type=Path, default=ROOT / 'configs/eval/stage1_sample.json')
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/eval/fire_eval_v1.yaml')
    parser.add_argument('--mode', choices=('both', 'replay', 'live'), default='both')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    sample = json.loads(args.sample.read_text(encoding='utf-8'))
    config = load_config(args.config)
    validate_baseline_config(config)
    claims = sample['claims']
    if (sample['source_split'] != 'paper_dev' or len(claims) != 20
            or any(c['split'] != 'paper_dev' for c in claims)
            or Counter(c['label'] for c in claims) != {'True': 10, 'False': 10}
            or len({c['claim_id'] for c in claims}) != 20
            or sample['claim_ids'] != [c['claim_id'] for c in claims]):
        parser.error('Expected 20 unique paper_dev claims, 10 True / 10 False')
    if (config['model']['name'] != 'agnes:agnes-2.5-flash'
            or config['search']['type'] != 'tavily' or config['model']['temperature'] != 0):
        parser.error('This pilot requires Agnes + Tavily with temperature 0')
    modes = ['replay', 'live'] if args.mode == 'both' else [args.mode]
    if args.dry_run:
        print(json.dumps({'claim_ids': sample['claim_ids'], 'modes': modes,
                          'fire_runs': len(claims) * 3 * len(modes),
                          'live_search_policy': 'replay: capture run 1 only; live: all three runs'}))
        return
    output = args.output or ROOT / 'data/results/stage1_determinism' / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    # Never overwrite an earlier pilot, and never fall back to live on replay misses.
    output.mkdir(parents=True, exist_ok=False)
    (output / 'snapshots').mkdir()
    paths = [args.sample, args.config, ROOT / 'src/prompts/query_or_answer.txt',
             ROOT / 'src/prompts/final_answer.txt', ROOT / 'src/core/agent.py',
             ROOT / 'src/core/pipeline.py', ROOT / 'src/core/decision_module.py',
             ROOT / 'src/core/retriever.py', Path(__file__)]
    manifest = {'created_at': datetime.now(timezone.utc).isoformat(), 'modes': modes,
                'sample': sample, 'config': config, 'system_prompt': SYS_PROMT,
                'file_sha256': {str(p): sha256(p.read_bytes()) for p in paths},
                'git_head': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
                'git_status': subprocess.check_output(['git', 'status', '--short'], cwd=ROOT, text=True),
                'interpretation': 'Replay fixes retrieval per exact query and occurrence, not model decisions. Cache misses are censored failures, never filled live.'}
    write_json(output / 'manifest.json', manifest)
    load_dotenv(ROOT / '.env', override=False, encoding='utf-8-sig')
    model_options = dict(config['model'])
    model_options['model_name'] = model_options.pop('name')
    model = Model(**model_options)
    records = []
    try:
        with (output / 'runs.jsonl').open('x', encoding='utf-8') as file:
            for mode in modes:
                for claim in claims:
                    entries = []
                    for repetition in (1, 2, 3):
                        operation = 'live' if mode == 'live' else 'capture' if repetition == 1 else 'replay'
                        session = SearchSession(operation, entries)
                        record = run_once(claim, model, config, session, mode, repetition)
                        records.append(record)
                        file.write(json.dumps(record, ensure_ascii=False) + '\n')
                        file.flush()
                        if mode == 'replay' and repetition == 1:
                            entries = session.entries
                            snapshot = {'claim_id': claim['claim_id'], 'capture_status': record['status'],
                                        'entries': entries}
                            snapshot_path = output / 'snapshots' / f"{claim['claim_id']}.json"
                            write_json(snapshot_path, snapshot)
                            manifest.setdefault('snapshot_sha256', {})[str(claim['claim_id'])] = sha256(snapshot_path.read_bytes())
                            write_json(output / 'manifest.json', manifest)
                        write_json(output / 'summary.json', summarize(records, sample['claim_ids']))
                        print(f"{mode} claim={claim['claim_id']} run={repetition} {record['status']} verdict={record['verdict']}", flush=True)
    finally:
        write_json(output / 'summary.json', summarize(records, sample['claim_ids']))
    print(f'Results: {output}')


if __name__ == '__main__':
    main()
