"""Registered stage-1 smoke protocol. Use --dry-run for strictly offline checks.

Run from a clean checkout after committing this runner. Raw artifacts are ignored;
summary.json contains only identifiers, measurements and acceptance results.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
if __package__ in (None, ''):
    sys.path.insert(0, str(ROOT))

from scripts.eval.validate_trace import validate_trace
from src.core.agent import Model, SYS_PROMT
from src.core.budget import input_upper_bound
from src.core.decision_module import structured_search_fn
from src.core.pipeline import verify_atomic_claim
from src.core.trace import JsonlTraceObserver
from src.core.types import VerificationError
from src.utils.config_loader import load_config, validate_baseline_config


PRIMARY_CLAIMS = (194775, 24080)
RESERVE_CLAIMS = (159572, 53220)
CONFIG_PATH = Path('configs/eval/fire_eval_v1.yaml')
SAMPLE_PATH = Path('configs/eval/stage1_sample.json')
PROMPTS = ('src/prompts/query_or_answer.txt', 'src/prompts/final_answer.txt')
FREEZE_PATH = Path('docs/environment/baseline_pip_freeze.txt')
LIMIT = 100000


def git(*args):
    return subprocess.check_output(['git', '-C', str(ROOT), *args], text=True, encoding='utf-8').strip()


def require_clean_checkout():
    if git('status', '--porcelain'):
        raise RuntimeError('Working tree must be clean; commit changes before running the smoke protocol.')
    return git('rev-parse', 'HEAD')


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n',
                    encoding='utf-8', newline='\n')


def offline_checks():
    tests = subprocess.run([sys.executable, '-X', 'utf8', '-m', 'unittest', 'discover', '-s', 'tests'],
                           cwd=ROOT, capture_output=True, text=True, encoding='utf-8')
    match = re.search(r'Ran (\d+) tests?', tests.stdout + tests.stderr)
    protected = git('status', '--porcelain', '--', 'tests/golden', 'tests/fixtures')
    return {'passed': tests.returncode == 0 and not protected,
            'tests_passed': tests.returncode == 0,
            'test_count': int(match.group(1)) if match else None,
            'golden_and_fixtures_unchanged': not protected}


class FakeModel:
    """Never uses labels; primary A skips search to exercise S3 in dry runs."""
    system_prompt = SYS_PROMT

    def __init__(self, max_tokens, no_search=False):
        self.max_tokens = max_tokens
        self.no_search = no_search
        self.calls = 0

    def generate(self, prompt):
        self.calls += 1
        response = ('{"search_query":"stage one smoke evidence"}'
                    if self.calls == 1 and not self.no_search else '{"final_answer":"True"}')
        return response, {'input_tokens': max(1, len(prompt.encode('utf-8')) // 4), 'output_tokens': 10}


@contextmanager
def fake_search_environment():
    # Exercise the actual legacy/structured adapters and Tavily parser, with fake
    # HTTP and credentials. Socket access is prohibited even if a patch is missed.
    from unittest.mock import Mock, patch
    response = Mock()
    response.raise_for_status.return_value = None
    response.json.return_value = {'results': [
        {'url': 'https://example.invalid/smoke', 'title': 'Offline fixture',
         'content': '# Kiểm chứng — offline\n\nSynthetic search content.'},
        {'url': 'https://example.invalid/archive', 'title': 'Archive fixture',
         'content': 'A second synthetic source.'},
    ]}
    with patch('socket.socket.connect', side_effect=AssertionError('Network forbidden in dry-run')), \
            patch('src.core.retriever.requests.post', return_value=response), \
            patch('src.core.retriever.shared_config.get_search_api_key', return_value='dry-run-test-key'):
        yield


def read_events(path, run_id):
    return [event for line in path.read_text(encoding='utf-8').splitlines()
            if (event := json.loads(line)).get('run_id') == run_id]


def run_one(claim, cfg, config, folder, dry_run):
    run_id = f"{claim['claim_id']}_{cfg}"
    answer, searches, usage = None, {'google_searches': []}, dict(input_tokens=0, output_tokens=0, unreported_calls=0)
    error_type = None
    options = dict(config['fire'])
    options['tolerance'] = options.pop('max_tolerance')
    options.update(search_type='tavily', num_searches=config['search']['num_searches'])
    if cfg == 'B':
        options.update(search_fn=structured_search_fn, token_budget=LIMIT)
    started = time.perf_counter()
    with JsonlTraceObserver(folder / 'trace.jsonl', run_id=run_id) as observer:
        try:
            if dry_run:
                model = FakeModel(config['model']['max_tokens'],
                                  no_search=cfg == 'A' and claim['claim_id'] in PRIMARY_CLAIMS)
            else:
                model_options = dict(config['model'])
                model_options['model_name'] = model_options.pop('name')
                model = Model(**model_options)
            answer, searches, usage = verify_atomic_claim(claim['claim'], model, observer=observer, **options)
        except VerificationError as error:
            searches, usage = error.searches, error.usage
            error_type = type(error).__name__
        except Exception as error:
            # Do not serialize error messages, which can contain HTTP credentials.
            error_type = type(error).__name__
    result = {'run_id': run_id, 'claim_id': claim['claim_id'], 'config': cfg, 'gold': claim['label'],
              'answer': asdict(answer) if answer else None, 'searches': searches, 'usage': usage,
              'error_type': error_type, 'latency_s': time.perf_counter() - started}
    with (folder / 'results.jsonl').open('a', encoding='utf-8', newline='\n') as output:
        output.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + '\n')
        output.flush()
    events = read_events(folder / 'trace.jsonl', run_id)
    return result, events


def successful_searches(events):
    return [e for e in events if e.get('event') == 'search'
            and e.get('origin') == 'search' and e.get('status') == 'ok']


def scan_artifacts(folder):
    """Return file names only; never copy the suspected credential into summary."""
    failures = []

    def forbidden_key(value):
        if isinstance(value, dict):
            for key, item in value.items():
                key = key.lower().replace('-', '_')
                if 'header' in key or key in ('authorization', 'api_key', 'apikey'):
                    return True
                if forbidden_key(item):
                    return True
        elif isinstance(value, list):
            return any(forbidden_key(item) for item in value)
        return False

    for path in sorted(folder.iterdir()):
        if path.suffix not in ('.json', '.jsonl'):
            continue
        text = path.read_text(encoding='utf-8')
        values = [json.loads(line) for line in text.splitlines()] if path.suffix == '.jsonl' else [json.loads(text)]
        if any(marker in text for marker in ('Bearer ', 'tvly-', 'sk-')) or any(forbidden_key(v) for v in values):
            failures.append(path.name)
    return failures


def build_summary(runs, dry_run, checks):
    rows, ratios, document_failures, budget_failures = [], [], [], []
    counts = {cfg: 0 for cfg in ('A', 'B')}
    validation_errors = 0
    for result, events in runs:
        cfg, run_id = result['config'], result['run_id']
        errors = validate_trace(events, result['answer'], result['searches'], result['usage'])
        validation_errors += len(errors)
        searches = successful_searches(events)
        counts[cfg] += len(searches)
        attempts = [e for e in events if e.get('event') == 'search' and e.get('origin') == 'search']
        rows.append({'claim_id': result['claim_id'], 'config': cfg,
                     'reserve_claim': result['claim_id'] in RESERVE_CLAIMS,
                     'verdict': result['answer']['answer'] if result['answer'] else None,
                     'gold': result['gold'], 'num_searches': len(searches),
                     'num_search_attempts': len(attempts), 'no_search': not attempts,
                     'early_stop': any(e.get('event') == 'decision' and e.get('outcome') == 'early_stop' for e in events),
                     'usage': result['usage'], 'latency_s': result['latency_s'],
                     'error_type': result['error_type'], 'validator_error_count': len(errors)})
        if cfg != 'B':
            continue
        outputs = result['searches']['google_searches']
        for index, event in enumerate(attempts):
            docs = event.get('documents')
            if not isinstance(docs, list) or not docs or any(
                    not isinstance(d, dict) or not isinstance(d.get('url'), str) or not d['url']
                    or type(d.get('rank')) is not int or d['rank'] < 1 for d in docs):
                document_failures.append({'run_id': run_id, 'search': index + 1, 'issue': 'missing_document_metadata'})
        for index, output in enumerate(outputs):
            docs = output.get('documents')
            if (not isinstance(docs, list) or not docs
                    or any(not isinstance(d, dict) or not isinstance(d.get('text'), str) for d in docs)
                    or output['result'] != '\n\n'.join(d['text'] for d in docs)):
                document_failures.append({'run_id': run_id, 'search': index + 1, 'issue': 'render_mismatch'})
                continue
            if any(not isinstance(d.get('url'), str) or not d['url']
                   or type(d.get('rank')) is not int or d['rank'] < 1 for d in docs):
                document_failures.append({'run_id': run_id, 'search': index + 1, 'issue': 'missing_output_metadata'})
            expected = [{**{key: d.get(key) for key in ('doc_id', 'url', 'title', 'rank', 'kind', 'provider')},
                         'text_sha256': sha256(d['text'].encode('utf-8')), 'text_chars': len(d['text'])}
                        for d in docs]
            if index >= len(searches) or searches[index].get('documents') != expected:
                document_failures.append({'run_id': run_id, 'search': index + 1, 'issue': 'document_summary_mismatch'})
        stop = next((e for e in reversed(events) if e.get('event') == 'stop'), {})
        budget = stop.get('budget') or {}
        if (budget.get('limit') != LIMIT or budget.get('output_reserve') != 2048
                or budget.get('projection_overruns') != 0
                or not isinstance(budget.get('charged_tokens'), int) or budget['charged_tokens'] > LIMIT):
            budget_failures.append({'run_id': run_id, 'issue': 'invalid_budget_or_overrun'})
        for event in events:
            if event.get('event') != 'llm_call':
                continue
            reported = event.get('usage') or {}
            inp, out = reported.get('input_tokens'), reported.get('output_tokens')
            bound = input_upper_bound(SYS_PROMT, event['prompt'])
            if (type(inp) is not int or inp < 0 or inp > bound
                    or type(out) is not int or out < 0 or out > 2048):
                budget_failures.append({'run_id': run_id, 'call_index': event['call_index'], 'issue': 'invalid_usage_or_bound'})
            if type(inp) is int and inp > 0:
                ratios.append(bound / inp)
    criteria = {
        'S5.1': {'passed': validation_errors == 0, 'validator_error_count': validation_errors},
        'S5.2': {'passed': validation_errors == 0, 'validator_error_count': validation_errors},
        'S5.3': {'passed': all(counts.values()), 'successful_searches_by_config': counts},
        'S5.4': {'passed': counts['B'] > 0 and not document_failures, 'failures': document_failures},
        'S5.5': {'passed': not budget_failures, 'failures': budget_failures},
        'S5.6': {'passed': False, 'files_with_findings': []},
        'S5.7': checks,
    }
    return {'dry_run': dry_run, 'real_api_validated': False, 'passed': False,
            'runs': rows, 'run_count': len(rows), 'criteria': criteria,
            'all_runs_returned_verdict': all(row['error_type'] is None and row['verdict'] is not None for row in rows),
            'input_upper_bound_ratio': {'scope': 'B', 'count': len(ratios),
                                        'min': min(ratios) if ratios else None,
                                        'median': statistics.median(ratios) if ratios else None,
                                        'max': max(ratios) if ratios else None}}


def run_smoke(folder, *, dry_run, checks):
    head = require_clean_checkout()
    config = load_config(ROOT / CONFIG_PATH)
    validate_baseline_config(config)
    if (config['model']['name'] != 'agnes:agnes-2.5-flash' or config['search']['type'] != 'tavily'
            or config['model']['temperature'] != 0 or config['model']['max_tokens'] != 2048):
        raise ValueError('Smoke protocol requires Agnes + Tavily, temperature 0, max_tokens 2048.')
    sample = json.loads((ROOT / SAMPLE_PATH).read_text(encoding='utf-8'))
    claims = {item['claim_id']: item for item in sample['claims']}
    ids = PRIMARY_CLAIMS + RESERVE_CLAIMS
    if sample['source_split'] != 'paper_dev' or any(claims[i]['split'] != 'paper_dev' for i in ids):
        raise ValueError('Smoke claims must come from paper_dev.')
    if (claims[194775]['label'], claims[24080]['label']) != ('False', 'True'):
        raise ValueError('Primary claim labels do not match the registered protocol.')
    paths = (CONFIG_PATH, SAMPLE_PATH, FREEZE_PATH, *(Path(p) for p in PROMPTS))
    manifest = {'head': head, 'workspace_status': '', 'dry_run': dry_run,
                'started_at': datetime.now(timezone.utc).isoformat(), 'python_version': sys.version,
                'sha256': {path.as_posix(): sha256((ROOT / path).read_bytes()) for path in paths},
                'primary_claim_ids': list(PRIMARY_CLAIMS), 'reserve_claim_ids': list(RESERVE_CLAIMS),
                'max_runs': 8, 'configs': {'A': {'search_fn': 'legacy_search_fn', 'token_budget': None},
                                         'B': {'search_fn': 'structured_search_fn', 'token_budget': LIMIT,
                                               'token_budget_output_reserve': config['model']['max_tokens']}},
                'offline_checks': checks}
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    write_json(folder / 'manifest.json', manifest)
    runs = []

    def execute():
        for claim_id in PRIMARY_CLAIMS:
            for cfg in ('A', 'B'):
                runs.append(run_one(claims[claim_id], cfg, config, folder, dry_run))
        for cfg in ('A', 'B'):
            if any(successful_searches(events) for result, events in runs if result['config'] == cfg):
                continue
            for claim_id in RESERVE_CLAIMS:
                result, events = run_one(claims[claim_id], cfg, config, folder, dry_run)
                runs.append((result, events))
                if successful_searches(events):
                    break

    if dry_run:
        with fake_search_environment():
            execute()
    else:
        from dotenv import load_dotenv
        load_dotenv(ROOT / '.env', override=False, encoding='utf-8-sig')
        execute()
    summary = build_summary(runs, dry_run, checks)
    write_json(folder / 'summary.json', summary)
    findings = scan_artifacts(folder)
    summary['criteria']['S5.6'] = {'passed': not findings, 'files_with_findings': findings}
    passed = all(criterion['passed'] for criterion in summary['criteria'].values()) and summary['all_runs_returned_verdict']
    summary['dry_run_passed'] = dry_run and passed
    summary['passed'] = not dry_run and passed
    summary['real_api_validated'] = summary['passed']
    write_json(folder / 'summary.json', summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dry-run', action='store_true', help='Fake model/search; sockets are blocked; no API cost')
    parser.add_argument('--output-dir', type=Path, help='New artifact directory; must not already exist')
    args = parser.parse_args()
    require_clean_checkout()
    checks = offline_checks()
    if not checks['passed']:
        raise RuntimeError('Offline tests or golden/fixture checks failed; no API calls were made.')
    run_id = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + ('_dry' if args.dry_run else '')
    folder = args.output_dir or ROOT / 'data/results/stage1_smoke_1_3_6' / run_id
    summary = run_smoke(folder, dry_run=args.dry_run, checks=checks)
    print(json.dumps({'summary_path': str(folder / 'summary.json'), 'dry_run': args.dry_run,
                      'passed': summary['passed'], 'dry_run_passed': summary['dry_run_passed'],
                      'run_count': summary['run_count']}, indent=2))
    raise SystemExit(0 if summary['passed'] or summary['dry_run_passed'] else 1)


if __name__ == '__main__':
    main()
