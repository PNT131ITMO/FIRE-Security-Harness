"""Offline S5.1/S5.2 checks; an empty error list means the trace is valid.

validate_trace accepts events or a JSONL path and the pipeline's answer/searches/
usage (also available on VerificationError). For a shared JSONL file, pass run_id.
Optional expected_metrics supplies independently recorded no_search/early_stop;
the pipeline tuple itself does not contain these two control-flow flags.
"""
import argparse
from collections import deque
from dataclasses import asdict, is_dataclass
import hashlib
import json
import math
from pathlib import Path


def validate_trace(source, answer, searches, usage, *, run_id=None, expected_metrics=None) -> list[str]:
    errors = []
    if isinstance(source, (str, Path)):
        try:
            events = [json.loads(line) for line in Path(source).read_text(encoding='utf-8').splitlines()]
        except (OSError, UnicodeError, ValueError) as error:
            return [f'JSONL: {error}']
    elif isinstance(source, list):
        events = source
    else:
        return ['Trace must be a list of events or a JSONL path.']
    if not all(isinstance(event, dict) for event in events):
        return ['Every event must be a JSON object.']
    if run_id is not None:
        events = [event for event in events if event.get('run_id') == run_id]
    elif len({event.get('run_id') for event in events if isinstance(event.get('run_id'), str)}) > 1:
        return ['Multiple run_id values: select one run_id.']
    if not events:
        return ['Trace is empty (or run_id was not found).']

    starts = [event for event in events if event.get('event') == 'run_start']
    stops = [event for event in events if event.get('event') == 'stop']
    if len(starts) != 1 or events[0].get('event') != 'run_start' or events[0].get('seq') != 0:
        errors.append('Expected exactly one run_start at seq=0, as the first event.')
    if len(stops) != 1 or events[-1].get('event') != 'stop':
        errors.append('Expected exactly one stop, as the final event.')

    calls = {}
    decisions = []
    pending = deque()
    agent_searches = []
    successful = []
    seeds = []
    totals = dict(input_tokens=0, output_tokens=0, unreported_calls=0)
    previous_t = 0
    for index, event in enumerate(events):
        label = f'event[{index}]'
        if type(event.get('seq')) is not int or event['seq'] != index:
            errors.append(f'{label}: seq must be {index}.')
        if type(event.get('schema_version')) is not int or event['schema_version'] != 2:
            errors.append(f'{label}: schema_version must be 2.')
        timestamp = event.get('t')
        if type(timestamp) not in (int, float) or not math.isfinite(timestamp) or timestamp < previous_t:
            errors.append(f'{label}: t must be finite, non-negative and non-decreasing.')
        else:
            previous_t = timestamp
        try:
            json.dumps(event, allow_nan=False)
        except (TypeError, ValueError):
            errors.append(f'{label}: event is not valid JSON.')
        kind = event.get('event')
        if kind == 'llm_call':
            call_index = event.get('call_index')
            if type(call_index) is not int or call_index != len(calls) + 1:
                errors.append(f'{label}: llm_call.call_index must be consecutive from 1.')
            if type(call_index) is int:
                calls[call_index] = event
            status = event.get('status')
            if status == 'error':
                totals['unreported_calls'] += 1
            elif status == 'ok':
                reported = event.get('usage')
                if reported is None:
                    reported = {}
                if not isinstance(reported, dict):
                    errors.append(f'{label}: usage must be an object or null.')
                    reported = {}
                for key in ('input_tokens', 'output_tokens'):
                    value = reported.get(key)
                    if value is not None and (type(value) is not int or value < 0):
                        errors.append(f'{label}: invalid {key}.')
                    else:
                        totals[key] += value or 0
                totals['unreported_calls'] += any(reported.get(key) is None for key in
                                                 ('input_tokens', 'output_tokens'))
            else:
                errors.append(f'{label}: invalid llm_call status.')
        elif kind == 'decision':
            decisions.append(event)
            reference = event.get('call_index')
            call = calls.get(reference) if type(reference) is int else None
            if call is None:
                errors.append(f'{label}: decision.call_index does not reference an earlier llm_call.')
            elif call.get('status') != 'ok' or call.get('stage') != event.get('stage'):
                errors.append(f'{label}: decision must reference an ok llm_call in the same stage.')
            if event.get('outcome') == 'search_request':
                pending.append(event)
        elif kind == 'search':
            if event.get('origin') == 'seeded':
                seeds.append(event)
                if event.get('retrieval_index') is not None:
                    errors.append(f'{label}: seed retrieval_index must be null.')
            elif event.get('origin') == 'search':
                agent_searches.append(event)
                if not pending:
                    errors.append(f'{label}: agent search has no preceding search_request.')
                elif pending.popleft().get('query') != event.get('query'):
                    errors.append(f'{label}: search query does not match search_request.')
                if event.get('retrieval_index') != len(successful) + 1:
                    errors.append(f'{label}: incorrect retrieval_index.')
                if event.get('status') == 'ok':
                    successful.append(event)
                elif event.get('status') != 'error':
                    errors.append(f'{label}: invalid search status.')
            else:
                errors.append(f'{label}: unknown search origin.')
        elif kind not in ('run_start', 'stop'):
            errors.append(f'{label}: unknown event type.')
    if pending:
        errors.append('search_request without a following agent search.')

    history = searches.get('google_searches') if isinstance(searches, dict) else None
    if not isinstance(history, list) or not all(isinstance(item, dict) for item in history):
        errors.append('Pipeline searches must contain a google_searches list of objects.')
        history = []
    actual_agent = [item for item in history if item.get('origin', 'search') == 'search']
    actual_seeds = [item for item in history if item.get('origin') == 'seeded']
    if len(successful) != len(actual_agent):
        errors.append('Agent search count differs from pipeline searches.')
    if len(seeds) != len(actual_seeds):
        errors.append('Seed count differs from pipeline searches.')
    completed = [event for event in events if event.get('event') == 'search' and event.get('status') == 'ok']
    if len(completed) != len(history):
        errors.append('Completed search history length differs from pipeline searches.')
    for index, (event, item) in enumerate(zip(completed, history)):
        text = item.get('result')
        if (event.get('query') != item.get('query') or not isinstance(text, str)
                or event.get('result_sha256') != hashlib.sha256(text.encode('utf-8')).hexdigest()
                or event.get('result_chars') != len(text)):
            errors.append(f'Completed search[{index}] differs from pipeline query/result.')

    if is_dataclass(answer):
        answer = asdict(answer)
    if answer is not None and not isinstance(answer, dict):
        errors.append('Pipeline answer must be a dataclass, dict or None.')
        answer = None
    verdict = answer.get('answer') if answer is not None else None
    if totals != usage:
        errors.append('Reconstructed usage differs from pipeline usage.')
    early_stop = any(event.get('outcome') == 'early_stop' for event in decisions)
    no_search = not agent_searches  # Failed attempts count as searches too.
    metrics = dict(verdict=verdict, num_agent_searches=len(successful), no_search=no_search,
                   early_stop=early_stop, usage=totals)
    if expected_metrics is not None:
        for key, value in expected_metrics.items():
            if key not in metrics or metrics[key] != value:
                errors.append(f'Reconstructed {key} differs from expected metric.')
    if len(stops) == 1:
        stop = stops[0]
        if stop.get('verdict') != verdict:
            errors.append('stop.verdict differs from pipeline answer.')
        for key, expected in (('num_agent_searches', len(successful)), ('num_seeds', len(seeds)), ('usage', totals)):
            if stop.get(key) != expected:
                errors.append(f'stop.{key} differs from reconstructed value.')
        if early_stop != (stop.get('fallback_reason') == 'early_stop'):
            errors.append('Early stop differs from stop.fallback_reason.')
        reason = stop.get('reason')
        final_decisions = [event for event in decisions if event.get('outcome') == 'final_answer']
        if reason in ('answer', 'fallback_answer'):
            stage = 'decision' if reason == 'answer' else 'final'
            if (not final_decisions or final_decisions[-1].get('stage') != stage
                    or final_decisions[-1].get('verdict') != verdict or verdict not in ('True', 'False')):
                errors.append('Final decision does not match stop reason/verdict and pipeline answer.')
        elif reason not in ('error', 'budget_exhausted', 'no_verdict') or verdict is not None:
            errors.append('Invalid stop reason/verdict combination.')
    if len(starts) == 1 and starts[0].get('num_seeds') != len(seeds):
        errors.append('run_start.num_seeds differs from reconstructed seed count.')
    # With no failed search, attempted no-search must agree with the output history.
    if not any(event.get('status') == 'error' for event in agent_searches) and no_search != (not actual_agent):
        errors.append('No-search differs from pipeline searches.')
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace', type=Path)
    parser.add_argument('result', type=Path, help='JSON containing answer (or result), searches and usage')
    parser.add_argument('--run-id')
    args = parser.parse_args()
    result = json.loads(args.result.read_text(encoding='utf-8'))
    errors = validate_trace(args.trace, result.get('answer', result.get('result')),
                            result.get('searches'), result.get('usage'), run_id=args.run_id,
                            expected_metrics=result.get('metrics'))
    print(json.dumps(errors, ensure_ascii=False, indent=2))
    raise SystemExit(bool(errors))


if __name__ == '__main__':
    main()
