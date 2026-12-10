from __future__ import annotations

from typing import Any, TYPE_CHECKING
from dataclasses import replace
from datetime import datetime, timezone
import logging
import hashlib
import time

from src.core.types import BudgetExhaustedError, FinalAnswer, GoogleSearchResult, VerificationError
from src.core import decision_module, evidence_manager, verifier
from src.core.budget import TokenBudget
from src.core.trace import TraceEmitter, callable_name, document_summary
from src.utils.shared_config import validate_search_options

if TYPE_CHECKING:
    from src.core.agent import Model

LOGGER = logging.getLogger(__name__)

class _UsageTrackingModel:
    def __init__(self, model: Model, trace: TraceEmitter | None = None,
                 budget: TokenBudget | None = None):
        self.model = model
        self.trace = trace
        self.budget = budget
        self.context = {'stage': 'decision', 'step': 1, 'attempt': 1}
        self.call_index = 0
        self.usage = {'input_tokens': 0, 'output_tokens': 0, 'unreported_calls': 0}

    def generate(self, context:str) -> tuple[str, dict | None]:
        if self.budget is not None:
            self.budget.check(context)
            projection = self.budget.projection(context)
        self.call_index += 1
        started = time.perf_counter()
        try:
            response, usage = self.model.generate(context)
        except Exception as error:
            latency = time.perf_counter() - started
            if self.budget is not None:
                self.budget.charge(None, projection)
            self.usage['unreported_calls'] += 1
            self._emit_llm_call(context, None, None, latency, 'error', type(error).__name__)
            raise
        latency = time.perf_counter() - started
        if self.budget is not None:
            self.budget.charge(usage, projection)
        reported_usage = usage
        usage = usage or {}

        for key in ('input_tokens', 'output_tokens'):
            self.usage[key] += usage.get(key) or 0
        if any(usage.get(key) is None for key in ('input_tokens', 'output_tokens')):
            self.usage['unreported_calls'] += 1
        # Observer exceptions must not be handled as model failures above.
        self._emit_llm_call(context, response, reported_usage, latency, 'ok', None)
        return response, usage

    def _emit_llm_call(self, prompt, response, usage, latency, status, error_type):
        if self.trace is None:
            return
        self.trace.emit(
            'llm_call', call_index=self.call_index,
            stage=self.context['stage'], step=self.context['step'], attempt=self.context['attempt'],
            prompt=prompt, prompt_sha256=hashlib.sha256(prompt.encode('utf-8')).hexdigest(),
            response=response,
            usage=None if usage is None else {key: usage[key] for key in
                                             ('input_tokens', 'output_tokens') if key in usage},
            latency_s=latency, status=status, error_type=error_type,
        )

def verify_atomic_claim(
    atomic_claim: str,
    rater: Model,
    max_steps: int = 5,
    max_retries: int = 10,
    diverse_prompt: bool = False,
    tolerance: int = 2,
    search_type: str = 'serper',
    num_searches: int = 3,
    initial_searches: list[GoogleSearchResult] | None = None,
    search_fn=None,
    observer=None,
    token_budget: int | None = None,
    token_budget_output_reserve: int | None = None,
) -> tuple[FinalAnswer | None, dict[str, Any], dict[str, int]]:
    if search_fn is not None and not callable(search_fn):
        raise TypeError('search_fn must be None or callable.')
    if observer is not None and not callable(observer):
        raise TypeError('observer must be None or callable.')
    for name, value in (('token_budget', token_budget),
                        ('token_budget_output_reserve', token_budget_output_reserve)):
        if value is not None and (type(value) is not int or value < 1):
            raise ValueError(f'{name} must be None or an integer >= 1 (not bool).')
    if not isinstance(atomic_claim, str) or not atomic_claim.split():
        raise ValueError('atomic_claim must be a non-empty string.')
    
    for name, value, minimum in (
        ('max_steps', max_steps, 0),
        ('max_retries', max_retries, 0),
        ('tolerance', tolerance, 2),
        ('num_searches',num_searches, 1),
    ):
        if type(value) is not int or value < minimum:
            raise ValueError(f'{name} must be an integer >= {minimum}.')
    
    if not isinstance(diverse_prompt, bool):
        raise ValueError('diverse_prompt must be a boolean.')
    
    validate_search_options(search_type, num_searches)

    if initial_searches is not None and not isinstance(initial_searches, list):
        raise ValueError('initial_searches must be None or a list of GoogleSearchResult objects.')
    seeds = []
    for seed in initial_searches if initial_searches is not None else []:
        if not isinstance(seed, GoogleSearchResult) or not isinstance(seed.result, str) or not seed.result.strip():
            raise ValueError('Each initial search must be a GoogleSearchResult with non-empty string result.')
        if not isinstance(seed.query, str):
            raise ValueError('Each initial search query must be a string (empty is allowed).')
        seeds.append(replace(seed, origin='seeded'))
    budget = None
    if token_budget is not None:
        from src.core.agent import SYS_PROMT
        reserve = token_budget_output_reserve
        if reserve is None:
            reserve = getattr(rater, 'max_tokens', None)
        if type(reserve) is not int or reserve < 1:
            raise ValueError('A positive integer output reserve or rater.max_tokens is required for token_budget.')
        budget = TokenBudget(token_budget, reserve, getattr(rater, 'system_prompt', SYS_PROMT))
    searches: list[GoogleSearchResult] = seeds + []
    trace = TraceEmitter(observer)
    tracked_model = _UsageTrackingModel(rater, trace, budget=budget)
    LOGGER.info('Claim: %s', atomic_claim)

    fallback_reason = None
    stop_emitted = False

    def emit_stop(reason, verdict=None, error_type=None):
        nonlocal stop_emitted
        # Mark before calling the observer: a failed terminal write must not
        # cause a second stop event while handling the observer exception.
        stop_emitted = True
        trace.emit(
            'stop', reason=reason, fallback_reason=fallback_reason,
            verdict=verdict,
            num_agent_searches=sum(search.origin == 'search' for search in searches),
            num_seeds=len(seeds), usage=tracked_model.usage.copy(), error_type=error_type,
            budget=None if budget is None else budget.summary(),
        )

    try:
        trace.emit(
            'run_start', claim=atomic_claim,
            params={'max_steps': max_steps, 'max_retries': max_retries,
                    'tolerance': tolerance, 'diverse_prompt': diverse_prompt,
                    'num_searches': num_searches, 'token_budget': token_budget,
                    'token_budget_output_reserve': None if budget is None else budget.output_reserve},
            search_type=search_type,
            search_fn=callable_name(search_fn if search_fn is not None else decision_module.legacy_search_fn),
            num_seeds=len(seeds), started_at=datetime.now(timezone.utc).isoformat(),
        )
        if observer is not None:
            for seed in seeds:
                trace.emit(
                    'search', origin='seeded', retrieval_index=None, query=seed.query,
                    search_fn=None, status='ok', error_type=None, latency_s=None,
                    result_sha256=hashlib.sha256(seed.result.encode('utf-8')).hexdigest(),
                    result_chars=len(seed.result),
                    documents=None if seed.documents is None else
                    [document_summary(doc) for doc in seed.documents],
                )
        for step in range(max_steps):
            decision = None

            for attempt in range(max_retries + 1):
                tracked_model.context = {'stage': 'decision', 'step': step + 1, 'attempt': attempt + 1}
                LOGGER.info('\nStep %s/%s | decision attempt %s/%s, completed searches: %s',
                step + 1, max_steps, attempt + 1, max_retries + 1, len(searches))

                decision, _ = decision_module.final_answer_or_next_search(
                    atomic_claim=atomic_claim,
                    past_searches=searches,
                    diverse_prompt=diverse_prompt,
                    model=tracked_model,
                    tolerance=tolerance,
                    search_type=search_type,
                    num_searches=num_searches,
                    search_fn=search_fn,
                    trace=trace,
                )
                if decision is not None:
                    break
            
            if isinstance(decision, FinalAnswer):
                emit_stop('answer', verdict=decision.answer)
                return decision, evidence_manager.build_search_dicts(searches), tracked_model.usage
            
            if isinstance(decision, GoogleSearchResult):
                searches.append(decision)
            else:
                fallback_reason = ('early_stop' if decision == '_Early_Stop'
                                    else 'decision_retries_exhausted')
                break
        else:
            fallback_reason = 'max_steps' if max_steps else 'no_steps'
        
        LOGGER.info('\nFinal verification: %s.', fallback_reason)

        for attempt in range(max_retries + 1):
            tracked_model.context = {'stage': 'final', 'step': None, 'attempt': attempt + 1}
            LOGGER.info('Final answer attempt %s/%s...', attempt + 1, max_retries + 1)
            final_answer, _ = verifier.must_get_final_answer(
                atomic_fact=atomic_claim, searches=searches, model=tracked_model,
                trace=trace,
            )

            if final_answer is not None:
                LOGGER.info('Decision: final_answer = %s', final_answer.answer)
                emit_stop('fallback_answer', verdict=final_answer.answer)
                return final_answer, evidence_manager.build_search_dicts(searches), tracked_model.usage
            
            LOGGER.info('Invalid final answer; no binary verdict was returned.')
        emit_stop('no_verdict')
    except BudgetExhaustedError as error:
        if not stop_emitted:
            try:
                emit_stop('budget_exhausted')
            except Exception:
                LOGGER.exception('Observer failed while reporting stop(budget_exhausted).')
        raise BudgetExhaustedError(
            str(error),
            searches=evidence_manager.build_search_dicts(searches),
            usage=tracked_model.usage.copy(),
        ) from error
    except Exception as error:
        if not stop_emitted:
            try:
                emit_stop('error', error_type=type(error).__name__)
            except Exception:
                # T5: failure to report the terminal error must not replace
                # the original model/search/observer exception as the cause.
                LOGGER.exception('Observer failed while reporting stop(error).')
        raise VerificationError(
            f'{type(error).__name__}: {error}',
            searches=evidence_manager.build_search_dicts(searches),
            usage=tracked_model.usage.copy(),
        ) from error
    
    return None, evidence_manager.build_search_dicts(searches), tracked_model.usage
