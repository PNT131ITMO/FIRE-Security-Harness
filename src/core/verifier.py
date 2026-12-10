from __future__ import annotations

from typing import TYPE_CHECKING

from src.core.types import GoogleSearchResult, FinalAnswer
from src.core import evidence_manager, query_generator
from src.core.trace import TraceEmitter, emit_decision
from src.utils import text_utils

if TYPE_CHECKING:
    from src.core.agent import Model

def must_get_final_answer(
    atomic_fact: str,
    searches: list[GoogleSearchResult],
    model: Model,
    *,
    trace: TraceEmitter | None = None,
) -> tuple[FinalAnswer | None, dict | None]:
    full_prompt = query_generator.build_final_answer_prompt(
        atomic_claim=atomic_fact,
        knowledge='\n'.join(search.result for search in searches),
    )

    model_response, usage = model.generate(full_prompt)

    answer = text_utils.extract_json_from_output(model_response)

    if not answer:
        emit_decision(trace, 'final', 'invalid', reason='no_json')
        return None, usage
    if 'search_query' in answer:
        emit_decision(trace, 'final', 'invalid', reason='search_query_in_final')
        return None, usage
    
    final_answer = text_utils.normalize_label(answer.get('final_answer'))

    if final_answer is None:
        emit_decision(trace, 'final', 'invalid', reason='invalid_final_answer')
        return None, usage
    
    emit_decision(trace, 'final', 'final_answer', verdict=final_answer)
    return FinalAnswer(response=model_response, answer=final_answer), usage
