from __future__ import annotations

from typing import TYPE_CHECKING
import logging
import hashlib
import time

from src.core.types import GoogleSearchResult, FinalAnswer
from src.core import evidence_manager, query_generator, retriever
from src.core.trace import TraceEmitter, callable_name, document_summary, emit_decision
from src.utils import text_utils
from src.utils.similarity import get_sentence_similarity
from src.utils.shared_config import validate_search_options

if TYPE_CHECKING:
    from src.core.agent import Model

LOGGER = logging.getLogger(__name__)

def legacy_search_fn(query: str, *, search_type: str, num_searches: int,
                     retrieval_index: int) -> GoogleSearchResult:
    return GoogleSearchResult(query=query, result=retriever.call_search(
        search_query=query, search_type=search_type, num_searches=num_searches))


def structured_search_fn(query: str, *, search_type: str, num_searches: int,
                         retrieval_index: int) -> GoogleSearchResult:
    documents = retriever.search_documents(query, search_type, num_searches)
    return GoogleSearchResult(query=query,
                              result=retriever.render_documents(documents, search_type),
                              documents=documents)


def final_answer_or_next_search(
    atomic_claim: str,
    past_searches: list[GoogleSearchResult],
    model: Model,
    diverse_prompt: bool = False,
    tolerance: int = 4,
    search_type: str = 'serper',
    num_searches: int = 3,
    search_fn=None,
    *,
    trace: TraceEmitter | None = None,
) -> tuple[FinalAnswer | GoogleSearchResult | None | str, dict | None]:
    if type(tolerance) is not int or tolerance < 2:
        raise ValueError('tolerance must be an integer >= 2.')
    
    validate_search_options(search_type, num_searches)

    knowledge = evidence_manager.build_knowledge(past_searches)

    full_prompt = query_generator.build_query_or_answer_prompt(
        atomic_claim=atomic_claim,
        knowledge=knowledge
    )

    query_history = evidence_manager.get_query_history(past_searches)
    search_history = evidence_manager.get_search_history(past_searches)

    if diverse_prompt:
        if len(query_history) >= 2:
            full_prompt += "Please pay attention to optimizing the query to make it more diverse and the retrieved knowledge is as different as possible."

        if len(search_history) >= tolerance - 1 and get_sentence_similarity(search_history[-1],
                                                                            search_history[-(tolerance - 1):-1],
                                                                            threshold=0.9) >= tolerance - 2:
            full_prompt += "\n\nPlease note! We have detected multiple very similar contents in the Knowledge section. Please optimize your query so that the retrieved knowledge is as different as possible."

        if len(query_history) >= tolerance - 1 and get_sentence_similarity(query_history[-1],
                                                                           query_history[-(tolerance - 1):-1],
                                                                           threshold=0.9) >= tolerance - 2:
            full_prompt += "\nPlease note that we have detected very similar content many times in the past query history. Please pay attention to optimizing the query to make it more diverse."

    model_response, usage = model.generate(full_prompt)

    answer_or_next_query = text_utils.extract_json_from_output(model_response)

    if answer_or_next_query is None:
        emit_decision(trace, 'decision', 'invalid', reason='no_json')
        LOGGER.info('Invalid model output: no JSON decision found.')
        return None, usage
    
    actions = {'final_answer', 'search_query'} & answer_or_next_query.keys()

    if len(actions) != 1:
        emit_decision(trace, 'decision', 'invalid', reason='not_exactly_one_action')
        LOGGER.info('Invalid model output: expected exactly one answer or search query.')
        return None, usage
    
    if 'final_answer' in answer_or_next_query:
        answer = text_utils.normalize_label(answer_or_next_query['final_answer'])

        if answer is None:
            emit_decision(trace, 'decision', 'invalid', reason='invalid_final_answer')
            LOGGER.info('Invalid model output: final_answer must be True or False.')
            return None, usage
        
        LOGGER.info('Decision: final_answer = %s', answer)
        emit_decision(trace, 'decision', 'final_answer', verdict=answer)
        
        return FinalAnswer(
            response=model_response,
            answer=answer,
        ), usage
    
    if 'search_query' in answer_or_next_query:
        query = answer_or_next_query['search_query']

        if not isinstance(query, str) or not query.strip():
            emit_decision(trace, 'decision', 'invalid', reason='invalid_search_query')
            LOGGER.info('Invalid model output: search_query must be a non-empty string.')
            return None, usage
        
        query = query.strip()

        LOGGER.info('Proposed search query: %s', query)

        if query_history:
            LOGGER.info('Checking query/evidence repetition with the embedding model...')
        
        if(
            len(query_history) >= tolerance - 1
            and get_sentence_similarity(
                query,
                query_history[-(tolerance - 1):],
                threshold=0.9,
            ) >= tolerance - 1
        ):
            LOGGER.info('Early stop: the proposed query repeats recent queries.')
            emit_decision(trace, 'decision', 'early_stop', reason='repeated_query', query=query)
            return '_Early_Stop', usage

        if (
            len(search_history) >= tolerance
            and get_sentence_similarity(
                search_history[-1],
                search_history[-tolerance:-1],
                threshold=0.9,
            ) >= tolerance - 1
        ):
            LOGGER.info('Early stop: recent searches return repeated evidence.')
            emit_decision(trace, 'decision', 'early_stop', reason='repeated_evidence', query=query)
            return '_Early_Stop', usage

        LOGGER.info('Searching %s (up to %s results)...', search_type.capitalize(), num_searches)

        emit_decision(trace, 'decision', 'search_request', query=query)
        active_search_fn = legacy_search_fn if search_fn is None else search_fn
        retrieval_index = len(query_history) + 1
        started = time.perf_counter()
        try:
            search_result = active_search_fn(query, search_type=search_type,
                                             num_searches=num_searches, retrieval_index=retrieval_index)
            latency = time.perf_counter() - started
            if not isinstance(search_result, GoogleSearchResult):
                raise TypeError('search_fn must return a GoogleSearchResult.')
            if not isinstance(search_result.result, str):
                raise TypeError('search_fn result must be a string.')
            if search_result.origin != 'search':
                raise ValueError("search_fn origin must be 'search'.")
            if search_result.query != query:
                raise ValueError('search_fn query must match the requested query.')
            if trace is not None:
                summaries = (None if search_result.documents is None else
                             [document_summary(doc) for doc in search_result.documents])
                result_hash = hashlib.sha256(search_result.result.encode('utf-8')).hexdigest()
        except Exception as error:
            if trace is not None:
                trace.emit('search', origin='search', retrieval_index=retrieval_index, query=query,
                           search_fn=callable_name(active_search_fn), status='error',
                           error_type=type(error).__name__, latency_s=time.perf_counter() - started,
                           result_sha256=None, result_chars=None, documents=None)
            raise

        # Observer failures here must not emit a second, misleading search(error).
        if trace is not None:
            trace.emit('search', origin='search', retrieval_index=retrieval_index, query=query,
                       search_fn=callable_name(active_search_fn), status='ok', error_type=None,
                       latency_s=latency, result_sha256=result_hash,
                       result_chars=len(search_result.result), documents=summaries)

        LOGGER.info('Retrieved evidence:\n%s', search_result.result)

        return search_result, usage
    
    emit_decision(trace, 'decision', 'invalid', reason='not_exactly_one_action')
    return None, usage
