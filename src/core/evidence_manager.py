import dataclasses

from src.core.types import GoogleSearchResult

def build_knowledge(past_searches: list[GoogleSearchResult]) -> str:
    knowledge = '\n'.join([s.result for s in past_searches])
    return 'N/A' if not knowledge else knowledge

def build_search_dicts(searches: list[GoogleSearchResult]) -> dict:
    serialized = []
    for search in searches:
        entry = {'query': search.query, 'result': search.result}
        if search.origin != 'search':
            entry['origin'] = search.origin
        if search.documents is not None:
            entry['documents'] = [
                {**dataclasses.asdict(document), 'doc_id': document.doc_id}
                for document in search.documents
            ]
        serialized.append(entry)
    return {'google_searches': serialized}

def get_query_history(past_searches: list[GoogleSearchResult]) -> list[str]:
    return [item.query for item in past_searches if item.origin == 'search']

def get_search_history(past_searches: list[GoogleSearchResult]) -> list[str]:
    return [item.result for item in past_searches if item.origin == 'search']
