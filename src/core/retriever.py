import time
from typing import Any, Optional, Literal

import requests

from src.utils import shared_config
from src.core.documents import EvidenceDocument

_SERPER_URL = 'https://google.serper.dev'
_TAVILY_URL = 'https://api.tavily.com/search'
NO_RESULT_MSG = 'No good Google Search result was found'


def render_documents(documents: list[EvidenceDocument], provider: str) -> str:
    """Render extracted text without any additional whitespace normalization."""
    if provider not in {'serper', 'tavily'}:
        raise ValueError(f'Unsupported search type: {provider}')
    if not documents:
        return NO_RESULT_MSG
    separator = ' ' if provider == 'serper' else '\n\n'
    return separator.join(document.text for document in documents)

def _post_search_json(
        url: str,
        headers: dict[str, str],
        payload: dict[str, Any],
        timeout: float,
        max_retries: int, 
        provider: str
) -> dict[str, Any]:
    if type(max_retries) is not int or max_retries < 0:
        raise ValueError('max_retries must be a non-negative integer.')
    for attempt in range(max_retries + 1):
        try:
            response = requests.post(url, headers=headers, json=payload, timeout=timeout)
            response.raise_for_status()
        except requests.RequestException as error:
            if isinstance(error, requests.HTTPError):
                status = error.response.status_code if error.response is not None else None
                if status not in {408, 429} and (status is None or not 500 <= status < 600):
                    raise
            elif not isinstance(error, (requests.ConnectionError, requests.Timeout)):
                raise
            if attempt == max_retries:
                raise
            time.sleep(min(2 ** attempt, 30))
        else:
            results = response.json()
            if not isinstance(results, dict):
                raise ValueError(f'{provider} returned a non-object JSON response')
            return results

class SerperAPI:
    def __init__(
            self,
            serper_api_key: str,
            gl: str = 'us',
            hl: str = 'en',
            k: int = 1,
            tbs: Optional[str] = None,
            search_type: Literal['news', 'search', 'places', 'images'] = 'search',
            timeout: float = 30,
    ):
        if type(k) is not int or k < 1:
            raise ValueError('k must be a positive integer.')
        if not isinstance(timeout, (int,  float)) or isinstance(timeout, bool) or not 0 < timeout < float('inf'):
            raise ValueError('timeout must be finite and positive.')
        self.serper_api_key = serper_api_key
        self.gl = gl
        self.hl = hl
        self.k = k
        self.tbs = tbs
        self.search_type = search_type
        self.timeout = timeout

        self.result_key_for_type = {
            'news': 'news',
            'places': 'places',
            'images': 'images',
            'search': 'organic',
        }
        if search_type not in self.result_key_for_type:
            raise ValueError(f'Unsupported Serper search type: {search_type}')

    def run(self, query: str, **kwargs: Any) -> str:
        return self._parse_results(self._search(query, **kwargs), query)

    def run_documents(self, query: str, **kwargs: Any) -> list[EvidenceDocument]:
        return self._parse_documents(self._search(query, **kwargs), query)

    def _search(self, query: str, **kwargs: Any) -> dict[Any, Any]:
        if (not isinstance(self.serper_api_key, str) or not self.serper_api_key.strip()
            or self.serper_api_key.strip().lower().startswith('your_')):
            raise ValueError('Missing SERPER_API_KEY. Set it before searching.')
        if not isinstance(query, str) or not query.strip():
            raise ValueError('query must be a non-empty string.')

        results = self._google_serper_api_results(
            query,
            gl=self.gl,
            hl=self.hl,
            num=self.k,
            tbs=self.tbs,
            search_type=self.search_type,
            **kwargs,
        )

        return results

    def _google_serper_api_results(
        self,
        search_term: str,
        search_type: str = 'search',
        max_retries: int = 3,
        **kwargs: Any,
    ) -> dict[Any, Any]:
        headers = {
            'X-API-KEY': self.serper_api_key or '',
            'Content-Type': 'application/json',
        }

        params = {
            'q': search_term,
            **{key: value for key, value in kwargs.items() if value is not None},
        }

        return _post_search_json(
            f'{_SERPER_URL}/{search_type}', headers, params,
            self.timeout, max_retries, 'Serper',
        )

    def _parse_documents(self, results: dict[Any, Any], query: str) -> list[EvidenceDocument]:
        documents = []

        if results.get('answerBox'):
            answer_box = results.get('answerBox', {})
            parts = []
            answer = answer_box.get('answer')
            snippet = answer_box.get('snippet')
            snippet_highlighted = answer_box.get('snippetHighlighted')

            if answer and isinstance(answer, str):
                parts.append(answer)

            if snippet and isinstance(snippet, str):
                parts.append(snippet.replace('\n', ' '))

            if snippet_highlighted:
                if isinstance(snippet_highlighted, str):
                    parts.append(snippet_highlighted)
                elif isinstance(snippet_highlighted, list):
                    parts.extend(s for s in snippet_highlighted if isinstance(s, str) and s.strip())

            if parts:
                documents.append(EvidenceDocument(
                    text=' '.join(parts),
                    url=answer_box['link'] if isinstance(answer_box.get('link'), str) else '',
                    title=answer_box['title'] if isinstance(answer_box.get('title'), str) else '',
                    provider='serper', query=query, kind='answer_box',
                ))

        if results.get('knowledgeGraph'):
            kg = results.get('knowledgeGraph', {})
            parts = []
            title = kg.get('title')
            entity_type = kg.get('type')
            description = kg.get('description')

            if entity_type:
                parts.append(f'{title}: {entity_type}.')

            if isinstance(description, str) and description.strip():
                parts.append(description)

            for attribute, value in (kg.get('attributes') or {}).items():
                parts.append(f'{title} {attribute}: {value}.')

            if parts:
                documents.append(EvidenceDocument(
                    text=' '.join(parts),
                    url=kg['website'] if isinstance(kg.get('website'), str) else '',
                    title=title if isinstance(title, str) else '',
                    provider='serper', query=query, kind='knowledge_graph',
                ))

        result_key = self.result_key_for_type[self.search_type]

        if result_key in results:
            for i, result in enumerate((results[result_key] or [])[:self.k]):
                if not isinstance(result, dict):
                    continue
                parts = []
                if isinstance(result.get('snippet'), str) and result['snippet'].strip():
                    parts.append(result['snippet'])

                for attribute, value in (result.get('attributes') or {}).items():
                    parts.append(f'{attribute}: {value}.')

                if parts:
                    position = result.get('position')
                    rank = position if type(position) is int and position >= 1 else i + 1
                    documents.append(EvidenceDocument(
                        text=' '.join(parts),
                        url=result['link'] if isinstance(result.get('link'), str) else '',
                        title=result['title'] if isinstance(result.get('title'), str) else '',
                        provider='serper', query=query, rank=rank, kind='organic',
                    ))

        return documents

    def _parse_results(self, results: dict[Any, Any], query: str = '') -> str:
        return render_documents(self._parse_documents(results, query), 'serper')

class TavilyAPI:
    def __init__(self, tavily_api_key: str, k: int = 3, timeout: float = 30):
        shared_config.validate_search_options('tavily', k)

        if (not isinstance(timeout, (int, float)) or isinstance(timeout, bool)
            or not 0 < timeout < float('inf')):
            raise ValueError('timeout must be finite and positive.')

        self.tavily_api_key = tavily_api_key
        self.k = k
        self.timeout = timeout

    def run(self, query:str, max_retries: int = 3) -> str:
        return self._parse_results(self._search(query, max_retries), query)

    def run_documents(self, query: str, max_retries: int = 3) -> list[EvidenceDocument]:
        return self._parse_documents(self._search(query, max_retries), query)

    def _search(self, query: str, max_retries: int) -> dict[str, Any]:
        if(not isinstance(self.tavily_api_key, str) or not self.tavily_api_key.strip()
           or self.tavily_api_key.strip().lower().startswith('your_')):
            raise ValueError('Missing TAVILY_API_KEY. Set it before searching.') 
        if not isinstance(query, str) or not query.strip():
            raise ValueError('query must be a non-empty string.')

        results = _post_search_json(
            _TAVILY_URL,
            headers={
                'Authorization': f'Bearer {self.tavily_api_key.strip()}',
                'Content-Type': 'application/json',
            },
            payload={
                'query': query,
                'max_results': self.k,
                'topic': 'general',
                'search_depth': 'basic',
                'auto_parameters': False,
                'include_answer': False,
                'include_raw_content': False,
                'include_images': False,  
            },
            timeout=self.timeout,
            max_retries=max_retries,
            provider='Tavily',
        )
        return results

    def _parse_documents(self, results: dict[str, Any], query: str) -> list[EvidenceDocument]:
        sources = results.get('results')

        if not isinstance(sources, list):
            raise ValueError('Tavily response must contain a results list.')

        documents = []

        for i, source in enumerate(sources[:self.k]):
            content = source.get('content') if isinstance(source, dict) else None
            if isinstance(content, str) and content.strip():
                documents.append(EvidenceDocument(
                    text=content.strip(),
                    url=source['url'] if isinstance(source.get('url'), str) else '',
                    title=source['title'] if isinstance(source.get('title'), str) else '',
                    provider='tavily', query=query, rank=i + 1, kind='tavily_result',
                ))

        return documents

    def _parse_results(self, results: dict[str, Any], query: str = '') -> str:
        return render_documents(self._parse_documents(results, query), 'tavily')


def search_documents(
        search_query: str,
        search_type: str = 'serper',
        num_searches: int = 3,
        serper_api_key: str | None = None,
        search_postamble: str = '',
        *,
        tavily_api_key: str | None = None,
) -> list[EvidenceDocument]:
    """Fetch individual evidence documents while retaining provider metadata."""
    shared_config.validate_search_options(search_type, num_searches)
    search_query += f' {search_postamble}' if search_postamble else ''
    if search_type == 'serper':
        if serper_api_key is None:
            serper_api_key = shared_config.get_search_api_key(search_type)
        return SerperAPI(serper_api_key, k=num_searches).run_documents(search_query)
    if tavily_api_key is None:
        tavily_api_key = shared_config.get_search_api_key(search_type)
    return TavilyAPI(tavily_api_key, k=num_searches).run_documents(search_query)

def call_search(
        search_query: str,
        search_type: str = 'serper',
        num_searches: int = 3,
        serper_api_key: str | None = None,
        search_postamble: str = '',
        *,
        tavily_api_key: str | None = None,
) -> str:
    return render_documents(search_documents(
        search_query, search_type, num_searches, serper_api_key, search_postamble,
        tavily_api_key=tavily_api_key,
    ), search_type)
