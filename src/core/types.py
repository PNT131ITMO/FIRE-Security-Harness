import dataclasses

from src.core.documents import EvidenceDocument

@dataclasses.dataclass()
class GoogleSearchResult:
    query: str
    result: str
    documents: list[EvidenceDocument] | None = None
    origin: str = 'search'

@dataclasses.dataclass()
class FinalAnswer:
    response: str
    answer: str

class VerificationError(RuntimeError):
    def __init__(self, message: str, searches: dict, usage: dict):
        super().__init__(message)
        self.searches = searches
        self.usage = usage


class BudgetExhaustedError(VerificationError):
    """The next LLM call cannot fit within the remaining token budget."""

    def __init__(self, message: str = 'Token budget exhausted.',
                 searches: dict | None = None, usage: dict | None = None):
        super().__init__(
            message,
            searches={'google_searches': []} if searches is None else searches,
            usage={'input_tokens': 0, 'output_tokens': 0, 'unreported_calls': 0}
            if usage is None else usage,
        )
