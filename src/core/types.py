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

