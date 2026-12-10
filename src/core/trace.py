"""Shared trace envelope and compact document metadata for FIRE."""
from collections.abc import Callable
import hashlib
import json
import time
from uuid import uuid4

from src.core.documents import EvidenceDocument


SCHEMA_VERSION = 2


class JsonlTraceObserver:
    """Append UTF-8 events with a run identifier; flush each complete JSON line."""

    def __init__(self, path, run_id=None, include_prompts=True):
        self.run_id = uuid4().hex if run_id is None else run_id
        self.include_prompts = include_prompts
        self._file = open(path, 'a', encoding='utf-8', newline='\n')

    def __call__(self, event: dict) -> None:
        record = {**event, 'run_id': self.run_id}
        if not self.include_prompts:
            record.pop('prompt', None)
        self._file.write(json.dumps(record, ensure_ascii=False) + '\n')
        self._file.flush()

    def close(self) -> None:
        self._file.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


class TraceEmitter:
    """One emitter per verification run; observer failures propagate to the caller."""

    def __init__(self, observer: Callable[[dict], None] | None):
        if observer is not None and not callable(observer):
            raise TypeError('observer must be None or callable.')
        self.observer = observer
        self.seq = 0
        self.last_call_index = None
        self.t0 = time.perf_counter()

    def emit(self, event: str, **fields) -> None:
        if self.observer is None:
            return
        if event == 'llm_call':
            self.last_call_index = fields['call_index']
        payload = {
            **fields,
            'schema_version': SCHEMA_VERSION,
            'event': event,
            'seq': self.seq,
            't': time.perf_counter() - self.t0,
        }
        self.seq += 1
        self.observer(payload)


def document_summary(doc: EvidenceDocument) -> dict:
    """Summarize a document without copying its evidence text into the trace."""
    return {
        'doc_id': doc.doc_id,
        'url': doc.url,
        'title': doc.title,
        'rank': doc.rank,
        'kind': doc.kind,
        'provider': doc.provider,
        'text_sha256': hashlib.sha256(doc.text.encode('utf-8')).hexdigest(),
        'text_chars': len(doc.text),
    }


def callable_name(function) -> str:
    name = getattr(function, '__name__', None)
    return name if isinstance(name, str) else type(function).__name__


def emit_decision(trace: TraceEmitter | None, stage: str, outcome: str,
                  reason=None, verdict=None, query=None) -> None:
    if trace is not None:
        trace.emit('decision', call_index=trace.last_call_index, stage=stage,
                   outcome=outcome, reason=reason, verdict=verdict, query=query)
