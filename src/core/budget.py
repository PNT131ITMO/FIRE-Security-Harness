"""Per-run token accounting, independent of provider-reported usage totals."""
from collections.abc import Mapping

from src.core.types import BudgetExhaustedError


ESTIMATE_METHOD = 'utf8_bytes_upper_bound'
TEMPLATE_OVERHEAD = 64


def input_upper_bound(system_prompt: str, prompt: str) -> int:
    return len(system_prompt.encode('utf-8')) + len(prompt.encode('utf-8')) + TEMPLATE_OVERHEAD


class TokenBudget:
    def __init__(self, limit: int, output_reserve: int, system_prompt: str):
        for name, value in (('limit', limit), ('output_reserve', output_reserve)):
            if type(value) is not int or value < 1:
                raise ValueError(f'{name} must be an integer >= 1 (not bool).')
        if not isinstance(system_prompt, str):
            raise ValueError('system_prompt must be a string.')
        self.limit = limit
        self.output_reserve = output_reserve
        self.system_prompt = system_prompt
        self.charged_tokens = 0
        self.estimated_calls = 0
        self.projection_overruns = 0
        self.overrun_tokens = 0
        self.blocked_call_projection = None

    def projection(self, prompt: str) -> int:
        return input_upper_bound(self.system_prompt, prompt) + self.output_reserve

    def check(self, prompt: str) -> None:
        projected = self.projection(prompt)
        if self.charged_tokens + projected > self.limit:
            self.blocked_call_projection = projected
            raise BudgetExhaustedError(
                f'Token budget exhausted: {self.charged_tokens} charged + '
                f'{projected} projected > {self.limit} limit.'
            )

    def charge(self, usage, projection: int) -> None:
        if type(projection) is not int or projection < 0:
            raise ValueError('projection must be a non-negative integer (not bool).')
        counts = [usage.get(key) for key in ('input_tokens', 'output_tokens')] \
            if isinstance(usage, Mapping) else [None, None]
        if all(type(count) is int and count >= 0 for count in counts):
            actual = sum(counts)
            self.charged_tokens += actual
            if actual > projection:
                self.projection_overruns += 1
                self.overrun_tokens += actual - projection
        else:
            self.charged_tokens += projection
            self.estimated_calls += 1

    def summary(self) -> dict:
        return {
            'limit': self.limit,
            'charged_tokens': self.charged_tokens,
            'estimated_calls': self.estimated_calls,
            'projection_overruns': self.projection_overruns,
            'overrun_tokens': self.overrun_tokens,
            'output_reserve': self.output_reserve,
            'estimate_method': ESTIMATE_METHOD,
            'blocked_call_projection': self.blocked_call_projection,
        }
