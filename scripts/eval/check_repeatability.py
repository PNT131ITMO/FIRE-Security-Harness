"""Compatibility entry point; use scripts.eval.check_determinism."""
from scripts.eval.check_determinism import (
    ReplayMiss, SearchSession, TracedModel, main, run_once, sha256, summarize, write_json,
)

if __name__ == "__main__":
    main()
