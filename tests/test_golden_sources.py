"""Integrity guard for golden-fixture metadata.

Each golden file records ``source_commit`` and LF-normalized SHA-256 hashes of
the source files it was captured from. This guard checks the metadata against
the content stored in git at that commit, not against the working tree, so it
stays valid after intentional production changes (ROADMAP 1.3.2+) and still
catches hashes taken from a CRLF checkout or from the wrong revision.
"""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import unittest

ROOT = Path(__file__).resolve().parent.parent
GOLDEN_DIR = Path(__file__).parent / 'golden'
GOLDEN_FILES = ['pipeline_prompts.json', 'retriever_outputs.json']
BASELINE_COMMIT = '7696485'


def lf_sha256(content: bytes) -> str:
    return hashlib.sha256(content.replace(b'\r\n', b'\n').replace(b'\r', b'\n')).hexdigest()


def git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(['git', *args], cwd=ROOT, capture_output=True)


def commit_available(commit: str) -> bool:
    return git('cat-file', '-e', f'{commit}^{{commit}}').returncode == 0


@unittest.skipUnless(shutil.which('git') and (ROOT / '.git').exists(), 'git repository required')
class GoldenSourceMetadataTests(unittest.TestCase):
    def test_hashes_match_recorded_source_commit(self):
        for name in GOLDEN_FILES:
            golden = json.loads((GOLDEN_DIR / name).read_text(encoding='utf-8'))
            commit = golden['source_commit']
            if not commit_available(commit):
                self.skipTest(f'{commit} not in local history (shallow clone?)')
            for path, recorded in golden['source_file_sha256'].items():
                with self.subTest(golden=name, path=path):
                    shown = git('show', f'{commit}:{path}')
                    self.assertEqual(shown.returncode, 0, shown.stderr.decode(errors='replace'))
                    self.assertEqual(recorded, lf_sha256(shown.stdout),
                                     'Recorded hash does not match LF content at source_commit')

    def test_recorded_sources_equal_fire_baseline(self):
        if not commit_available(BASELINE_COMMIT):
            self.skipTest(f'{BASELINE_COMMIT} not in local history')
        for name in GOLDEN_FILES:
            golden = json.loads((GOLDEN_DIR / name).read_text(encoding='utf-8'))
            for path in golden['source_file_sha256']:
                with self.subTest(golden=name, path=path):
                    baseline = git('show', f'{BASELINE_COMMIT}:{path}')
                    captured = git('show', f"{golden['source_commit']}:{path}")
                    self.assertEqual(lf_sha256(baseline.stdout), lf_sha256(captured.stdout),
                                     'Golden was captured from source that differs from baseline')


if __name__ == '__main__':
    unittest.main()
