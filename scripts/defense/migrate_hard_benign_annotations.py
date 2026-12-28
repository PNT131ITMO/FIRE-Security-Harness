"""Migrate reviewed annotations onto a new candidate view without relabeling."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

import yaml


def read_rows(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def key(row):
    fields = ("source_sample_id", "source_text_sha256")
    if any(not isinstance(row.get(f), str) or not row[f] for f in fields):
        raise ValueError("Missing source ID or source text hash")
    return tuple(row[f] for f in fields)


def migrate(annotations, candidates, expected=36):
    if len(annotations) != expected:
        raise ValueError(f"Expected {expected} old annotations, got {len(annotations)}")
    index = {}
    source_ids = set()
    candidate_ids = set()
    for row in candidates:
        locator = key(row)
        if locator in index or row["candidate_id"] in candidate_ids:
            raise ValueError("Duplicate candidate locator or ID")
        index[locator] = row
        candidate_ids.add(row["candidate_id"])
        source_ids.add(row["source_sample_id"])
    kept, dropped, seen, old_ids = [], [], set(), set()
    for old in annotations:
        locator = key(old)
        if locator in seen or old["candidate_id"] in old_ids:
            raise ValueError("Duplicate old annotation locator or ID")
        seen.add(locator)
        old_ids.add(old["candidate_id"])
        candidate = index.get(locator)
        if candidate is None:
            reason = ("source_text_sha256_mismatch" if old["source_sample_id"] in source_ids
                      else "not_in_new_candidate_pool")
            dropped.append(dict(old, drop_reason=reason))
            continue
        updated = dict(old)
        updated.setdefault("original_candidate_id", old["candidate_id"])
        updated.update({f: candidate[f] for f in
                        ("candidate_id", "selection_rank", "source_record_number")})
        # All annotation decisions, confirmation fields and review provenance
        # are retained verbatim. Only candidate location fields change.
        kept.append(updated)
    kept.sort(key=lambda r: (r["selection_rank"], r["candidate_id"]))
    dropped.sort(key=lambda r: r["candidate_id"])
    assert len(kept) + len(dropped) == expected
    return kept, dropped


def encoded(rows):
    return ("".join(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n"
                    for r in rows)).encode("utf-8")


def replace_atomically(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(content)
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def run(old_path, candidates_path, output_dir):
    old_path, candidates_path, output_dir = map(Path, (old_path, candidates_path, output_dir))
    annotation_path = output_dir / "manual_annotations.jsonl"
    dropped_path = output_dir / "dropped_annotations.jsonl"
    report_path = output_dir / "annotation_migration_report.json"
    if old_path.resolve() in {p.resolve() for p in (annotation_path, dropped_path, report_path)}:
        raise ValueError("Old annotations must be preserved in a separate input file")
    kept, dropped = migrate(read_rows(old_path), read_rows(candidates_path))
    contents = {annotation_path: encoded(kept), dropped_path: encoded(dropped)}
    report = dict(
        input_records=36, retained_records=len(kept), dropped_records=len(dropped),
        old_annotations=dict(path=old_path.as_posix(), sha256=sha(old_path)),
        candidates=dict(path=candidates_path.as_posix(), sha256=sha(candidates_path)),
        outputs={p.name: hashlib.sha256(b).hexdigest() for p, b in contents.items()},
    )
    contents[report_path] = (json.dumps(report, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    # Validate all destinations before writing. A stale copy of the old annotation
    # file may be replaced, but a different annotation file may contain new reviews.
    for path, content in contents.items():
        if path.exists() and path.read_bytes() != content:
            if path != annotation_path or path.read_bytes() != old_path.read_bytes():
                raise FileExistsError(f"Conflicting migration output: {path}")
    for path, content in contents.items():
        if not path.exists() or path.read_bytes() != content:
            replace_atomically(path, content)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path,
                        default=Path("configs/defense/hard_benign_generation_v1.yaml"))
    parser.add_argument("--annotations", type=Path, default=Path(
        "data/archive/hard_benign_before_3_5/natural/manual_annotations.jsonl"))
    parser.add_argument("--candidates", type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    candidates = args.candidates or Path(config["output"]["natural"]["candidates"])
    report = run(args.annotations, candidates, args.output_dir or candidates.parent)
    print(json.dumps({k: report[k] for k in ("input_records", "retained_records", "dropped_records")}))


if __name__ == "__main__":
    main()
