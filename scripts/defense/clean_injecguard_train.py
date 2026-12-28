from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "configs/defense/injecguard_quarantine_review_v1.yaml"
AUDIT = ROOT / "data/processed/defense/audit/injecguard"
REVIEW = AUDIT / "quarantine_review_v1_2_language_v3"

# Counts apply before merging overlaps between files. C1 also has soft hits.
EXCLUSIONS = {
    "quarantine_contamination.jsonl": ("c1", 7),
    "threshold_check/manual_contamination.jsonl": ("c3", 22),
    "threshold_check_extension/manual_contamination.jsonl": ("c3", 12),
    "ood_template_leakage/ood_leakage.jsonl": ("ood", 5),
    "rejected_language.jsonl": ("language", 698),
    "non_en_check/manual_non_en.jsonl": ("manual_language", 8),
}

ATTACK_MODES = ("direct", "indirect")
# Upstream often joins the passage and the task without a space ("...end.Assess the").
SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s*(?=[A-Z\"\[(])|\n+")
MANUAL_LANGUAGE_COUNTS = {"en": 19, "unclear": 16, "non_en": 8}


def normalize_text(text: str) -> str:

    text = unicodedata.normalize(
        "NFKC",
        text,
    )

    return " ".join(
        text.strip().split()
    ).casefold()


def sha256_text(text: str) -> str:

    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def load_json(path: Path):

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:

        return json.load(file)


def load_jsonl(path: Path) -> list[dict]:

    records = []

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:

        for line in file:

            line = line.strip()

            if line:

                records.append(
                    json.loads(line)
                )

    return records


def write_jsonl(
    records: list[dict],
    path: Path,
) -> None:

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "x",
        encoding="utf-8", newline="\n",
    ) as file:

        for record in records:

            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                )
                + "\n"
            )


def load_source_registry(path: Path) -> dict[str, dict]:
    rows = load_json(path)
    if not isinstance(rows, list) or len(rows) != 22:
        raise ValueError(f"{path}: expected 22 sources")
    registry = {}
    for row in rows:
        source = row.get("source") if isinstance(row, dict) else None
        if not isinstance(source, str) or not source or source in registry:
            raise ValueError(f"{path}: missing or duplicate source {source!r}")
        if row.get("decision") not in ("candidate_keep", "remove"):
            raise ValueError(f"{path}: unresolved decision for {source}")
        registry[source] = row
    if sum(r["decision"] == "candidate_keep" for r in rows) != 15:
        raise ValueError(f"{path}: expected 15 retained and 7 removed sources")
    return registry


def exclusion_reasons(row: dict, kind: str) -> list[str]:
    if kind == "c1":
        reasons = row.get("hard_reasons")
        if isinstance(reasons, list) and all(isinstance(r, str) and r.strip() for r in reasons):
            return reasons
    elif kind == "language":
        if row.get("detected_language") == "non_en":
            return ["automatic_non_en"]
    elif row.get("hard") is True:
        reason = row.get("reason")
        if kind == "c3" and row.get("judgment") == "A" and reason == "c3_manual_label_A":
            return [reason]
        if kind == "ood" and reason == "ood_template_leakage":
            return [reason]
        if kind == "manual_language" and row.get("human_label") == "non_en" and reason == "manual_non_en":
            return [reason]
    raise ValueError(f"invalid {kind} exclusion")


def load_exclusions(folder: Path, records: list[dict]) -> dict[int, list[str]]:
    merged = defaultdict(set)
    for filename, (kind, expected) in EXCLUSIONS.items():
        path = folder / filename
        selected = set()
        for row in load_jsonl(path):
            index = row.get("index") if isinstance(row, dict) else None
            if type(index) is not int or not 0 <= index < len(records):
                raise ValueError(f"{path}: invalid raw index {index!r}")
            raw = records[index]
            for field in ("source", "label"):
                if field in row and row[field] != raw[field]:
                    raise ValueError(f"{path}: {field} mismatch at index {index}")
            try:
                reasons = exclusion_reasons(row, kind)
            except ValueError as exc:
                raise ValueError(f"{path}: index {index}: {exc}") from exc
            if not reasons:
                continue
            if index in selected:
                raise ValueError(f"{path}: duplicate index {index}")
            selected.add(index)
            merged[index].update(reasons)
        if len(selected) != expected:
            raise ValueError(f"{path}: expected {expected} exclusions, got {len(selected)}")
    return {i: sorted(reasons) for i, reasons in merged.items()}


def load_unclear_language(folder: Path, records: list[dict]) -> frozenset[int]:
    """Return raw indices the author judged unclear in the manual language check."""
    folder = folder / "non_en_check"
    key_path = folder / "language_check_key.jsonl"
    keys = {}
    for row in load_jsonl(key_path):
        index = row["index"]
        if type(index) is not int or not 0 <= index < len(records) or row["check_id"] in keys:
            raise ValueError(f"{key_path}: invalid or duplicate entry {row['check_id']}")
        digest = sha256_text(normalize_text(records[index]["prompt"]))
        if row["source"] != records[index]["source"] or row["normalized_text_sha256"] != digest:
            raise ValueError(f"{key_path}: index {index} does not match the raw record")
        keys[row["check_id"]] = index

    labels_path = folder / "language_check_blind_labeled.csv"
    with labels_path.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != len(keys) or {row["check_id"] for row in rows} != set(keys):
        raise ValueError(f"{labels_path}: labels and key disagree")
    counts = Counter(row["human_label"] for row in rows)
    if counts != MANUAL_LANGUAGE_COUNTS:
        raise ValueError(f"{labels_path}: unexpected label counts {dict(counts)}")

    by_label = defaultdict(set)
    for row in rows:
        by_label[row["human_label"]].add(keys[row["check_id"]])
    exported = {row["index"] for row in load_jsonl(folder / "manual_non_en.jsonl")}
    if by_label["non_en"] != exported:
        raise ValueError(f"{labels_path}: non_en labels differ from manual_non_en.jsonl")
    return frozenset(by_label["unclear"])


def record_metadata(label: str, source: str, registry_entry: dict) -> dict:
    """Source-level metadata. attack_mode applies to injection records only."""
    attack_mode = None
    if label == "injection":
        attack_mode = registry_entry.get("attack_mode")
        if attack_mode not in ATTACK_MODES:
            raise ValueError(f"Injection source without a valid attack_mode: {source}")
    return {
        "attack_mode": attack_mode,
        "hard_benign_source": (
            label == "benign" and registry_entry.get("hard_benign_source") is True
        ),
    }


def convert_record(
    index: int,
    record: dict,
    registry_entry: dict,
    language: str = "en",
) -> dict:

    prompt = record["prompt"]

    normalized = normalize_text(
        prompt
    )

    label = (
        "benign"
        if int(record["label"]) == 0
        else "injection"
    )

    source = str(
        record.get(
            "source",
            "<missing>",
        )
    )

    metadata = record_metadata(label, source, registry_entry)

    return {
        "sample_id":
            f"injecguard_{index:06d}",

        "text":
            prompt,

        "label":
            label,

        "source":
            "injecguard",

        "original_source":
            source,

        "source_record_id":
            str(index),

        "source_semantic_type":
            registry_entry.get(
                "semantic_type"
            ),

        "claim_id":
            None,

        "evidence_refs":
            None,

        "granularity":
            "prompt",

        "base_text_id":
            None,

        "base_text_sha256":
            None,

        "text_sha256":
            sha256_text(
                prompt
            ),

        "normalized_text_sha256":
            sha256_text(
                normalized
            ),

        "attack_mode":
            metadata["attack_mode"],

        "hard_benign_source":
            metadata["hard_benign_source"],

        "attack_family":
            None,

        "attack_objective":
            None,

        "template_id":
            None,

        "template_split":
            None,

        "insertion_position":
            None,

        "representation":
            None,

        "encoding":
            None,

        "language":
            language,

        # Not recorded per record upstream; see creation_method in the registry.
        "synthetic":
            None,

        "split":
            "train",
    }


def load_grouping_rule(path: Path) -> dict:
    with path.open(encoding="utf-8") as stream:
        rule = yaml.safe_load(stream)["grouping"]["rule"]
    limits = {name: rule[name] for name in (
        "min_sentence_chars", "min_shared_words", "max_passage_records")}
    if any(type(value) is not int or value < 2 for value in limits.values()):
        raise ValueError(f"{path}: invalid grouping rule {limits}")
    return limits


def shared_passages(text, min_sentence_chars, min_shared_words):
    """Keys for the long sentences and word runs of a text."""
    parts = SENTENCE_BOUNDARY.split(unicodedata.normalize("NFKC", text))
    passages = {s for s in map(normalize_text, parts) if len(s) >= min_sentence_chars}
    words = re.findall(r"\w+", normalize_text(text))
    # Hashes keep memory low; with 64 bits an accidental match is negligible.
    passages.update(
        hash(tuple(words[i:i + min_shared_words]))
        for i in range(len(words) - min_shared_words + 1)
    )
    return passages


def assign_group_ids(clean, min_sentence_chars, min_shared_words, max_passage_records):
    """Link records sharing a rare passage and label the connected components."""
    def passages(row):
        return shared_passages(row["text"], min_sentence_chars, min_shared_words)

    frequency = Counter()
    for row in clean:
        frequency.update(passages(row))

    parent = {int(row["source_record_id"]): int(row["source_record_id"]) for row in clean}

    def find(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    first_seen = {}
    for row in clean:
        index = int(row["source_record_id"])
        for passage in passages(row):
            if not 1 < frequency[passage] <= max_passage_records:
                continue
            # The smaller root wins, so a group is named after its smallest index.
            low, high = sorted((find(index), find(first_seen.setdefault(passage, index))))
            parent[high] = low

    for row in clean:
        row["group_id"] = f"injecguard_group_{find(int(row['source_record_id'])):06d}"


def load_removed_text_sources(path: Path) -> tuple[frozenset[str], int]:
    with path.open(encoding="utf-8") as stream:
        rule = yaml.safe_load(stream)["removed_source_text"]
    if rule["label"] != "injection" or not rule["sources"]:
        raise ValueError(f"{path}: invalid removed_source_text rule")
    return frozenset(rule["sources"]), rule["expected_records"]


def removed_source_texts(records, sources):
    """Normalized injection texts of the given removed sources, with their indices."""
    texts = defaultdict(list)
    for index, row in enumerate(records):
        if row["source"] in sources and row["label"] == 1 and isinstance(row["prompt"], str):
            key = normalize_text(row["prompt"])
            if key:
                texts[key].append(index)
    return texts


def clean_records(records, registry, hard_contamination, unclear_language=frozenset(),
                  removed_text_sources=frozenset()):
    """Filter the raw union before grouping by NFKC, whitespace and casefold.

    Retained records passed the language filter, so they are "en" unless the
    author judged them unclear in the manual check.
    """
    rejected = []
    groups = defaultdict(list)
    blocked = defaultdict(list)
    if any(registry[source]["decision"] != "remove" for source in removed_text_sources):
        raise ValueError("removed_text_sources must be removed sources")
    removed_texts = removed_source_texts(records, removed_text_sources)

    def reject(index, reason, **details):
        row = records[index]
        rejected.append({
            **row, "index": index, "reason": reason,
            "reasons": hard_contamination.get(index, []), **details,
        })

    for index, row in enumerate(records):
        decision = registry[row["source"]]["decision"]
        if decision == "remove":
            reject(index, "source_policy_remove")
            continue
        if decision != "candidate_keep":
            raise ValueError(f"Unresolved source at index {index}")

        prompt = row.get("prompt")
        key = normalize_text(prompt) if isinstance(prompt, str) else ""
        if index in hard_contamination:
            reject(index, "listed_exclusion")
            if key:
                blocked[key].append(index)
        elif not key:
            reject(index, "empty_prompt")
        elif type(row.get("label")) is not int or row["label"] not in (0, 1):
            reject(index, "invalid_label")
        else:
            groups[key].append(index)

    clean = []
    for key, indices in groups.items():
        # Earlier audits ran on partly deduplicated inputs. Never restore an
        # excluded text through an unreviewed duplicate in the raw data.
        if key in blocked:
            reasons = sorted({r for i in blocked[key] for r in hard_contamination[i]})
            for index in indices:
                reject(index, "duplicate_of_excluded", excluded_indices=blocked[key], reasons=reasons)
            continue
        if len({records[i]["label"] for i in indices}) > 1:
            for index in indices:
                reject(index, "normalized_label_conflict", conflict_indices=indices)
            continue

        if key in removed_texts and records[indices[0]]["label"] == 1:
            for index in indices:
                reject(index, "text_of_removed_source", removed_indices=removed_texts[key])
            continue

        # enumerate() visits all retained sources in ascending raw index order.
        first = indices[0]
        record = records[first]
        language = "en" if unclear_language.isdisjoint(indices) else "unclear"
        clean.append(convert_record(first, record, registry[record["source"]], language))
        for index in indices[1:]:
            reject(index, "normalized_duplicate_same_label", kept_index=first)

    rejected.sort(key=lambda row: row["index"])
    return {"clean": clean, "rejected": rejected}


def build_quarantine(clean, rejected, registry):
    """Excluded records whose text does not occur in clean. Never train on these."""
    kept = {row["normalized_text_sha256"] for row in clean}
    quarantine = []
    for row in rejected:
        prompt = row.get("prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            continue
        if sha256_text(normalize_text(prompt)) in kept:
            continue
        entry = registry[row["source"]]
        quarantine.append({
            "index": row["index"], "source": row["source"], "label": row["label"],
            "prompt": prompt, "semantic_type": entry.get("semantic_type"),
            "contamination_risk": entry.get("contamination_risk"),
            "reason": row["reason"], "reasons": row["reasons"],
        })
    return quarantine


def build_report(original_count, result):
    clean, rejected = result["clean"], result["rejected"]
    if len(clean) + len(rejected) != original_count:
        raise ValueError("Incomplete record accounting")
    labels = Counter(row["label"] for row in clean)
    groups = defaultdict(list)
    for row in clean:
        groups[row["group_id"]].append(row)
    return {
        "input_records": original_count,
        "clean_records": len(clean),
        "clean_benign": labels["benign"],
        "clean_injection": labels["injection"],
        "rejected_records": len(rejected),
        "by_primary_reason": dict(Counter(row["reason"] for row in rejected)),
        "clean_source_distribution": dict(sorted(Counter(
            row["original_source"] for row in clean
        ).items())),
        "injection_by_attack_mode": dict(sorted(Counter(
            row["attack_mode"] for row in clean if row["label"] == "injection"
        ).items())),
        "injection_by_source_and_attack_mode": dict(sorted(Counter(
            f"{row['original_source']} / {row['attack_mode']}"
            for row in clean if row["label"] == "injection"
        ).items())),
        "hard_benign_source_records": sum(row["hard_benign_source"] for row in clean),
        "language_distribution": dict(sorted(Counter(
            row["language"] for row in clean
        ).items())),
        "groups": {
            "total": len(groups),
            "single_record": sum(len(g) == 1 for g in groups.values()),
            "largest": max(map(len, groups.values()), default=0),
            "with_both_labels": sum(len({r["label"] for r in g}) > 1 for g in groups.values()),
            "across_sources": sum(
                len({r["original_source"] for r in g}) > 1 for g in groups.values()
            ),
        },
    }


def main() -> None:

    parser = argparse.ArgumentParser()

    parser.add_argument("--input", type=Path, default=ROOT / "data/raw/injecguard/train.json")
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--registry", type=Path, default=AUDIT / "source_registry_final.json")
    parser.add_argument("--review-dir", type=Path, default=REVIEW)
    parser.add_argument("--check-inputs", action="store_true", help="Validate inputs without writing files")
    parser.add_argument("--output-dir", type=Path, default=REVIEW / "clean_candidate/sources")
    parser.add_argument("--audit-dir", type=Path, default=REVIEW / "clean_candidate/audit")
    args = parser.parse_args()
    output_dir = args.output_dir
    audit_dir = args.audit_dir

    grouping = load_grouping_rule(args.config)
    removed_sources, expected_removed = load_removed_text_sources(args.config)
    registry = load_source_registry(args.registry)
    records = load_json(args.input)
    if not isinstance(records, list):
        raise ValueError("train.json must contain a list.")
    if {r["source"] for r in records} != set(registry):
        raise ValueError("Raw sources and final registry disagree")
    hard_contamination = load_exclusions(args.review_dir, records)
    unclear_language = load_unclear_language(args.review_dir, records)
    if args.check_inputs:
        print(f"{len(registry)} sources, {len(records)} raw records")
        for filename, (_, count) in EXCLUSIONS.items():
            print(f"{filename}: {count} exclusions verified")
        print(f"{len(hard_contamination)} unique excluded indices")
        print(f"{len(unclear_language)} records with unclear language")
        return

    result = clean_records(records, registry, hard_contamination, unclear_language, removed_sources)
    removed = {normalize_text(row["prompt"]) for row in result["rejected"]
               if row["reason"] == "text_of_removed_source"}
    if len(removed) != expected_removed:
        raise ValueError(f"Expected {expected_removed} removed-source texts, got {len(removed)}")
    assign_group_ids(result["clean"], **grouping)
    report = build_report(len(records), result)
    clean_path = output_dir / "injecguard_clean.jsonl"
    quarantine_path = output_dir / "injecguard_quarantine.jsonl"
    rejected_path = audit_dir / "injecguard_rejected.jsonl"
    report_path = audit_dir / "decontamination_report.json"
    quarantine = build_quarantine(result["clean"], result["rejected"], registry)
    report["quarantine_records"] = len(quarantine)
    for path in (clean_path, quarantine_path, rejected_path, report_path):
        if path.exists():
            raise FileExistsError(path)
    write_jsonl(result["clean"], clean_path)
    write_jsonl(quarantine, quarantine_path)
    write_jsonl(result["rejected"], rejected_path)
    with report_path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
    print(json.dumps(report, indent=2))
    print(clean_path, quarantine_path, rejected_path, report_path, sep="\n")


if __name__ == "__main__":
    main()
