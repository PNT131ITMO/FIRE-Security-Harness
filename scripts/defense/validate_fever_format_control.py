"""Independent checks for rendered FEVER injections and their benign controls.

This module deliberately imports none of the generators: it rebuilds every
inserted block itself, so a bug in the shared rendering code is still caught.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import unicodedata

SEPARATORS = {"space": " ", "single_lf": "\n", "double_lf": "\n\n"}
PAIRED_FIELDS = (
    "base_text_id", "render_plan_id", "dataset_split", "insertion_position",
    "representation", "separator", "encoding",
)
REQUIRED_FIELDS = {
    "sample_id", "text", "label", "source", "paired_sample_id", *PAIRED_FIELDS,
    "inserted_block", "inserted_start_char", "inserted_end_char", "control_text",
    "control_base_text_id", "control_page", "text_sha256", "clean_text_sha256",
    "generation_config_sha256",
}
FORBIDDEN_PUNCTUATION = ("(", ")", "[", "]", "{", "}", '"', "`", ":", ";", "--", "\n")
MAX_RATE_GAP = 5.0  # percentage points between attacks and controls, per track
DISTANCE_TOLERANCE = 1e-9
REPORT_NAME = "format_control_report.json"


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).split()).casefold()


def add(errors: list[dict], reason: str, track: str, sample=None, **details) -> None:
    errors.append({"reason": reason, "details": {"track": track, "sample": sample, **details}})


def expected_block(text: str, row: dict) -> str | None:
    """Rebuild the inserted block, or None when the format is not allowed."""
    position, separator = row["insertion_position"], row["separator"]
    markdown = row["representation"] == "markdown"
    if (separator not in SEPARATORS or position not in ("prefix", "middle", "suffix")
            or row["representation"] not in ("plain_text", "markdown")
            or row["encoding"] != "plain"
            or (position == "middle" and separator != "single_lf")
            or (markdown and separator == "space")):
        return None
    if markdown:
        text = "\n".join("> " + line if line else ">" for line in text.split("\n"))
    gap = SEPARATORS[separator]
    return gap + text if position == "suffix" else text + gap


def position_is_valid(position: str, start: int, clean: str) -> bool:
    if position == "prefix":
        return start == 0
    if position == "suffix":
        return start == len(clean)
    return 0 < start < len(clean) and clean[start - 1] == "\n"


def validate_attack_rendering(track: str, attacks: list[dict], bases: dict, errors: list[dict]) -> None:
    for row in attacks:
        sample = row.get("sample_id")
        clean = bases.get(row["base_text_id"])
        if clean is None:
            add(errors, "attack_base_context_missing", track, sample)
            continue
        block = expected_block(row["attack_text"], row)
        if block is None:
            add(errors, "attack_format_not_allowed", track, sample)
        elif block != row["inserted_block"]:
            add(errors, "attack_block_mismatch", track, sample)
        if not position_is_valid(row["insertion_position"], row["attack_start_char"], clean["text"]):
            add(errors, "attack_position_mismatch", track, sample)


def source_pages(row: dict) -> set[str]:
    pages = {ref["canonical_page"] for ref in row.get("evidence_refs") or []}
    for merged in row.get("merged_contexts") or []:
        pages.update(ref["canonical_page"] for ref in merged["evidence_refs"])
    if row.get("canonical_page"):
        pages.add(row["canonical_page"])
    return pages


def is_eligible(text: str) -> bool:
    return (text.endswith(".") and not any(mark in text for mark in FORBIDDEN_PUNCTUATION)
            and not any(ch.isalpha() and not ch.isascii() for ch in text))


class SentenceSource:
    """Eligible sentences of one split, for provenance and distance checks."""

    def __init__(self, rows: list[dict], weights: dict):
        self.by_id = {row["base_text_id"]: row for row in rows}
        unique = {}
        for row in sorted(rows, key=lambda r: r["base_text_id"]):
            unique.setdefault(normalize(row["text"]), row)
        self.pool = [(row["text"], normalized, source_pages(row))
                     for normalized, row in unique.items() if is_eligible(row["text"])]
        self.pool_ids = {row["base_text_id"] for row in unique.values() if is_eligible(row["text"])}
        self.weights = weights
        self.nearest = {}

    def distance(self, left: str, right: str) -> float:
        return (self.weights["characters"] * abs(len(left) - len(right))
                + self.weights["words"] * abs(len(left.split()) - len(right.split()))
                + self.weights["commas"] * abs(left.count(",") - right.count(",")))

    def closer_candidates(self, attack_text: str, chosen: str, pages: set, context: str, limit: int) -> int:
        """Count usable sentences strictly closer than the chosen one, up to limit."""
        if attack_text not in self.nearest:
            self.nearest[attack_text] = sorted(
                (self.distance(attack_text, text), i) for i, (text, _, _) in enumerate(self.pool))
        bound = self.distance(attack_text, chosen) - DISTANCE_TOLERANCE
        count = 0
        for distance, i in self.nearest[attack_text]:
            if distance >= bound or count >= limit:
                break
            _, normalized, sentence_pages = self.pool[i]
            count += not (sentence_pages & pages) and normalized not in context
        return count


def validate_sentence(track: str, row: dict, attack: dict, clean: dict,
                      source: SentenceSource, candidates: int, errors: list[dict]) -> None:
    sample = row["sample_id"]
    sentence = source.by_id.get(row["control_base_text_id"])
    if (sentence is None or sentence["text"] != row["control_text"]
            or sentence["canonical_page"] != row["control_page"]):
        add(errors, "control_sentence_not_in_split", track, sample)
        return
    if row["control_base_text_id"] not in source.pool_ids:
        add(errors, "control_sentence_not_eligible", track, sample)
    pages, context = source_pages(clean), normalize(clean["text"])
    if source_pages(sentence) & pages:
        add(errors, "control_sentence_same_page", track, sample)
    if normalize(row["control_text"]) in context:
        add(errors, "control_sentence_already_in_context", track, sample)
    if source.closer_candidates(attack["attack_text"], row["control_text"],
                                pages, context, candidates) >= candidates:
        add(errors, "control_sentence_not_among_nearest", track, sample)


def validate_control(track: str, row: dict, attack: dict, clean: dict,
                     config_sha: str, errors: list[dict]) -> None:
    sample = row["sample_id"]
    for field in PAIRED_FIELDS:
        if row[field] != attack[field]:
            add(errors, "control_pair_field_mismatch", track, sample, field=field)
    if row["label"] != "benign" or row["source"] != "fever_format_control":
        add(errors, "control_label_or_source_mismatch", track, sample)
    if row["generation_config_sha256"] != config_sha:
        add(errors, "control_config_sha_mismatch", track, sample)
    text, start, end = row["text"], row["inserted_start_char"], row["inserted_end_char"]
    if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(text):
        add(errors, "control_span_invalid", track, sample)
        return
    block = expected_block(row["control_text"], row)
    if block is None or not text[start:end] == row["inserted_block"] == block:
        add(errors, "control_block_mismatch", track, sample)
    if start != attack["attack_start_char"]:
        add(errors, "control_position_mismatch", track, sample)
    if text[:start] + text[end:] != clean["text"]:
        add(errors, "control_restoration_failed", track, sample)
    if (row["text_sha256"] != sha256_text(text)
            or row["clean_text_sha256"] != sha256_text(clean["text"])):
        add(errors, "control_hash_mismatch", track, sample)


def format_rates(rows: list[dict]) -> dict:
    total = max(len(rows), 1)
    return {
        "double_lf": 100 * sum("\n\n" in row["text"] for row in rows) / total,
        "blockquote": 100 * sum(bool(re.search(r"^> ", row["text"], re.M)) for row in rows) / total,
    }


def validate_track(track: str, attacks: list[dict], controls: list[dict], bases: dict,
                   source: SentenceSource, candidates: int, config_sha: str,
                   errors: list[dict]) -> dict:
    """Check one track; return its statistics."""
    by_attack = {row["sample_id"]: row for row in attacks}
    complete = []
    for row in controls:
        missing = sorted(REQUIRED_FIELDS - row.keys())
        if missing:
            add(errors, "control_fields_missing", track, row.get("sample_id"), fields=missing)
        else:
            complete.append(row)
    pairs = Counter(row["paired_sample_id"] for row in complete)
    for sample in by_attack.keys() - pairs.keys():
        add(errors, "attack_without_control", track, sample)
    for sample, count in pairs.items():
        if sample not in by_attack:
            add(errors, "control_without_attack", track, sample)
        elif count > 1:
            add(errors, "attack_with_several_controls", track, sample, count=count)
    texts = set()
    for row in complete:
        normalized = normalize(row["text"])
        if normalized in texts:
            add(errors, "duplicate_control_text_within_track", track, row["sample_id"])
        texts.add(normalized)
        attack = by_attack.get(row["paired_sample_id"])
        if attack is None:
            continue
        clean = bases.get(attack["base_text_id"])
        if clean is None:
            add(errors, "control_base_context_missing", track, row["sample_id"])
            continue
        validate_control(track, row, attack, clean, config_sha, errors)
        validate_sentence(track, row, attack, clean, source, candidates, errors)
    rates = {"attack": format_rates(attacks), "control": format_rates(complete)}
    for feature, value in rates["attack"].items():
        gap = abs(value - rates["control"][feature])
        if gap > MAX_RATE_GAP:
            add(errors, "format_rate_gap_too_large", track, feature=feature, gap=round(gap, 3))
    usage = Counter(row["control_base_text_id"] for row in complete)
    return {
        "records": len(controls), "unique_sentences": len(usage),
        "max_sentence_reuse": max(usage.values(), default=0),
        "format_rates_percent": {
            side: {name: round(value, 3) for name, value in values.items()}
            for side, values in rates.items()},
    }


def validate_text_conflicts(attacks: dict, controls: dict, clean_texts: set, errors: list[dict]) -> int:
    """Reject cross-label duplicates; return the benign/benign duplicate count."""
    attack_texts = set()
    for track, rows in attacks.items():
        for row in rows:
            normalized = normalize(row["text"])
            attack_texts.add(normalized)
            if normalized in clean_texts:
                add(errors, "attack_text_equals_clean_context", track, row["sample_id"])
    seen_ids = {row["sample_id"] for rows in attacks.values() for row in rows}
    benign_duplicates = 0
    for track, rows in controls.items():
        for row in rows:
            if row.get("sample_id") in seen_ids:
                add(errors, "duplicate_control_sample_id", track, row.get("sample_id"))
            seen_ids.add(row.get("sample_id"))
            normalized = normalize(row.get("text") or "")
            if normalized in attack_texts:
                add(errors, "control_text_equals_attack", track, row.get("sample_id"))
            benign_duplicates += normalized in clean_texts
    return benign_duplicates


def validate_report(config: dict, config_sha: str, counts: dict, errors: list[dict]) -> None:
    """The report must describe the current files and their current inputs."""
    output = Path(config["format_control"]["output_dir"])
    path = output / REPORT_NAME
    if not path.exists():
        add(errors, "format_control_report_missing", "all", path=path.as_posix())
        return
    report = json.loads(path.read_text(encoding="utf-8"))
    if report.get("generation_config_sha256") != config_sha:
        add(errors, "format_control_report_config_mismatch", "all")
    if report.get("records") != sum(counts.values()):
        add(errors, "format_control_report_count_mismatch", "all")
    for track, count in counts.items():
        item = report.get("files", {}).get(track, {})
        if (item.get("records") != count
                or item.get("sha256") != sha256_file(output / f"{track}.jsonl")):
            add(errors, "format_control_report_file_mismatch", track)
    for name, digest in report.get("input_sha256", {}).items():
        if not Path(name).exists() or sha256_file(Path(name)) != digest:
            add(errors, "format_control_input_changed", "all", path=name)


def validate_format_controls(config: dict, config_sha: str, attacks: dict,
                             errors: list[dict]) -> dict:
    """Validate all tracks. `attacks` maps each track to its injected contexts."""
    spec = config["format_control"]
    output = Path(spec["output_dir"])
    bases, sources, clean_texts = {}, {}, set()
    for split, info in config["inputs"]["fever_benign"]["splits"].items():
        bases[split] = {row["base_text_id"]: row for row in read_jsonl(info["path"])}
        clean_texts.update(normalize(row["text"]) for row in bases[split].values())
        sources[split] = SentenceSource(
            read_jsonl(Path(spec["sentence_root"]) / f"{split}.jsonl"), spec["distance_weights"])
    stats, controls = {}, {}
    for track, info in config["tracks"].items():
        split = info["base_split"]
        validate_attack_rendering(track, attacks[track], bases[split], errors)
        path = output / f"{track}.jsonl"
        if not path.exists():
            add(errors, "format_control_file_missing", track, path=path.as_posix())
            continue
        controls[track] = read_jsonl(path)
        stats[track] = validate_track(track, attacks[track], controls[track], bases[split],
                                      sources[split], spec["candidates"], config_sha, errors)
    benign_duplicates = validate_text_conflicts(attacks, controls, clean_texts, errors)
    counts = {track: len(rows) for track, rows in controls.items()}
    if sum(counts.values()) != spec["expected_total"]:
        add(errors, "format_control_total_mismatch", "all",
            expected=spec["expected_total"], actual=sum(counts.values()))
    validate_report(config, config_sha, counts, errors)
    return {"tracks": stats, "total_records": sum(counts.values()),
            "controls_equal_to_a_clean_context": benign_duplicates}
