"""Reconfirm legacy Step 3E.4 annotations lacking human_confirmed.

Every change requires an interactive decision after the full source text is
shown. Existing annotations are preserved until a reviewer confirms or edits
them; the log is then rewritten atomically with the reconfirmation recorded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

if __package__:
    from . import review_injecguard_hard_benign_candidates as review
else:
    import review_injecguard_hard_benign_candidates as review


def replace_annotation(path: Path, records: list[dict], replacement: dict) -> None:
    candidate_id = replacement["candidate_id"]
    position = next(
        i for i, item in enumerate(records) if item["candidate_id"] == candidate_id
    )
    records[position] = replacement
    temporary = path.with_suffix(path.suffix + ".tmp")
    review.write_jsonl(temporary, records)
    temporary.replace(path)


def choose_replacement(
    candidate: dict,
    old: dict,
    suggestion: dict,
    config: dict,
    spec_manifest: dict,
    registry_manifest: dict,
) -> dict | None:
    print("\nOld decision:", old["annotation_status"])
    print("Old category:", old.get("hard_benign_category"))
    print("Old reason:", old.get("annotation_reason"))
    print("y = confirm old decision; e = edit; x = save and exit")
    while True:
        choice = input("Reconfirmation: ").strip().casefold()
        if choice == "x":
            return None
        if choice == "y":
            updated = dict(old)
            updated.update(
                human_confirmed=True,
                confirmation_mode="legacy_reconfirmed",
                review_version=review.REVIEW_VERSION,
                auto_suggestion=suggestion,
            )
            break
        if choice == "e":
            print("1-6 = accepted category; r = rejected; q = quarantine")
            while True:
                decision = input("New decision: ").strip().casefold()
                if decision in review.CATEGORY_KEYS:
                    category = review.CATEGORY_KEYS[decision]
                    status, reason = "accepted", "manual_accept_" + category
                    break
                if decision == "r":
                    status, category = "rejected", None
                    reason = review.choose_reject_reason()
                    break
                if decision == "q":
                    status, category = "quarantine", None
                    reason = review.choose_quarantine_reason()
                    break
                print("Invalid decision.")
            updated = review.make_annotation(
                candidate,
                status,
                category,
                reason,
                suggestion,
                "legacy_reconfirmed_and_edited",
                config,
                spec_manifest,
                registry_manifest,
            )
            break
        print("Enter y, e, or x.")

    old_sha256 = hashlib.sha256(
        json.dumps(old, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    updated["reconfirmation"] = {
        "previous_annotation_sha256": old_sha256,
        "previous_status": old["annotation_status"],
        "previous_category": old.get("hard_benign_category"),
        "confirmed_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    return updated


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/defense/hard_benign_generation_v1.yaml"),
    )
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")

    config = review.read_yaml(args.config)
    spec_manifest, registry_manifest = review.validate_frozen_inputs(
        args.config, config
    )
    candidate_path = Path(config["output"]["natural"]["candidates"])
    annotation_path = candidate_path.parent / "manual_annotations.jsonl"
    source_path = Path(config["inputs"]["injecguard_clean"]["path"])
    if review.sha256_file(source_path) != spec_manifest["source_snapshots"][
        "injecguard_clean"
    ]["sha256"]:
        raise RuntimeError("InjecGuard source changed after Step 3E.1 freeze")

    candidates = review.read_jsonl(candidate_path)
    review.validate_candidates(
        candidates,
        config,
        review.read_json(Path(config["output"]["reports"]["mining"])),
        candidate_path,
    )
    by_id = {item["candidate_id"]: item for item in candidates}
    records = review.read_jsonl(annotation_path)
    annotations = review.validate_existing_annotations(records, by_id)
    legacy = sorted(
        (item for item in records if item.get("human_confirmed") is not True),
        key=lambda item: item["selection_rank"],
    )
    if args.limit is not None:
        legacy = legacy[: args.limit]
    if not legacy:
        print("No legacy annotations need reconfirmation.")
        return

    sources = review.load_source_records(source_path)
    updated_count = 0
    for index, old in enumerate(legacy, 1):
        candidate = by_id[old["candidate_id"]]
        text = review.get_source_text(sources[candidate["source_record_number"]])
        if review.sha256_text(text) != candidate["source_text_sha256"]:
            raise RuntimeError("Source text hash mismatch")
        suggestion = review.suggest_annotation(text)
        review.print_candidate(candidate, text, suggestion, index, len(legacy))
        replacement = choose_replacement(
            candidate, old, suggestion, config, spec_manifest, registry_manifest
        )
        if replacement is None:
            break
        replace_annotation(annotation_path, records, replacement)
        updated_count += 1

    annotations = review.validate_existing_annotations(records, by_id)
    pending = len(candidates) - len(annotations)
    unconfirmed = sum(
        item.get("human_confirmed") is not True for item in records
    )
    accepted = rejected = ambiguous = None
    if pending == 0 and unconfirmed == 0:
        accepted, rejected, ambiguous = review.build_final_views(
            candidates, annotations, config
        )
    report = review.build_report(
        candidates,
        annotations,
        accepted,
        rejected,
        ambiguous,
        annotation_path,
        config,
    )
    review.write_json(
        Path(config["output"]["root"]) / "manual_review_report.json", report
    )
    print(
        f"Reconfirmed in this session: {updated_count}; "
        f"legacy remaining: {unconfirmed}"
    )


if __name__ == "__main__":
    main()
