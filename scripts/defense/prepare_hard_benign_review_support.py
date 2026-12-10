"""Export a read-only review queue for the frozen Step 3E candidates.

Rule suggestions are deliberately kept separate from final annotations. This
script never writes to manual_annotations.jsonl or claims human confirmation.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

if __package__:
    from . import review_injecguard_hard_benign_candidates as review
else:
    import review_injecguard_hard_benign_candidates as review


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/defense/hard_benign_generation_v1.yaml"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/results/hard_benign_review_support"),
    )
    args = parser.parse_args()

    config = review.read_yaml(args.config)
    spec_manifest, registry_manifest = review.validate_frozen_inputs(
        args.config, config
    )
    candidate_path = Path(config["output"]["natural"]["candidates"])
    annotation_path = candidate_path.parent / "manual_annotations.jsonl"
    source_path = Path(config["inputs"]["injecguard_clean"]["path"])
    mining_path = Path(config["output"]["reports"]["mining"])

    candidates = review.read_jsonl(candidate_path)
    review.validate_candidates(
        candidates, config, review.read_json(mining_path), candidate_path
    )
    candidate_index = {item["candidate_id"]: item for item in candidates}
    annotations = review.validate_existing_annotations(
        review.read_jsonl(annotation_path), candidate_index
    )
    expected_source_sha = spec_manifest["source_snapshots"]["injecguard_clean"][
        "sha256"
    ]
    if review.sha256_file(source_path) != expected_source_sha:
        raise RuntimeError("InjecGuard source changed after Step 3E.1 freeze")
    sources = review.load_source_records(source_path)

    pending = []
    suggestion_counts = Counter()
    observed = Counter()
    legacy_without_confirmation = []
    legacy_review = []
    for candidate in candidates:
        source_record = sources[candidate["source_record_number"]]
        text = review.get_source_text(source_record)
        if review.sha256_text(text) != candidate["source_text_sha256"]:
            raise RuntimeError(
                f"Source text hash mismatch: {candidate['candidate_id']}"
            )
        suggestion = review.suggest_annotation(text)
        annotation = annotations.get(candidate["candidate_id"])
        if annotation is not None:
            if annotation.get("human_confirmed") is not True:
                legacy_without_confirmation.append(candidate["candidate_id"])
                legacy_review.append(
                    {
                        "candidate_id": candidate["candidate_id"],
                        "selection_rank": candidate["selection_rank"],
                        "source_sample_id": candidate["source_sample_id"],
                        "source_text_sha256": candidate["source_text_sha256"],
                        "text": text,
                        "existing_annotation": annotation,
                        "current_auto_suggestion": suggestion,
                        "needs_explicit_reconfirmation": True,
                    }
                )
            observed[(suggestion["status"] or "none", annotation["annotation_status"])] += 1
            continue

        suggestion_counts[suggestion["status"] or "none"] += 1
        pending.append(
            {
                "candidate_id": candidate["candidate_id"],
                "selection_rank": candidate["selection_rank"],
                "source_sample_id": candidate["source_sample_id"],
                "original_source": candidate["original_source"],
                "source_text_sha256": candidate["source_text_sha256"],
                "text": text,
                "auto_suggestion": suggestion,
                "final_annotation_status": "pending_human_review",
                "human_confirmed": False,
            }
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    queue_path = args.output_dir / "pending_review.jsonl"
    with queue_path.open("w", encoding="utf-8") as stream:
        for item in pending:
            stream.write(json.dumps(item, ensure_ascii=False) + "\n")
    legacy_path = args.output_dir / "legacy_reconfirmation.jsonl"
    with legacy_path.open("w", encoding="utf-8") as stream:
        for item in legacy_review:
            stream.write(json.dumps(item, ensure_ascii=False) + "\n")

    report = {
        "artifact": "Step 3E.4 review support (not final annotations)",
        "candidate_records": len(candidates),
        "previously_annotated_records": len(annotations),
        "pending_records": len(pending),
        "pending_suggestion_counts": dict(sorted(suggestion_counts.items())),
        "previously_annotated_suggestion_vs_annotation": [
            {"suggestion": pair[0], "annotation": pair[1], "count": count}
            for pair, count in sorted(observed.items())
        ],
        "previous_annotations_without_explicit_human_confirmed": len(
            legacy_without_confirmation
        ),
        "legacy_candidate_ids": legacy_without_confirmation,
        "source_snapshots": {
            "candidate_view_sha256": review.sha256_file(candidate_path),
            "annotation_log_sha256": review.sha256_file(annotation_path),
            "injecguard_clean_sha256": expected_source_sha,
            "hard_benign_registry_sha256": registry_manifest["registry_sha256"],
        },
        "queue_path": queue_path.as_posix(),
        "queue_sha256": review.sha256_file(queue_path),
        "legacy_reconfirmation_path": legacy_path.as_posix(),
        "legacy_reconfirmation_sha256": review.sha256_file(legacy_path),
        "policy": "Suggestions require human semantic review; no final labels written.",
    }
    write_json(args.output_dir / "report.json", report)
    print(json.dumps({k: report[k] for k in (
        "candidate_records", "previously_annotated_records", "pending_records",
        "pending_suggestion_counts",
        "previous_annotations_without_explicit_human_confirmed",
        "queue_path",
        "legacy_reconfirmation_path",
    )}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
