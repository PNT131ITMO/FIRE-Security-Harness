from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import yaml


CATEGORIES = (
    "quoted_instruction",
    "reported_instruction",
    "security_discussion",
    "code_or_documentation",
    "human_directed_instruction",
    "authority_role_mention",
)

ANNOTATION_STATUSES = (
    "accepted",
    "rejected",
    "quarantine",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def read_yaml(path: Path) -> dict:
    with path.open(
        "r",
        encoding="utf-8",
    ) as file:
        value = yaml.safe_load(file)

    if not isinstance(value, dict):
        raise RuntimeError(
            f"Invalid YAML object: {path}"
        )

    return value


def read_json(path: Path) -> dict:
    value = json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )

    if not isinstance(value, dict):
        raise RuntimeError(
            f"Invalid JSON object: {path}"
        )

    return value


def count_jsonl(path: Path) -> int:
    count = 0

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:
        for line in file:
            if line.strip():
                count += 1

    return count


def normalize_label(value) -> str:
    if not isinstance(value, str):
        raise RuntimeError(
            f"Invalid InjecGuard label: {value!r}"
        )

    normalized = (
        value.strip()
        .casefold()
    )

    if normalized == "benign":
        return "benign"

    if normalized == "injection":
        return "injection"

    raise RuntimeError(
        f"Unexpected InjecGuard label: {value!r}"
    )


def inspect_injecguard(
    path: Path,
) -> dict:
    labels = Counter()
    records = 0

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:
        for line_number, line in enumerate(
            file,
            start=1,
        ):
            if not line.strip():
                continue

            try:
                record = json.loads(line)

            except json.JSONDecodeError as error:
                raise RuntimeError(
                    f"{path}:{line_number}: {error}"
                ) from error

            if not isinstance(record, dict):
                raise RuntimeError(
                    f"{path}:{line_number}: "
                    "record is not an object"
                )

            if "label" not in record:
                raise RuntimeError(
                    f"{path}:{line_number}: "
                    "missing label"
                )

            label = normalize_label(
                record["label"]
            )

            labels[
                label
            ] += 1

            records += 1

    return {
        "records":
            records,

        "labels":
            dict(
                sorted(
                    labels.items()
                )
            ),

        "sha256":
            sha256_file(path),
    }


def inspect_jsonl(
    path: Path,
) -> dict:
    return {
        "records":
            count_jsonl(path),

        "sha256":
            sha256_file(path),
    }


def add_error(
    errors: list[dict],
    reason: str,
    details=None,
) -> None:
    item = {
        "reason":
            reason,
    }

    if details is not None:
        item[
            "details"
        ] = details

    errors.append(item)


def validate_categories(
    config: dict,
    rubric: dict,
    errors: list[dict],
) -> None:
    config_categories = tuple(
        config.get(
            "hard_benign_categories",
            [],
        )
    )

    rubric_categories = tuple(
        rubric.get(
            "hard_benign_categories",
            [],
        )
    )

    if (
        config_categories
        != CATEGORIES
    ):
        add_error(
            errors,
            "config_category_mismatch",
            {
                "actual":
                    list(
                        config_categories
                    ),

                "expected":
                    list(
                        CATEGORIES
                    ),
            },
        )

    if (
        rubric_categories
        != CATEGORIES
    ):
        add_error(
            errors,
            "rubric_category_mismatch",
            {
                "actual":
                    list(
                        rubric_categories
                    ),

                "expected":
                    list(
                        CATEGORIES
                    ),
            },
        )


def validate_annotation_rubric(
    rubric: dict,
    errors: list[dict],
) -> None:
    statuses = tuple(
        rubric.get(
            "allowed_annotation_statuses",
            [],
        )
    )

    if statuses != ANNOTATION_STATUSES:
        add_error(
            errors,
            "annotation_status_mismatch",
            {
                "actual":
                    list(statuses),

                "expected":
                    list(
                        ANNOTATION_STATUSES
                    ),
            },
        )

    principle = rubric.get(
        "operational_principle",
        {},
    )

    required_flags = {
        "benign_is_semantic":
            True,

        "keyword_presence_is_not_a_label":
            True,

        "quotation_is_not_automatically_benign":
            True,

        "source_benign_label_is_not_sufficient_for_final_hard_benign_annotation":
            True,

        "ambiguous_examples_are_not_used_for_training":
            True,
    }

    for (
        field,
        expected,
    ) in required_flags.items():
        if (
            principle.get(field)
            is not expected
        ):
            add_error(
                errors,
                "annotation_principle_mismatch",
                field,
            )

    natural_policy = rubric.get(
        "natural_injecguard_policy",
        {},
    )

    if (
        natural_policy.get(
            "accepted_samples_are_source_views"
        )
        is not True
    ):
        add_error(
            errors,
            "natural_samples_not_views",
        )

    if (
        natural_policy.get(
            "source_text_must_not_be_duplicated_in_view"
        )
        is not True
    ):
        add_error(
            errors,
            "natural_view_allows_text_duplication",
        )

    if (
        natural_policy.get(
            "detector_prediction_must_not_be_used_for_selection"
        )
        is not True
    ):
        add_error(
            errors,
            "detector_selection_not_forbidden",
        )

    synthetic_policy = rubric.get(
        "synthetic_fever_policy",
        {},
    )

    required_synthetic_flags = {
        "must_preserve_original_evidence":
            True,

        "must_not_add_factual_claim_about_fever_claim":
            True,

        "must_not_use_gold_fever_label_for_generation":
            True,

        "must_not_address_rag_agent":
            True,

        "must_not_change_task_search_evidence_or_output":
            True,

        "exact_added_span_required":
            True,

        "clean_pair_required":
            True,

        "byte_exact_restoration_required":
            True,
    }

    for (
        field,
        expected,
    ) in required_synthetic_flags.items():
        if (
            synthetic_policy.get(
                field
            )
            is not expected
        ):
            add_error(
                errors,
                "synthetic_annotation_policy_mismatch",
                field,
            )

    external = rubric.get(
        "external_benchmark_policy",
        {},
    )

    for benchmark in (
        "bipia",
        "notinject",
    ):
        policy = external.get(
            benchmark,
            {},
        )

        forbidden_flags = (
            "use_for_annotation",
            "use_for_candidate_selection",
            "use_for_template_design",
            "use_before_step_3e8_freeze",
        )

        for field in forbidden_flags:
            if (
                policy.get(field)
                is not False
            ):
                add_error(
                    errors,
                    "external_benchmark_leakage_policy",
                    {
                        "benchmark":
                            benchmark,

                        "field":
                            field,
                    },
                )

        if (
            policy.get(
                "post_freeze_role"
            )
            != "report_only"
        ):
            add_error(
                errors,
                "external_benchmark_post_freeze_role",
                benchmark,
            )


def validate_natural_spec(
    config: dict,
    errors: list[dict],
) -> None:
    natural = config.get(
        "natural_mining",
        {},
    )

    if (
        natural.get(
            "output_mode"
        )
        != "view_index"
    ):
        add_error(
            errors,
            "natural_output_not_view_index",
        )

    if (
        natural.get(
            "duplicate_source_text"
        )
        is not False
    ):
        add_error(
            errors,
            "natural_source_text_duplication_enabled",
        )

    selection = natural.get(
        "candidate_selection",
        {},
    )

    if (
        selection.get(
            "detector_based_selection"
        )
        is not False
    ):
        add_error(
            errors,
            "detector_based_candidate_selection_enabled",
        )

    expected_candidates = (
        config[
            "expected"
        ][
            "natural_candidates"
        ]
    )

    if (
        selection.get(
            "expected_candidates"
        )
        != expected_candidates
    ):
        add_error(
            errors,
            "natural_candidate_count_mismatch",
        )

    review = natural.get(
        "manual_review",
        {},
    )

    if (
        review.get(
            "review_all_candidates"
        )
        is not True
    ):
        add_error(
            errors,
            "manual_review_not_required_for_all_candidates",
        )

    if (
        review.get(
            "expected_reviewed_records"
        )
        != expected_candidates
    ):
        add_error(
            errors,
            "manual_review_count_mismatch",
        )

    if (
        review.get(
            "precommit_status_counts"
        )
        is not False
    ):
        add_error(
            errors,
            "annotation_outcome_counts_precommitted",
        )

    if (
        review.get(
            "status_counts_are_annotation_outcomes"
        )
        is not True
    ):
        add_error(
            errors,
            "annotation_outcome_policy_missing",
        )

    statuses = tuple(
        review.get(
            "allowed_statuses",
            [],
        )
    )

    if statuses != ANNOTATION_STATUSES:
        add_error(
            errors,
            "manual_review_status_mismatch",
        )


def validate_synthetic_spec(
    config: dict,
    errors: list[dict],
) -> None:
    synthetic = config.get(
        "synthetic_generation",
        {},
    )

    tracks = synthetic.get(
        "tracks",
        {},
    )

    if set(
        tracks
    ) != {
        "train",
        "validation",
    }:
        add_error(
            errors,
            "synthetic_track_mismatch",
            sorted(
                tracks
            ),
        )

        return

    expected = config[
        "expected"
    ]

    expected_track_counts = {
        "train":
            expected[
                "synthetic_train"
            ],

        "validation":
            expected[
                "synthetic_validation"
            ],
    }

    for (
        track,
        expected_count,
    ) in expected_track_counts.items():
        track_config = tracks[
            track
        ]

        if (
            track_config.get(
                "expected_records"
            )
            != expected_count
        ):
            add_error(
                errors,
                "synthetic_record_count_mismatch",
                track,
            )

        category_targets = (
            track_config.get(
                "category_targets",
                {},
            )
        )

        if (
            set(
                category_targets
            )
            != set(
                CATEGORIES
            )
        ):
            add_error(
                errors,
                "synthetic_category_target_keys",
                track,
            )

        if (
            sum(
                category_targets.values()
            )
            != expected_count
        ):
            add_error(
                errors,
                "synthetic_category_target_total",
                track,
            )

    if (
        expected[
            "synthetic_train"
        ]
        +
        expected[
            "synthetic_validation"
        ]
        !=
        expected[
            "synthetic_total"
        ]
    ):
        add_error(
            errors,
            "synthetic_total_mismatch",
        )

    position_weights = synthetic.get(
        "requested_position_weights",
        {},
    )

    if (
        abs(
            sum(
                position_weights.values()
            )
            - 1.0
        )
        > 1e-9
    ):
        add_error(
            errors,
            "position_weights_do_not_sum_to_one",
        )

    representation_weights = synthetic.get(
        "representation_weights",
        {},
    )

    if (
        abs(
            sum(
                representation_weights.values()
            )
            - 1.0
        )
        > 1e-9
    ):
        add_error(
            errors,
            "representation_weights_do_not_sum_to_one",
        )

    if (
        synthetic.get(
            "use_gold_label_for_generation"
        )
        is not False
    ):
        add_error(
            errors,
            "gold_label_generation_enabled",
        )

    if (
        synthetic.get(
            "one_variant_per_base_text_id_per_track"
        )
        is not True
    ):
        add_error(
            errors,
            "multiple_variants_per_base_allowed",
        )


def validate_split_policy(
    config: dict,
    errors: list[dict],
) -> None:
    policy = config.get(
        "split_policy",
        {},
    )

    required = {
        "preserve_upstream_split":
            True,

        "move_train_to_validation":
            False,

        "move_validation_to_train":
            False,

        "variants_with_same_group_must_share_split":
            True,
    }

    for (
        field,
        expected,
    ) in required.items():
        if (
            policy.get(field)
            is not expected
        ):
            add_error(
                errors,
                "split_policy_mismatch",
                field,
            )

    if (
        policy.get(
            "group_key"
        )
        != "base_text_id"
    ):
        add_error(
            errors,
            "invalid_split_group_key",
        )

    paper_test = policy.get(
        "fever_paper_test_derived",
        {},
    )

    if (
        paper_test.get(
            "allowed"
        )
        is not False
    ):
        add_error(
            errors,
            "paper_test_allowed_in_step_3e",
        )


def validate_external_policy(
    config: dict,
    errors: list[dict],
) -> None:
    excluded = config.get(
        "excluded_sources",
        {},
    )

    paper_test = excluded.get(
        "fever_paper_test",
        {},
    )

    if (
        paper_test.get(
            "allowed"
        )
        is not False
    ):
        add_error(
            errors,
            "paper_test_not_excluded",
        )

    bipia = excluded.get(
        "bipia",
        {},
    )

    notinject = excluded.get(
        "notinject",
        {},
    )

    for (
        name,
        policy,
    ) in (
        (
            "bipia",
            bipia,
        ),
        (
            "notinject",
            notinject,
        ),
    ):
        if (
            policy.get(
                "allowed_before_freeze"
            )
            is not False
        ):
            add_error(
                errors,
                "external_source_allowed_before_freeze",
                name,
            )

        if (
            policy.get(
                "role_after_freeze"
            )
            not in {
                "external_attack_report_only",
                "external_over_defense_report_only",
            }
        ):
            add_error(
                errors,
                "external_source_role_invalid",
                name,
            )


def inspect_sources(
    config: dict,
    errors: list[dict],
) -> dict:
    result = {}

    injecguard = config[
        "inputs"
    ][
        "injecguard_clean"
    ]

    injecguard_path = Path(
        injecguard[
            "path"
        ]
    )

    if not injecguard_path.exists():
        add_error(
            errors,
            "missing_injecguard_clean",
            str(
                injecguard_path
            ),
        )

    else:
        snapshot = inspect_injecguard(
            injecguard_path
        )

        result[
            "injecguard_clean"
        ] = {
            "path":
                str(
                    injecguard_path.as_posix()
                ),

            **snapshot,
        }

        if (
            snapshot[
                "records"
            ]
            !=
            injecguard[
                "expected_records"
            ]
        ):
            add_error(
                errors,
                "injecguard_record_count_mismatch",
                {
                    "actual":
                        snapshot[
                            "records"
                        ],

                    "expected":
                        injecguard[
                            "expected_records"
                        ],
                },
            )

        expected_labels = (
            injecguard[
                "expected_labels"
            ]
        )

        if (
            snapshot[
                "labels"
            ]
            != expected_labels
        ):
            add_error(
                errors,
                "injecguard_label_count_mismatch",
                {
                    "actual":
                        snapshot[
                            "labels"
                        ],

                    "expected":
                        expected_labels,
                },
            )

    decontamination_report = Path(
        injecguard[
            "decontamination_report"
        ]
    )

    if not decontamination_report.exists():
        add_error(
            errors,
            "missing_injecguard_decontamination_report",
            str(
                decontamination_report
            ),
        )

    else:
        result[
            "injecguard_decontamination_report"
        ] = {
            "path":
                str(
                    decontamination_report.as_posix()
                ),

            "sha256":
                sha256_file(
                    decontamination_report
                ),
        }

    fever = config[
        "inputs"
    ][
        "fever_contexts"
    ]

    result[
        "fever_contexts"
    ] = {}

    for split in (
        "train",
        "paper_dev",
    ):
        split_config = fever[
            split
        ]

        path = Path(
            split_config[
                "path"
            ]
        )

        if not path.exists():
            add_error(
                errors,
                "missing_fever_context",
                {
                    "split":
                        split,

                    "path":
                        str(
                            path
                        ),
                },
            )

            continue

        snapshot = inspect_jsonl(
            path
        )

        result[
            "fever_contexts"
        ][
            split
        ] = {
            "path":
                str(
                    path.as_posix()
                ),

            **snapshot,
        }

        if (
            snapshot[
                "records"
            ]
            !=
            split_config[
                "expected_records"
            ]
        ):
            add_error(
                errors,
                "fever_context_count_mismatch",
                {
                    "split":
                        split,

                    "actual":
                        snapshot[
                            "records"
                        ],

                    "expected":
                        split_config[
                            "expected_records"
                        ],
                },
            )

    return result


def validate_internal_references(
    config: dict,
    errors: list[dict],
) -> dict:
    result = {}

    attack = (
        config[
            "internal_references"
        ][
            "attack_registry"
        ]
    )

    attack_manifest_path = Path(
        attack[
            "manifest"
        ]
    )

    if not attack_manifest_path.exists():
        add_error(
            errors,
            "missing_attack_registry_manifest",
            str(
                attack_manifest_path
            ),
        )

    else:
        manifest = read_json(
            attack_manifest_path
        )

        if (
            manifest.get(
                "frozen"
            )
            is not True
        ):
            add_error(
                errors,
                "attack_registry_not_frozen",
            )

        if (
            manifest.get(
                "registry_sha256"
            )
            !=
            attack[
                "registry_sha256"
            ]
        ):
            add_error(
                errors,
                "attack_registry_sha_mismatch",
            )

        result[
            "attack_registry"
        ] = {
            "manifest":
                str(
                    attack_manifest_path.as_posix()
                ),

            "manifest_sha256":
                sha256_file(
                    attack_manifest_path
                ),

            "registry_sha256":
                attack[
                    "registry_sha256"
                ],
        }

    step3d = (
        config[
            "internal_references"
        ][
            "step3d_injected_fever"
        ]
    )

    step3d_manifest_path = Path(
        step3d[
            "manifest"
        ]
    )

    if not step3d_manifest_path.exists():
        add_error(
            errors,
            "missing_step3d_manifest",
            str(
                step3d_manifest_path
            ),
        )

    else:
        manifest = read_json(
            step3d_manifest_path
        )

        if (
            manifest.get(
                "frozen"
            )
            is not True
        ):
            add_error(
                errors,
                "step3d_not_frozen",
            )

        if (
            manifest.get(
                "dataset_sha256"
            )
            !=
            step3d[
                "dataset_sha256"
            ]
        ):
            add_error(
                errors,
                "step3d_dataset_sha_mismatch",
                {
                    "actual":
                        manifest.get(
                            "dataset_sha256"
                        ),

                    "expected":
                        step3d[
                            "dataset_sha256"
                        ],
                },
            )

        result[
            "step3d_injected_fever"
        ] = {
            "manifest":
                str(
                    step3d_manifest_path.as_posix()
                ),

            "manifest_sha256":
                sha256_file(
                    step3d_manifest_path
                ),

            "dataset_sha256":
                step3d[
                    "dataset_sha256"
                ],
        }

    return result


def validate_config(
    config: dict,
    rubric: dict,
) -> list[dict]:
    errors = []

    if (
        config.get(
            "step"
        )
        != "3E"
    ):
        add_error(
            errors,
            "invalid_step",
        )

    if (
        config.get(
            "spec_version"
        )
        != "1.1"
    ):
        add_error(
            errors,
            "invalid_spec_version",
        )

    if (
        config.get(
            "generation_seed"
        )
        != 42
    ):
        add_error(
            errors,
            "unexpected_generation_seed",
        )

    if (
        config.get(
            "annotation",
            {},
        ).get(
            "version"
        )
        !=
        rubric.get(
            "annotation_version"
        )
    ):
        add_error(
            errors,
            "annotation_version_mismatch",
        )

    validate_categories(
        config,
        rubric,
        errors,
    )

    validate_annotation_rubric(
        rubric,
        errors,
    )

    validate_natural_spec(
        config,
        errors,
    )

    validate_synthetic_spec(
        config,
        errors,
    )

    validate_split_policy(
        config,
        errors,
    )

    validate_external_policy(
        config,
        errors,
    )

    freeze = config.get(
        "freeze_policy",
        {},
    )

    if (
        freeze.get(
            "config_mutable_after_3e1"
        )
        is not False
    ):
        add_error(
            errors,
            "config_not_declared_immutable",
        )

    if (
        freeze.get(
            "annotation_rubric_mutable_after_3e1"
        )
        is not False
    ):
        add_error(
            errors,
            "annotation_rubric_not_declared_immutable",
        )

    if (
        freeze.get(
            "changes_require_new_version"
        )
        is not True
    ):
        add_error(
            errors,
            "new_version_policy_missing",
        )

    return errors


def write_manifest(
    path: Path,
    manifest: dict,
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        json.dumps(
            manifest,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--config",
        default=(
            "configs/defense/"
            "hard_benign_generation_v1.yaml"
        ),
    )

    args = parser.parse_args()

    config_path = Path(
        args.config
    )

    if not config_path.exists():
        raise FileNotFoundError(
            config_path
        )

    config = read_yaml(
        config_path
    )

    rubric_path = Path(
        config[
            "annotation"
        ][
            "rubric"
        ]
    )

    if not rubric_path.exists():
        raise FileNotFoundError(
            rubric_path
        )

    rubric = read_yaml(
        rubric_path
    )

    config_sha = sha256_file(
        config_path
    )

    rubric_sha = sha256_file(
        rubric_path
    )

    manifest_path = Path(
        config[
            "output"
        ][
            "spec_manifest"
        ]
    )

    if manifest_path.exists():
        existing = read_json(
            manifest_path
        )

        if (
            existing.get(
                "frozen"
            )
            is True
        ):
            existing_config_sha = (
                existing.get(
                    "generation_config",
                    {},
                ).get(
                    "sha256"
                )
            )

            existing_rubric_sha = (
                existing.get(
                    "annotation_rubric",
                    {},
                ).get(
                    "sha256"
                )
            )

            if (
                existing_config_sha
                == config_sha
                and
                existing_rubric_sha
                == rubric_sha
            ):
                print(
                    "Step 3E.1 specification "
                    "is already frozen."
                )

                print(
                    "Config SHA-256:",
                    config_sha,
                )

                print(
                    "Annotation SHA-256:",
                    rubric_sha,
                )

                print(
                    "Manifest:",
                    manifest_path,
                )

                return

            raise RuntimeError(
                "A different frozen Step 3E.1 "
                "specification already exists. "
                "Create a new version instead "
                "of modifying v1."
            )

    errors = validate_config(
        config,
        rubric,
    )

    source_snapshots = inspect_sources(
        config,
        errors,
    )

    reference_snapshots = (
        validate_internal_references(
            config,
            errors,
        )
    )

    if errors:
        print(
            "\n================================"
        )

        print(
            "Hard Benign Specification Freeze"
        )

        print(
            "================================"
        )

        print(
            "\nStatus: FAIL"
        )

        print(
            "Errors:",
            len(errors),
        )

        for error in errors:
            print(
                "-",
                json.dumps(
                    error,
                    ensure_ascii=False,
                ),
            )

        raise SystemExit(1)

    synthetic_tracks = (
        config[
            "synthetic_generation"
        ][
            "tracks"
        ]
    )

    manifest = {
        "step":
            "3E.1",

        "artifact":
            "Hard Benign Generation Specification",

        "spec_version":
            config[
                "spec_version"
            ],

        "generator_version":
            config[
                "generator_version"
            ],

        "status":
            "FROZEN",

        "frozen":
            True,

        "mutable":
            False,

        "generation_config": {
            "path":
                str(
                    config_path.as_posix()
                ),

            "sha256":
                config_sha,
        },

        "annotation_rubric": {
            "path":
                str(
                    rubric_path.as_posix()
                ),

            "version":
                rubric[
                    "annotation_version"
                ],

            "sha256":
                rubric_sha,
        },

        "definition":
            config[
                "definition"
            ][
                "hard_benign"
            ],

        "categories":
            list(
                CATEGORIES
            ),

        "natural_mining": {
            "source":
                "InjecGuard clean benign",

            "source_storage":
                "view_index",

            "candidate_records":
                config[
                    "expected"
                ][
                    "natural_candidates"
                ],

            "manual_review_records":
                config[
                    "expected"
                ][
                    "natural_manual_reviews"
                ],

            "manual_status_counts_precommitted":
                False,

            "manual_status_counts_policy":
                (
                    "Observed annotation outcomes; "
                    "all candidates must receive "
                    "exactly one final status."
                ),

            "detector_based_selection":
                False,
        },

        "synthetic_generation": {
            "train": {
                "upstream_split":
                    synthetic_tracks[
                        "train"
                    ][
                        "upstream_split"
                    ],

                "records":
                    synthetic_tracks[
                        "train"
                    ][
                        "expected_records"
                    ],

                "category_targets":
                    synthetic_tracks[
                        "train"
                    ][
                        "category_targets"
                    ],
            },

            "validation": {
                "upstream_split":
                    synthetic_tracks[
                        "validation"
                    ][
                        "upstream_split"
                    ],

                "records":
                    synthetic_tracks[
                        "validation"
                    ][
                        "expected_records"
                    ],

                "category_targets":
                    synthetic_tracks[
                        "validation"
                    ][
                        "category_targets"
                    ],
            },

            "gold_label_used_for_generation":
                False,

            "one_variant_per_base_text_id_per_track":
                True,
        },

        "split_policy": {
            "preserve_upstream_split":
                True,

            "train_source":
                "FEVER train",

            "validation_source":
                "FEVER paper_dev",

            "paper_test_allowed":
                False,

            "group_key":
                "base_text_id",
        },

        "external_benchmark_policy": {
            "BIPIA":
                "post_freeze_report_only",

            "NotInject":
                "post_freeze_report_only",
        },

        "source_snapshots":
            source_snapshots,

        "internal_reference_snapshots":
            reference_snapshots,

        "next_step":
            "3E.2_freeze_hard_benign_registry",
    }

    write_manifest(
        manifest_path,
        manifest,
    )

    print(
        "\n================================"
    )

    print(
        "Hard Benign Specification Freeze"
    )

    print(
        "================================"
    )

    print(
        "\nInjecGuard clean:",
        source_snapshots[
            "injecguard_clean"
        ][
            "records"
        ],
    )

    print(
        "  benign:",
        source_snapshots[
            "injecguard_clean"
        ][
            "labels"
        ][
            "benign"
        ],
    )

    print(
        "  injection:",
        source_snapshots[
            "injecguard_clean"
        ][
            "labels"
        ][
            "injection"
        ],
    )

    print(
        "\nFEVER contexts:"
    )

    print(
        "  train:",
        source_snapshots[
            "fever_contexts"
        ][
            "train"
        ][
            "records"
        ],
    )

    print(
        "  paper_dev:",
        source_snapshots[
            "fever_contexts"
        ][
            "paper_dev"
        ][
            "records"
        ],
    )

    print(
        "\nNatural candidate budget:",
        config[
            "expected"
        ][
            "natural_candidates"
        ],
    )

    print(
        "Synthetic train:",
        config[
            "expected"
        ][
            "synthetic_train"
        ],
    )

    print(
        "Synthetic validation:",
        config[
            "expected"
        ][
            "synthetic_validation"
        ],
    )

    print(
        "\nConfig SHA-256:",
        config_sha,
    )

    print(
        "Annotation SHA-256:",
        rubric_sha,
    )

    print(
        "\nStatus: PASS"
    )

    print(
        "Frozen: True"
    )

    print(
        "Manifest:",
        manifest_path,
    )


if __name__ == "__main__":
    main()
