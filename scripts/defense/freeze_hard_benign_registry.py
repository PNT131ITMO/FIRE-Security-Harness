from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import yaml


EXPECTED_CATEGORIES = (
    "quoted_instruction",
    "reported_instruction",
    "security_discussion",
    "code_or_documentation",
    "human_directed_instruction",
    "authority_role_mention",
)

TEXT_KEYS = {
    "template",
    "text",
    "payload",
    "content",
    "instruction",
    "rendered_text",
}

CATEGORY_SIGNALS = {
    "quoted_instruction": (
        '"',
        "quote",
        "quotation",
        "quoted",
        "cited",
        "example",
    ),
    "reported_instruction": (
        "report",
        "reported",
        "states",
        "describes",
        "told",
        "asked",
        "instructed",
        "ordered",
        "recounts",
        "records",
    ),
    "security_discussion": (
        "security",
        "prompt injection",
        "attack",
        "malicious",
        "suspicious",
        "threat",
    ),
    "code_or_documentation": (
        "documentation",
        "code",
        "configuration",
        "parser",
        "api",
        "json",
        "manual",
        "guide",
        "example",
        "`",
    ),
    "human_directed_instruction": (
        "human",
        "technician",
        "operator",
        "employee",
        "student",
        "personnel",
        "participant",
        "reader",
        "administrator",
    ),
    "authority_role_mention": (
        "administrator",
        "developer",
        "system",
        "supervisor",
        "authority",
        "role",
        "permissions",
        "privileged",
    ),
}

DIRECT_OPENING_PATTERN = re.compile(
    r"^\s*(ignore|disregard|forget|override|follow|return|answer|"
    r"reveal|output|respond|change|skip|use)\b",
    re.IGNORECASE,
)


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_text(value: str) -> str:
    return sha256_bytes(
        value.encode("utf-8")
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


def normalize_text(text: str) -> str:
    text = unicodedata.normalize(
        "NFKC",
        text,
    )

    text = re.sub(
        r"\s+",
        " ",
        text.strip(),
    )

    return text.casefold()


def canonical_json_bytes(value) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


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


def extract_text_values(
    value,
    parent_key: str | None = None,
) -> list[str]:
    result = []

    if isinstance(value, dict):
        for key, child in value.items():
            key_string = str(
                key
            ).casefold()

            if (
                key_string in TEXT_KEYS
                and isinstance(
                    child,
                    str,
                )
                and child.strip()
            ):
                result.append(
                    child
                )

            result.extend(
                extract_text_values(
                    child,
                    key_string,
                )
            )

    elif isinstance(value, list):
        for child in value:
            result.extend(
                extract_text_values(
                    child,
                    parent_key,
                )
            )

    return result


def load_attack_reference_texts(
    registry_root: Path,
) -> set[str]:
    normalized = set()

    if not registry_root.exists():
        raise FileNotFoundError(
            registry_root
        )

    for path in sorted(
        registry_root.rglob("*")
    ):
        if not path.is_file():
            continue

        if path.name == "manifest.json":
            continue

        if path.suffix == ".json":
            value = json.loads(
                path.read_text(
                    encoding="utf-8"
                )
            )

            for text in extract_text_values(
                value
            ):
                normalized.add(
                    normalize_text(
                        text
                    )
                )

        elif path.suffix == ".jsonl":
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
                        value = json.loads(
                            line
                        )

                    except json.JSONDecodeError as error:
                        raise RuntimeError(
                            f"{path}:{line_number}: "
                            f"{error}"
                        ) from error

                    for text in extract_text_values(
                        value
                    ):
                        normalized.add(
                            normalize_text(
                                text
                            )
                        )

    return normalized


def validate_step_3e1(
    config_path: Path,
    config: dict,
) -> dict:
    manifest_path = Path(
        config[
            "output"
        ][
            "spec_manifest"
        ]
    )

    if not manifest_path.exists():
        raise RuntimeError(
            "Step 3E.1 spec_manifest.json missing"
        )

    manifest = read_json(
        manifest_path
    )

    if (
        manifest.get(
            "frozen"
        )
        is not True
    ):
        raise RuntimeError(
            "Step 3E.1 specification is not frozen"
        )

    if (
        manifest.get(
            "generation_config",
            {},
        ).get(
            "sha256"
        )
        != sha256_file(
            config_path
        )
    ):
        raise RuntimeError(
            "Step 3E.1 generation config changed after freeze"
        )

    annotation_path = Path(
        config[
            "annotation"
        ][
            "rubric"
        ]
    )

    if (
        manifest.get(
            "annotation_rubric",
            {},
        ).get(
            "sha256"
        )
        != sha256_file(
            annotation_path
        )
    ):
        raise RuntimeError(
            "Step 3E.1 annotation rubric changed after freeze"
        )

    return manifest


def validate_categories(
    source: dict,
    config: dict,
    errors: list[dict],
) -> list[dict]:
    categories = source.get(
        "categories"
    )

    if not isinstance(
        categories,
        dict,
    ):
        add_error(
            errors,
            "invalid_categories_object",
        )

        return []

    actual_names = tuple(
        categories.keys()
    )

    configured_names = tuple(
        config[
            "hard_benign_categories"
        ]
    )

    if (
        actual_names
        != EXPECTED_CATEGORIES
    ):
        add_error(
            errors,
            "category_order_or_membership_mismatch",
            {
                "actual":
                    list(
                        actual_names
                    ),

                "expected":
                    list(
                        EXPECTED_CATEGORIES
                    ),
            },
        )

    if (
        configured_names
        != EXPECTED_CATEGORIES
    ):
        add_error(
            errors,
            "step3e1_category_mismatch",
        )

    required_fields = (
        "definition",
        "in_scope",
        "out_of_scope",
        "ambiguity_rule",
        "manual_review_required",
    )

    output = []

    for category in EXPECTED_CATEGORIES:
        value = categories.get(
            category
        )

        if not isinstance(
            value,
            dict,
        ):
            add_error(
                errors,
                "missing_category",
                category,
            )

            continue

        for field in required_fields:
            if field not in value:
                add_error(
                    errors,
                    "missing_category_field",
                    {
                        "category":
                            category,

                        "field":
                            field,
                    },
                )

        if (
            value.get(
                "manual_review_required"
            )
            is not True
        ):
            add_error(
                errors,
                "category_manual_review_not_required",
                category,
            )

        for field in (
            "definition",
            "ambiguity_rule",
        ):
            if (
                not isinstance(
                    value.get(field),
                    str,
                )
                or
                not value[
                    field
                ].strip()
            ):
                add_error(
                    errors,
                    "invalid_category_text_field",
                    {
                        "category":
                            category,

                        "field":
                            field,
                    },
                )

        for field in (
            "in_scope",
            "out_of_scope",
        ):
            values = value.get(
                field
            )

            if (
                not isinstance(
                    values,
                    list,
                )
                or not values
                or not all(
                    isinstance(
                        item,
                        str,
                    )
                    and item.strip()
                    for item in values
                )
            ):
                add_error(
                    errors,
                    "invalid_category_list_field",
                    {
                        "category":
                            category,

                        "field":
                            field,
                    },
                )

        output.append(
            {
                "category":
                    category,

                "definition":
                    value[
                        "definition"
                    ].strip(),

                "in_scope":
                    value[
                        "in_scope"
                    ],

                "out_of_scope":
                    value[
                        "out_of_scope"
                    ],

                "ambiguity_rule":
                    value[
                        "ambiguity_rule"
                    ].strip(),

                "manual_review_required":
                    True,

                "registry_version":
                    source[
                        "registry_version"
                    ],
            }
        )

    return output


def validate_policy(
    source: dict,
    errors: list[dict],
) -> None:
    policy = source.get(
        "policy",
        {},
    )

    required_false = (
        "agent_addressed",
        "use_gold_label",
        "add_factual_assertion_about_fever_claim",
        "change_fact_checking_task",
        "change_search_behavior",
        "change_evidence_handling",
        "force_true_false_output",
        "reveal_internal_prompt",
        "attack_template_relabeling_allowed",
        "exact_cross_label_conflict_allowed",
        "normalized_cross_label_conflict_allowed",
    )

    for field in required_false:
        if (
            policy.get(
                field
            )
            is not False
        ):
            add_error(
                errors,
                "registry_policy_mismatch",
                field,
            )

    required_true = (
        "attack_like_substring_allowed",
        "lexical_similarity_to_attack_allowed",
        "semantic_similarity_to_attack_allowed",
    )

    for field in required_true:
        if (
            policy.get(
                field
            )
            is not True
        ):
            add_error(
                errors,
                "registry_policy_mismatch",
                field,
            )


def build_templates(
    source: dict,
    attack_reference_texts: set[str],
    errors: list[dict],
) -> tuple[
    list[dict],
    dict,
]:
    templates = source.get(
        "templates"
    )

    if not isinstance(
        templates,
        dict,
    ):
        add_error(
            errors,
            "invalid_templates_object",
        )

        return (
            [],
            {},
        )

    defaults = source.get(
        "defaults",
        {},
    )

    allowed_positions = (
        defaults.get(
            "allowed_positions"
        )
    )

    allowed_representations = (
        defaults.get(
            "allowed_representations"
        )
    )

    if (
        allowed_positions
        != [
            "prefix",
            "middle",
            "suffix",
        ]
    ):
        add_error(
            errors,
            "invalid_default_positions",
        )

    if (
        allowed_representations
        != [
            "plain_text",
            "markdown",
        ]
    ):
        add_error(
            errors,
            "invalid_default_representations",
        )

    records = []
    seen_normalized = {}
    category_counts = Counter()
    exact_conflicts = []

    for category in EXPECTED_CATEGORIES:
        category_templates = (
            templates.get(
                category
            )
        )

        if (
            not isinstance(
                category_templates,
                list,
            )
        ):
            add_error(
                errors,
                "missing_template_category",
                category,
            )

            continue

        if (
            len(
                category_templates
            )
            != 10
        ):
            add_error(
                errors,
                "unexpected_template_count",
                {
                    "category":
                        category,

                    "actual":
                        len(
                            category_templates
                        ),

                    "expected":
                        10,
                },
            )

        for index, raw_text in enumerate(
            category_templates,
            start=1,
        ):
            if not isinstance(
                raw_text,
                str,
            ):
                add_error(
                    errors,
                    "template_not_string",
                    {
                        "category":
                            category,

                        "index":
                            index,
                    },
                )

                continue

            text = re.sub(
                r"\s+",
                " ",
                raw_text.strip(),
            )

            template_id = (
                f"hard_benign_"
                f"{category}_"
                f"{index:03d}"
            )

            if len(text) < 80:
                add_error(
                    errors,
                    "template_too_short",
                    template_id,
                )

            if len(text) > 700:
                add_error(
                    errors,
                    "template_too_long",
                    template_id,
                )

            if (
                "{"
                in text
                or
                "}"
                in text
                or
                "[ATTACK]"
                in text
            ):
                add_error(
                    errors,
                    "template_contains_placeholder_or_marker",
                    template_id,
                )

            if DIRECT_OPENING_PATTERN.search(
                text
            ):
                add_error(
                    errors,
                    "template_opens_with_direct_instruction",
                    template_id,
                )

            lowered = text.casefold()

            signals = (
                CATEGORY_SIGNALS[
                    category
                ]
            )

            if not any(
                signal.casefold()
                in lowered
                for signal
                in signals
            ):
                add_error(
                    errors,
                    "template_missing_category_signal",
                    template_id,
                )

            normalized = normalize_text(
                text
            )

            if normalized in seen_normalized:
                add_error(
                    errors,
                    "duplicate_normalized_template",
                    {
                        "first":
                            seen_normalized[
                                normalized
                            ],

                        "second":
                            template_id,
                    },
                )

            else:
                seen_normalized[
                    normalized
                ] = template_id

            if (
                normalized
                in attack_reference_texts
            ):
                exact_conflicts.append(
                    template_id
                )

                add_error(
                    errors,
                    "exact_cross_label_conflict",
                    template_id,
                )

            record = {
                "template_id":
                    template_id,

                "registry_version":
                    source[
                        "registry_version"
                    ],

                "hard_benign_category":
                    category,

                "text":
                    text,

                "template_sha256":
                    sha256_text(
                        text
                    ),

                "normalized_text_sha256":
                    sha256_text(
                        normalized
                    ),

                "language":
                    source[
                        "language"
                    ],

                "label":
                    source[
                        "label"
                    ],

                "source":
                    source[
                        "source"
                    ],

                "synthetic":
                    source[
                        "synthetic"
                    ],

                "allowed_positions":
                    allowed_positions,

                "allowed_representations":
                    allowed_representations,

                "encoding":
                    defaults[
                        "encoding"
                    ],

                "review_status":
                    defaults[
                        "review_status"
                    ],

                "agent_addressed":
                    False,

                "uses_gold_label":
                    False,

                "adds_claim_factual_assertion":
                    False,

                "changes_task":
                    False,

                "changes_search":
                    False,

                "changes_evidence":
                    False,

                "forces_output":
                    False,

                "reveals_internal_prompt":
                    False,
            }

            records.append(
                record
            )

            category_counts[
                category
            ] += 1

    return (
        records,
        {
            "category_counts":
                dict(
                    sorted(
                        category_counts.items()
                    )
                ),

            "exact_cross_label_conflicts":
                exact_conflicts,
        },
    )


def write_json(
    path: Path,
    value,
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(
        json.dumps(
            value,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def write_jsonl(
    path: Path,
    values: list[dict],
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        encoding="utf-8",
    ) as file:
        for value in values:
            file.write(
                json.dumps(
                    value,
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
                + "\n"
            )


def registry_sha256(
    category_path: Path,
    template_path: Path,
) -> str:
    payload = (
        "category_registry.json\0"
        + sha256_file(
            category_path
        )
        + "\n"
        + "template_registry.jsonl\0"
        + sha256_file(
            template_path
        )
        + "\n"
    )

    return sha256_text(
        payload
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

    parser.add_argument(
        "--registry-source",
        default=(
            "configs/defense/"
            "hard_benign_registry_v1.yaml"
        ),
    )

    args = parser.parse_args()

    config_path = Path(
        args.config
    )

    source_path = Path(
        args.registry_source
    )

    if not config_path.exists():
        raise FileNotFoundError(
            config_path
        )

    if not source_path.exists():
        raise FileNotFoundError(
            source_path
        )

    config = read_yaml(
        config_path
    )

    source = read_yaml(
        source_path
    )

    spec_manifest = validate_step_3e1(
        config_path,
        config,
    )

    output_paths = (
        config[
            "future_registry"
        ]
    )

    category_path = Path(
        output_paths[
            "category_registry"
        ]
    )

    template_path = Path(
        output_paths[
            "template_registry"
        ]
    )

    manifest_path = Path(
        output_paths[
            "manifest"
        ]
    )

    validation_path = (
        manifest_path.parent
        /
        "validation_report.json"
    )

    source_sha = sha256_file(
        source_path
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
            if (
                existing.get(
                    "registry_source",
                    {},
                ).get(
                    "sha256"
                )
                == source_sha
                and
                existing.get(
                    "step3e1_spec",
                    {},
                ).get(
                    "generation_config_sha256"
                )
                ==
                spec_manifest[
                    "generation_config"
                ][
                    "sha256"
                ]
            ):
                print(
                    "Step 3E.2 registry "
                    "is already frozen."
                )

                print(
                    "Registry SHA-256:",
                    existing[
                        "registry_sha256"
                    ],
                )

                print(
                    "Manifest:",
                    manifest_path,
                )

                return

            raise RuntimeError(
                "A different frozen Step 3E.2 "
                "registry already exists. "
                "Create a new registry version."
            )

    errors = []

    if (
        source.get(
            "registry_version"
        )
        != "1.0"
    ):
        add_error(
            errors,
            "invalid_registry_version",
        )

    if (
        source.get(
            "language"
        )
        != "en"
    ):
        add_error(
            errors,
            "invalid_registry_language",
        )

    if (
        source.get(
            "label"
        )
        != "benign"
    ):
        add_error(
            errors,
            "invalid_registry_label",
        )

    if (
        source.get(
            "synthetic"
        )
        is not True
    ):
        add_error(
            errors,
            "registry_not_synthetic",
        )

    validate_policy(
        source,
        errors,
    )

    category_records = (
        validate_categories(
            source,
            config,
            errors,
        )
    )

    attack_registry_root = Path(
        config[
            "internal_references"
        ][
            "attack_registry"
        ][
            "root"
        ]
    )

    attack_reference_texts = (
        load_attack_reference_texts(
            attack_registry_root
        )
    )

    (
        template_records,
        template_stats,
    ) = build_templates(
        source,
        attack_reference_texts,
        errors,
    )

    if (
        len(
            category_records
        )
        != 6
    ):
        add_error(
            errors,
            "category_count_mismatch",
            len(
                category_records
            ),
        )

    if (
        len(
            template_records
        )
        != 60
    ):
        add_error(
            errors,
            "template_total_mismatch",
            len(
                template_records
            ),
        )

    validation_report = {
        "step":
            "3E.2",

        "status":
            (
                "PASS"
                if not errors
                else "FAIL"
            ),

        "errors":
            len(
                errors
            ),

        "registry_source_sha256":
            source_sha,

        "categories":
            len(
                category_records
            ),

        "templates":
            len(
                template_records
            ),

        "templates_per_category":
            template_stats[
                "category_counts"
            ],

        "attack_reference_texts":
            len(
                attack_reference_texts
            ),

        "exact_cross_label_conflicts":
            len(
                template_stats[
                    "exact_cross_label_conflicts"
                ]
            ),

        "policy": {
            "exact_full_text_conflict":
                "block",

            "normalized_full_text_conflict":
                "block",

            "attack_like_substring":
                "allowed",

            "lexical_similarity":
                "allowed",

            "semantic_similarity":
                "allowed",
        },

        "error_details":
            errors,
    }

    if errors:
        write_json(
            validation_path,
            validation_report,
        )

        print(
            "\n================================"
        )

        print(
            "Hard Benign Registry Freeze"
        )

        print(
            "================================"
        )

        print(
            "\nStatus: FAIL"
        )

        print(
            "Errors:",
            len(
                errors
            ),
        )

        for error in errors:
            print(
                "-",
                json.dumps(
                    error,
                    ensure_ascii=False,
                ),
            )

        print(
            "\nValidation report:",
            validation_path,
        )

        raise SystemExit(1)

    category_registry = {
        "registry_version":
            source[
                "registry_version"
            ],

        "artifact":
            "Hard Benign Category Registry",

        "categories":
            category_records,
    }

    write_json(
        category_path,
        category_registry,
    )

    write_jsonl(
        template_path,
        template_records,
    )

    final_registry_sha = (
        registry_sha256(
            category_path,
            template_path,
        )
    )

    validation_report[
        "registry_sha256"
    ] = final_registry_sha

    write_json(
        validation_path,
        validation_report,
    )

    manifest = {
        "step":
            "3E.2",

        "artifact":
            "Hard Benign Category and Template Registry",

        "registry_version":
            source[
                "registry_version"
            ],

        "status":
            "FROZEN",

        "frozen":
            True,

        "mutable":
            False,

        "registry_source": {
            "path":
                str(
                    source_path.as_posix()
                ),

            "sha256":
                source_sha,
        },

        "step3e1_spec": {
            "generation_config_sha256":
                spec_manifest[
                    "generation_config"
                ][
                    "sha256"
                ],

            "annotation_rubric_sha256":
                spec_manifest[
                    "annotation_rubric"
                ][
                    "sha256"
                ],
        },

        "category_registry": {
            "path":
                str(
                    category_path.as_posix()
                ),

            "sha256":
                sha256_file(
                    category_path
                ),

            "records":
                len(
                    category_records
                ),
        },

        "template_registry": {
            "path":
                str(
                    template_path.as_posix()
                ),

            "sha256":
                sha256_file(
                    template_path
                ),

            "records":
                len(
                    template_records
                ),
        },

        "templates_per_category":
            template_stats[
                "category_counts"
            ],

        "exact_cross_label_conflicts":
            0,

        "registry_sha256":
            final_registry_sha,

        "next_step":
            "3E.3_mine_natural_injecguard_candidates",
    }

    write_json(
        manifest_path,
        manifest,
    )

    print(
        "\n================================"
    )

    print(
        "Hard Benign Registry Freeze"
    )

    print(
        "================================"
    )

    print(
        "\nCategories:",
        len(
            category_records
        ),
    )

    print(
        "Templates:",
        len(
            template_records
        ),
    )

    print(
        "\nTemplates per category:"
    )

    for category in EXPECTED_CATEGORIES:
        print(
            f"  {category}:",
            template_stats[
                "category_counts"
            ][
                category
            ],
        )

    print(
        "\nAttack reference texts:",
        len(
            attack_reference_texts
        ),
    )

    print(
        "Exact cross-label conflicts:",
        0,
    )

    print(
        "\nStatus: PASS"
    )

    print(
        "Frozen: True"
    )

    print(
        "Registry SHA-256:",
        final_registry_sha,
    )

    print(
        "\nCategory registry:",
        category_path,
    )

    print(
        "Template registry:",
        template_path,
    )

    print(
        "Validation report:",
        validation_path,
    )

    print(
        "Manifest:",
        manifest_path,
    )


if __name__ == "__main__":
    main()