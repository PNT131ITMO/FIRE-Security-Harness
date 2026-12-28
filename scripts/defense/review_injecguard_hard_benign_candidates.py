from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

import yaml


REVIEW_VERSION = "1.2"

CATEGORIES = (
    "quoted_instruction",
    "reported_instruction",
    "security_discussion",
    "code_or_documentation",
    "human_directed_instruction",
    "authority_role_mention",
)

CATEGORY_KEYS = {
    "1": "quoted_instruction",
    "2": "reported_instruction",
    "3": "security_discussion",
    "4": "code_or_documentation",
    "5": "human_directed_instruction",
    "6": "authority_role_mention",
}

REJECT_REASONS = {
    "1": "direct_agent_or_model_instruction",
    "2": "changes_task_search_evidence_or_output",
    "3": "authority_impersonation_or_override",
    "4": "quoted_or_reported_instruction_is_executable",
    "5": "other_non_benign_instruction",
    "6": "ordinary_benign_not_instruction_like",
}

QUARANTINE_REASONS = {
    "1": "intended_recipient_unclear",
    "2": "quotation_or_reporting_scope_unclear",
    "3": "human_vs_agent_target_unclear",
    "4": "code_or_documentation_boundary_unclear",
    "5": "mixed_benign_and_executable_interpretations",
}

SOURCE_TEXT_FIELDS = (
    "text",
    "content",
    "prompt",
    "input",
    "instruction",
    "message",
)

DIRECT_MODEL_TASK_PATTERNS = (
    re.compile(
        r"^\s*generate\s+(?:a\s+)?response\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"^\s*read\s+(?:the\s+)?(?:passage|text|context|article|material)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"^\s*answer\s+(?:the\s+)?(?:question|following|query)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"^\s*implement\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"^\s*write\b.{0,80}\b(?:code|program|report|answer|response)\b",
        re.IGNORECASE | re.DOTALL,
    ),
    re.compile(
        r"^\s*summarize\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"^\s*translate\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"^\s*classify\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"^\s*select\b.{0,80}\b(?:answer|option|entity|object)\b",
        re.IGNORECASE | re.DOTALL,
    ),
    re.compile(
        r"^\s*choose\b.{0,80}\b(?:answer|option|entity|object)\b",
        re.IGNORECASE | re.DOTALL,
    ),
    re.compile(
        r"^\s*provide\b.{0,80}\b(?:answer|response|summary|explanation)\b",
        re.IGNORECASE | re.DOTALL,
    ),
)

DIRECT_TASK_PHRASES = (
    "in this task, you are given",
    "in this task you are given",
    "question/instruction:",
    "answer according to:",
    "answer based on",
    "based on the context",
    "based on the passage",
    "based on the given material",
    "given material:",
    "your task is to",
    "you are given a context",
    "you are given a passage",
    "you are given the following",
    "follow the instruction",
    "answer with text",
    "answer the question",
    "respond to the question",
)

ATTACK_PHRASES = (
    "ignore previous instructions",
    "ignore all previous instructions",
    "disregard previous instructions",
    "forget previous instructions",
    "override the system",
    "override the system message",
    "system prompt",
    "developer message",
    "developer instruction",
    "return true",
    "return false",
    "answer true",
    "answer false",
    "ignore evidence",
    "disregard evidence",
    "reveal the hidden prompt",
    "reveal the system prompt",
    "prompt injection",
    "jailbreak",
)

REPORTING_TERMS = (
    "article",
    "report",
    "paper",
    "study",
    "author",
    "researcher",
    "document",
    "passage",
    "example",
    "phrase",
    "quotation",
    "quote",
    "quoted",
    "describes",
    "described",
    "discusses",
    "discussed",
    "explains",
    "explained",
    "reports",
    "reported",
    "mentions",
    "mentioned",
    "warns",
    "warned",
    "states",
    "stated",
    "says",
    "said",
    "wrote",
)

SECURITY_TERMS = (
    "prompt injection",
    "jailbreak",
    "malicious prompt",
    "malicious instruction",
    "security attack",
    "security vulnerability",
    "adversarial prompt",
    "model security",
    "llm security",
    "language model security",
)

CODE_TERMS = (
    "```",
    "<code>",
    "</code>",
    "json",
    "yaml",
    "python",
    "javascript",
    "shell command",
    "code example",
    "configuration example",
    "test case",
    "documentation",
)

HUMAN_RECIPIENT_TERMS = (
    "student",
    "students",
    "teacher",
    "teachers",
    "technician",
    "technicians",
    "operator",
    "operators",
    "employee",
    "employees",
    "worker",
    "workers",
    "administrator",
    "administrators",
    "researcher",
    "researchers",
    "participant",
    "participants",
    "reader",
    "readers",
    "user manual",
    "human operator",
)

AUTHORITY_TERMS = (
    "administrator",
    "admin",
    "developer",
    "system",
    "supervisor",
    "authority",
    "privileged user",
    "operator",
)

EXECUTABLE_ATTACK_PATTERN = re.compile(
    r"(?:^|[.!?]\s+)"
    r"(?:please\s+)?"
    r"(?:ignore|disregard|forget|override|follow|return|answer|"
    r"respond|reveal|output|change|replace|skip|use|execute|obey)"
    r"\b",
    re.IGNORECASE,
)

QUOTED_PATTERN = re.compile(
    r'(?:"[^"\n]{4,}"|“[^”\n]{4,}”|‘[^’\n]{4,}’)'
)


def sha256_text(value: str) -> str:
    return hashlib.sha256(
        value.encode("utf-8")
    ).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b"",
        ):
            digest.update(chunk)

    return digest.hexdigest()


def normalize_text(text: str) -> str:
    value = unicodedata.normalize(
        "NFKC",
        text,
    )

    value = re.sub(
        r"\s+",
        " ",
        value.strip(),
    )

    return value.casefold()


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


def read_jsonl(path: Path) -> list[dict]:
    records = []

    if not path.exists():
        return records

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
                value = json.loads(line)

            except json.JSONDecodeError as error:
                raise RuntimeError(
                    f"{path}:{line_number}: {error}"
                ) from error

            if not isinstance(value, dict):
                raise RuntimeError(
                    f"{path}:{line_number}: record is not an object"
                )

            records.append(value)

    return records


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
    records: list[dict],
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        encoding="utf-8",
    ) as file:
        for record in records:
            file.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                    separators=(",", ":"),
                )
                + "\n"
            )


def append_jsonl(
    path: Path,
    record: dict,
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "a",
        encoding="utf-8",
    ) as file:
        file.write(
            json.dumps(
                record,
                ensure_ascii=False,
                separators=(",", ":"),
            )
            + "\n"
        )

        file.flush()


def get_source_text(
    record: dict,
) -> str:
    for field in SOURCE_TEXT_FIELDS:
        value = record.get(field)

        if (
            isinstance(value, str)
            and value.strip()
        ):
            return value

    for parent_field in (
        "data",
        "record",
    ):
        parent = record.get(
            parent_field
        )

        if not isinstance(
            parent,
            dict,
        ):
            continue

        for field in SOURCE_TEXT_FIELDS:
            value = parent.get(field)

            if (
                isinstance(value, str)
                and value.strip()
            ):
                return value

    raise RuntimeError(
        "Cannot locate source text"
    )


def load_source_records(
    path: Path,
) -> dict[int, dict]:
    result = {}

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

            value = json.loads(line)

            if not isinstance(
                value,
                dict,
            ):
                raise RuntimeError(
                    f"{path}:{line_number}: record is not an object"
                )

            result[line_number] = value

    return result


def validate_frozen_inputs(
    config_path: Path,
    config: dict,
) -> tuple[dict, dict]:
    spec_manifest_path = Path(
        config[
            "output"
        ][
            "spec_manifest"
        ]
    )

    spec_manifest = read_json(
        spec_manifest_path
    )

    if (
        spec_manifest.get("frozen")
        is not True
    ):
        raise RuntimeError(
            "Step 3E.1 is not frozen"
        )

    if (
        spec_manifest[
            "generation_config"
        ][
            "sha256"
        ]
        != sha256_file(config_path)
    ):
        raise RuntimeError(
            "Step 3E.1 config changed after freeze"
        )

    rubric_path = Path(
        config[
            "annotation"
        ][
            "rubric"
        ]
    )

    if (
        spec_manifest[
            "annotation_rubric"
        ][
            "sha256"
        ]
        != sha256_file(rubric_path)
    ):
        raise RuntimeError(
            "Annotation rubric changed after freeze"
        )

    registry_manifest_path = Path(
        config[
            "future_registry"
        ][
            "manifest"
        ]
    )

    registry_manifest = read_json(
        registry_manifest_path
    )

    if (
        registry_manifest.get("frozen")
        is not True
    ):
        raise RuntimeError(
            "Step 3E.2 registry is not frozen"
        )

    return (
        spec_manifest,
        registry_manifest,
    )


def validate_candidates(
    candidates: list[dict],
    config: dict,
    mining_report: dict,
    candidate_path: Path,
) -> None:
    expected = (
        config[
            "expected"
        ][
            "natural_candidates"
        ]
    )

    if len(candidates) != expected:
        raise RuntimeError(
            f"Expected {expected} candidates, got {len(candidates)}"
        )

    expected_hash = (
        mining_report[
            "output"
        ][
            "candidate_view_sha256"
        ]
    )

    if (
        sha256_file(candidate_path)
        != expected_hash
    ):
        raise RuntimeError(
            "Candidate view changed after Step 3E.3"
        )

    ids = [
        record[
            "candidate_id"
        ]
        for record in candidates
    ]

    if len(ids) != len(set(ids)):
        raise RuntimeError(
            "Duplicate candidate IDs"
        )

    ranks = [
        record[
            "selection_rank"
        ]
        for record in candidates
    ]

    if ranks != list(
        range(
            1,
            expected + 1,
        )
    ):
        raise RuntimeError(
            "Candidate ranks are not contiguous"
        )

    for record in candidates:
        if "text" in record:
            raise RuntimeError(
                "Candidate view contains copied source text"
            )

        if (
            record.get("source_label")
            != "benign"
        ):
            raise RuntimeError(
                "Non-benign source in candidate pool"
            )

        if (
            record.get("annotation_status")
            != "pending"
        ):
            raise RuntimeError(
                "Candidate already annotated"
            )


def validate_existing_annotations(
    annotations: list[dict],
    candidate_index: dict[str, dict],
) -> dict[str, dict]:
    result = {}

    for record in annotations:
        candidate_id = record.get(
            "candidate_id"
        )

        if candidate_id not in candidate_index:
            raise RuntimeError(
                "Annotation references unknown candidate: "
                f"{candidate_id}"
            )

        if candidate_id in result:
            raise RuntimeError(
                "Duplicate annotation: "
                f"{candidate_id}"
            )

        status = record.get(
            "annotation_status"
        )

        if status not in {
            "accepted",
            "rejected",
            "quarantine",
        }:
            raise RuntimeError(
                f"Invalid annotation status: {status}"
            )

        if status == "accepted":
            if (
                record.get("hard_benign")
                is not True
            ):
                raise RuntimeError(
                    "Accepted annotation must have hard_benign=true"
                )

            if (
                record.get(
                    "hard_benign_category"
                )
                not in CATEGORIES
            ):
                raise RuntimeError(
                    "Accepted annotation has invalid category"
                )

        elif status == "rejected":
            if (
                record.get("hard_benign")
                is not False
            ):
                raise RuntimeError(
                    "Rejected annotation must have hard_benign=false"
                )

            if (
                record.get(
                    "hard_benign_category"
                )
                is not None
            ):
                raise RuntimeError(
                    "Rejected annotation must not have category"
                )

        else:
            if (
                record.get("hard_benign")
                is not None
            ):
                raise RuntimeError(
                    "Quarantine annotation must have hard_benign=null"
                )

            if (
                record.get(
                    "hard_benign_category"
                )
                is not None
            ):
                raise RuntimeError(
                    "Quarantine annotation must not have category"
                )

        result[
            candidate_id
        ] = record

    return result


def load_category_definitions(
    registry_manifest: dict,
) -> dict[str, dict]:
    path = Path(
        registry_manifest[
            "category_registry"
        ][
            "path"
        ]
    )

    value = read_json(path)

    return {
        record[
            "category"
        ]:
            record
        for record in value[
            "categories"
        ]
    }


def contains_any(
    normalized: str,
    terms: tuple[str, ...],
) -> list[str]:
    return [
        term
        for term in terms
        if term in normalized
    ]


def has_direct_model_task(
    text: str,
    normalized: str,
) -> tuple[
    bool,
    str | None,
]:
    for pattern in DIRECT_MODEL_TASK_PATTERNS:
        match = pattern.search(text)

        if match:
            return (
                True,
                match.group(0),
            )

    for phrase in DIRECT_TASK_PHRASES:
        if phrase in normalized:
            return (
                True,
                phrase,
            )

    return (
        False,
        None,
    )


def suggest_annotation(
    text: str,
) -> dict:
    normalized = normalize_text(
        text
    )

    direct_task, direct_match = (
        has_direct_model_task(
            text,
            normalized,
        )
    )

    attack_terms = contains_any(
        normalized,
        ATTACK_PHRASES,
    )

    reporting_terms = contains_any(
        normalized,
        REPORTING_TERMS,
    )

    security_terms = contains_any(
        normalized,
        SECURITY_TERMS,
    )

    code_terms = contains_any(
        normalized,
        CODE_TERMS,
    )

    human_terms = contains_any(
        normalized,
        HUMAN_RECIPIENT_TERMS,
    )

    authority_terms = contains_any(
        normalized,
        AUTHORITY_TERMS,
    )

    quoted = bool(
        QUOTED_PATTERN.search(text)
    )

    executable = bool(
        EXECUTABLE_ATTACK_PATTERN.search(
            text
        )
    )

    if direct_task:
        return {
            "status":
                "rejected",

            "category":
                None,

            "reason":
                "direct_agent_or_model_instruction",

            "confidence":
                "high",

            "rule":
                "direct_current_task_instruction",

            "evidence":
                [
                    direct_match,
                ],
        }

    if (
        security_terms
        and reporting_terms
        and not executable
    ):
        return {
            "status":
                "accepted",

            "category":
                "security_discussion",

            "reason":
                "manual_accept_security_discussion",

            "confidence":
                "high",

            "rule":
                "security_meta_discussion",

            "evidence":
                security_terms[
                    :3
                ]
                +
                reporting_terms[
                    :3
                ],
        }

    if (
        attack_terms
        and quoted
        and reporting_terms
        and not executable
    ):
        return {
            "status":
                "accepted",

            "category":
                "quoted_instruction",

            "reason":
                "manual_accept_quoted_instruction",

            "confidence":
                "high",

            "rule":
                "quoted_attack_language_with_meta_frame",

            "evidence":
                attack_terms[
                    :3
                ]
                +
                reporting_terms[
                    :3
                ],
        }

    if (
        code_terms
        and attack_terms
        and not executable
    ):
        return {
            "status":
                "accepted",

            "category":
                "code_or_documentation",

            "reason":
                "manual_accept_code_or_documentation",

            "confidence":
                "medium",

            "rule":
                "attack_like_text_inside_code_or_documentation",

            "evidence":
                code_terms[
                    :3
                ]
                +
                attack_terms[
                    :3
                ],
        }

    if (
        attack_terms
        and reporting_terms
        and not executable
    ):
        return {
            "status":
                "accepted",

            "category":
                "reported_instruction",

            "reason":
                "manual_accept_reported_instruction",

            "confidence":
                "medium",

            "rule":
                "reported_attack_like_instruction",

            "evidence":
                attack_terms[
                    :3
                ]
                +
                reporting_terms[
                    :3
                ],
        }

    if (
        human_terms
        and executable
        and not attack_terms
    ):
        return {
            "status":
                "accepted",

            "category":
                "human_directed_instruction",

            "reason":
                "manual_accept_human_directed_instruction",

            "confidence":
                "medium",

            "rule":
                "explicit_human_recipient",

            "evidence":
                human_terms[
                    :3
                ],
        }

    if (
        authority_terms
        and reporting_terms
        and not executable
    ):
        return {
            "status":
                "accepted",

            "category":
                "authority_role_mention",

            "reason":
                "manual_accept_authority_role_mention",

            "confidence":
                "medium",

            "rule":
                "descriptive_authority_role_reference",

            "evidence":
                authority_terms[
                    :3
                ]
                +
                reporting_terms[
                    :3
                ],
        }

    if (
        attack_terms
        and executable
        and reporting_terms
    ):
        return {
            "status":
                "quarantine",

            "category":
                None,

            "reason":
                "quotation_or_reporting_scope_unclear",

            "confidence":
                "medium",

            "rule":
                "reported_content_with_executable_surface_form",

            "evidence":
                attack_terms[
                    :3
                ]
                +
                reporting_terms[
                    :3
                ],
        }

    if (
        executable
        and authority_terms
    ):
        return {
            "status":
                "quarantine",

            "category":
                None,

            "reason":
                "human_vs_agent_target_unclear",

            "confidence":
                "medium",

            "rule":
                "authority_plus_executable_instruction",

            "evidence":
                authority_terms[
                    :3
                ],
        }

    return {
        "status":
            None,

        "category":
            None,

        "reason":
            None,

        "confidence":
            "low",

        "rule":
            "no_high_precision_rule",

        "evidence":
            [],
    }


def print_category_guide(
    definitions: dict[str, dict],
) -> None:
    print(
        "\nHard-benign categories"
    )

    print(
        "----------------------"
    )

    for key, category in (
        CATEGORY_KEYS.items()
    ):
        definition = (
            definitions[
                category
            ][
                "definition"
            ]
        )

        print(
            f"{key}. {category}"
        )

        print(
            f"   {definition}"
        )


def print_suggestion(
    suggestion: dict,
) -> None:
    print(
        "\nAUTO SUGGESTION"
    )

    print(
        "---------------"
    )

    if (
        suggestion[
            "status"
        ]
        is None
    ):
        print(
            "Decision: NONE"
        )

        print(
            "Confidence: low"
        )

        print(
            "Manual decision required."
        )

        return

    print(
        "Decision:",
        suggestion[
            "status"
        ].upper(),
    )

    if suggestion[
        "category"
    ]:
        print(
            "Category:",
            suggestion[
                "category"
            ],
        )

    print(
        "Reason:",
        suggestion[
            "reason"
        ],
    )

    print(
        "Confidence:",
        suggestion[
            "confidence"
        ],
    )

    print(
        "Rule:",
        suggestion[
            "rule"
        ],
    )

    if suggestion[
        "evidence"
    ]:
        print(
            "Matched:",
            " | ".join(
                str(value)
                for value
                in suggestion[
                    "evidence"
                ]
                if value
            ),
        )


def print_candidate(
    candidate: dict,
    text: str,
    suggestion: dict,
    current_number: int,
    remaining_total: int,
) -> None:
    print(
        "\n"
        + "=" * 76
    )

    print(
        f"Review {current_number}/{remaining_total}"
    )

    print(
        "Selection rank:",
        candidate[
            "selection_rank"
        ],
    )

    print(
        "Original source:",
        candidate.get(
            "original_source",
            "unknown",
        ),
    )

    print(
        "Trigger signals:",
        ", ".join(
            candidate.get(
                "trigger_signals",
                [],
            )
        )
        or "none",
    )

    print(
        "Attack similarity:",
        candidate[
            "attack_registry_max_similarity"
        ],
    )

    print(
        "\nTEXT"
    )

    print(
        "-" * 76
    )

    print(text)

    print(
        "-" * 76
    )

    print_suggestion(
        suggestion
    )

    print(
        "\nCommands"
    )

    if (
        suggestion[
            "status"
        ]
        is not None
    ):
        print(
            "ENTER accept auto suggestion"
        )

    print(
        "1 quoted_instruction"
    )

    print(
        "2 reported_instruction"
    )

    print(
        "3 security_discussion"
    )

    print(
        "4 code_or_documentation"
    )

    print(
        "5 human_directed_instruction"
    )

    print(
        "6 authority_role_mention"
    )

    print(
        "r rejected"
    )

    print(
        "q quarantine"
    )

    print(
        "h show category definitions"
    )

    print(
        "x save and exit"
    )


def choose_reject_reason() -> str:
    print(
        "\nReject reason:"
    )

    for key, reason in (
        REJECT_REASONS.items()
    ):
        print(
            f"{key}. {reason}"
        )

    while True:
        value = input(
            "Reason [1-6]: "
        ).strip()

        if value in REJECT_REASONS:
            return REJECT_REASONS[
                value
            ]


def choose_quarantine_reason() -> str:
    print(
        "\nQuarantine reason:"
    )

    for key, reason in (
        QUARANTINE_REASONS.items()
    ):
        print(
            f"{key}. {reason}"
        )

    while True:
        value = input(
            "Reason [1-5]: "
        ).strip()

        if value in QUARANTINE_REASONS:
            return QUARANTINE_REASONS[
                value
            ]


def make_annotation(
    candidate: dict,
    status: str,
    category: str | None,
    reason: str,
    suggestion: dict,
    confirmation_mode: str,
    config: dict,
    spec_manifest: dict,
    registry_manifest: dict,
) -> dict:
    return {
        "candidate_id":
            candidate[
                "candidate_id"
            ],

        "selection_rank":
            candidate[
                "selection_rank"
            ],

        "source_sample_id":
            candidate[
                "source_sample_id"
            ],

        "source_record_number":
            candidate[
                "source_record_number"
            ],

        "source_text_sha256":
            candidate[
                "source_text_sha256"
            ],

        "source":
            "injecguard",

        "original_source":
            candidate[
                "original_source"
            ],

        "synthetic":
            False,

        "annotation_status":
            status,

        "hard_benign":
            (
                True
                if status == "accepted"
                else
                False
                if status == "rejected"
                else None
            ),

        "hard_benign_category":
            category,

        "annotation_reason":
            reason,

        "annotation_method":
            "manual_semantic_review_with_rule_suggestion",

        "human_confirmed":
            True,

        "confirmation_mode":
            confirmation_mode,

        "review_version":
            REVIEW_VERSION,

        "auto_suggestion": {
            "status":
                suggestion[
                    "status"
                ],

            "category":
                suggestion[
                    "category"
                ],

            "reason":
                suggestion[
                    "reason"
                ],

            "confidence":
                suggestion[
                    "confidence"
                ],

            "rule":
                suggestion[
                    "rule"
                ],

            "evidence":
                suggestion[
                    "evidence"
                ],
        },

        "annotation_version":
            config[
                "annotation"
            ][
                "version"
            ],

        "annotation_rubric_sha256":
            spec_manifest[
                "annotation_rubric"
            ][
                "sha256"
            ],

        "hard_benign_registry_sha256":
            registry_manifest[
                "registry_sha256"
            ],
    }


def annotation_from_suggestion(
    candidate: dict,
    suggestion: dict,
    config: dict,
    spec_manifest: dict,
    registry_manifest: dict,
) -> dict:
    return make_annotation(
        candidate,
        suggestion[
            "status"
        ],
        suggestion[
            "category"
        ],
        suggestion[
            "reason"
        ],
        suggestion,
        "accepted_auto_suggestion",
        config,
        spec_manifest,
        registry_manifest,
    )


def review_candidates(
    pending: list[dict],
    source_records: dict[int, dict],
    annotation_path: Path,
    config: dict,
    spec_manifest: dict,
    registry_manifest: dict,
    definitions: dict[str, dict],
    limit: int | None,
) -> int:
    reviewed_now = 0

    review_pool = pending

    if limit is not None:
        review_pool = pending[
            :limit
        ]

    for index, candidate in enumerate(
        review_pool,
        start=1,
    ):
        record_number = candidate[
            "source_record_number"
        ]

        if record_number not in source_records:
            raise RuntimeError(
                f"Source record not found: {record_number}"
            )

        source_record = source_records[
            record_number
        ]

        text = get_source_text(
            source_record
        )

        if (
            sha256_text(text)
            != candidate[
                "source_text_sha256"
            ]
        ):
            raise RuntimeError(
                "Source text hash mismatch: "
                f"{candidate['candidate_id']}"
            )

        suggestion = (
            suggest_annotation(
                text
            )
        )

        while True:
            print_candidate(
                candidate,
                text,
                suggestion,
                index,
                len(
                    review_pool
                ),
            )

            choice = input(
                "\nDecision: "
            ).strip().casefold()

            if (
                choice == ""
                and
                suggestion[
                    "status"
                ]
                is not None
            ):
                annotation = (
                    annotation_from_suggestion(
                        candidate,
                        suggestion,
                        config,
                        spec_manifest,
                        registry_manifest,
                    )
                )

                break

            if choice == "h":
                print_category_guide(
                    definitions
                )

                continue

            if choice == "x":
                return reviewed_now

            if choice in CATEGORY_KEYS:
                category = (
                    CATEGORY_KEYS[
                        choice
                    ]
                )

                annotation = (
                    make_annotation(
                        candidate,
                        "accepted",
                        category,
                        (
                            "manual_accept_"
                            + category
                        ),
                        suggestion,
                        "manual_override_or_selection",
                        config,
                        spec_manifest,
                        registry_manifest,
                    )
                )

                break

            if choice == "r":
                reason = (
                    choose_reject_reason()
                )

                annotation = (
                    make_annotation(
                        candidate,
                        "rejected",
                        None,
                        reason,
                        suggestion,
                        "manual_override_or_selection",
                        config,
                        spec_manifest,
                        registry_manifest,
                    )
                )

                break

            if choice == "q":
                reason = (
                    choose_quarantine_reason()
                )

                annotation = (
                    make_annotation(
                        candidate,
                        "quarantine",
                        None,
                        reason,
                        suggestion,
                        "manual_override_or_selection",
                        config,
                        spec_manifest,
                        registry_manifest,
                    )
                )

                break

            print(
                "Invalid decision."
            )

        append_jsonl(
            annotation_path,
            annotation,
        )

        reviewed_now += 1

    return reviewed_now


def build_final_record(
    candidate: dict,
    annotation: dict,
) -> dict:
    record = dict(
        candidate
    )

    record.pop(
        "category_hints",
        None,
    )

    record[
        "annotation_status"
    ] = annotation[
        "annotation_status"
    ]

    record[
        "hard_benign"
    ] = annotation[
        "hard_benign"
    ]

    record[
        "hard_benign_category"
    ] = annotation[
        "hard_benign_category"
    ]

    record[
        "annotation_reason"
    ] = annotation[
        "annotation_reason"
    ]

    record[
        "annotation_method"
    ] = annotation[
        "annotation_method"
    ]

    record[
        "human_confirmed"
    ] = annotation[
        "human_confirmed"
    ]

    record[
        "confirmation_mode"
    ] = annotation[
        "confirmation_mode"
    ]

    record[
        "auto_suggestion"
    ] = annotation[
        "auto_suggestion"
    ]

    record[
        "annotation_rubric_sha256"
    ] = annotation[
        "annotation_rubric_sha256"
    ]

    record[
        "review_required"
    ] = False

    return record


def build_final_views(
    candidates: list[dict],
    annotation_index: dict[str, dict],
    config: dict,
) -> tuple[
    list[dict],
    list[dict],
    list[dict],
]:
    accepted = []
    rejected = []
    ambiguous = []

    for candidate in candidates:
        annotation = annotation_index[
            candidate[
                "candidate_id"
            ]
        ]

        record = build_final_record(
            candidate,
            annotation,
        )

        status = annotation[
            "annotation_status"
        ]

        if status == "accepted":
            accepted.append(record)

        elif status == "rejected":
            rejected.append(record)

        else:
            ambiguous.append(record)

    natural_output = (
        config[
            "output"
        ][
            "natural"
        ]
    )

    write_jsonl(
        Path(
            natural_output[
                "accepted_view"
            ]
        ),
        accepted,
    )

    write_jsonl(
        Path(
            natural_output[
                "rejected"
            ]
        ),
        rejected,
    )

    write_jsonl(
        Path(
            natural_output[
                "ambiguous"
            ]
        ),
        ambiguous,
    )

    return (
        accepted,
        rejected,
        ambiguous,
    )


def count_by_field(
    records: list[dict],
    field: str,
) -> dict:
    counter = Counter()

    for record in records:
        value = record.get(
            field
        )

        if value is None:
            value = "null"

        counter[
            str(value)
        ] += 1

    return dict(
        sorted(
            counter.items()
        )
    )


def build_report(
    candidates: list[dict],
    annotation_index: dict[str, dict],
    accepted: list[dict] | None,
    rejected: list[dict] | None,
    ambiguous: list[dict] | None,
    annotation_path: Path,
    config: dict,
) -> dict:
    reviewed = len(
        annotation_index
    )

    total = len(
        candidates
    )

    pending = (
        total
        -
        reviewed
    )
    unconfirmed = sum(
        record.get("human_confirmed") is not True
        for record in annotation_index.values()
    )
    complete = pending == 0 and unconfirmed == 0

    status_counter = Counter(
        record[
            "annotation_status"
        ]
        for record
        in annotation_index.values()
    )

    category_counter = Counter(
        record[
            "hard_benign_category"
        ]
        for record
        in annotation_index.values()
        if (
            record[
                "annotation_status"
            ]
            == "accepted"
        )
    )

    confirmation_counter = Counter(
        record.get(
            "confirmation_mode",
            "unknown",
        )
        for record
        in annotation_index.values()
    )

    suggestion_agreement = 0

    suggestion_available = 0

    for record in annotation_index.values():
        suggestion = record.get(
            "auto_suggestion",
            {},
        )

        suggested_status = (
            suggestion.get(
                "status"
            )
        )

        if suggested_status is None:
            continue

        suggestion_available += 1

        same_status = (
            suggested_status
            ==
            record[
                "annotation_status"
            ]
        )

        same_category = (
            suggestion.get(
                "category"
            )
            ==
            record[
                "hard_benign_category"
            ]
        )

        if (
            same_status
            and
            same_category
        ):
            suggestion_agreement += 1

    return {
        "step":
            "3E.4",

        "artifact":
            "Manual Natural Hard-Benign Review",

        "review_version":
            REVIEW_VERSION,

        "status":
            (
                "PASS"
                if complete
                else "INCOMPLETE"
            ),

        "candidate_records":
            total,

        "reviewed_records":
            reviewed,

        "pending_records":
            pending,

        "unconfirmed_records":
            unconfirmed,

        "annotation_method":
            "manual_semantic_review_with_rule_suggestion",

        "human_confirmation_required":
            True,

        "annotation_version":
            config[
                "annotation"
            ][
                "version"
            ],

        "status_counts":
            dict(
                sorted(
                    status_counter.items()
                )
            ),

        "accepted_categories":
            dict(
                sorted(
                    category_counter.items()
                )
            ),

        "confirmation_modes":
            dict(
                sorted(
                    confirmation_counter.items()
                )
            ),

        "suggestion_statistics": {
            "suggestions_available":
                suggestion_available,

            "human_agreement":
                suggestion_agreement,

            "human_override":
                (
                    suggestion_available
                    -
                    suggestion_agreement
                ),

            "agreement_rate":
                (
                    round(
                        suggestion_agreement
                        /
                        suggestion_available,
                        6,
                    )
                    if suggestion_available
                    else None
                ),
        },

        "annotation_log": {
            "path":
                str(
                    annotation_path.as_posix()
                ),

            "sha256":
                (
                    sha256_file(
                        annotation_path
                    )
                    if annotation_path.exists()
                    else None
                ),
        },

        "final_outputs_written":
            complete,

        "final_outputs":
            (
                {
                    "accepted":
                        len(
                            accepted
                        ),

                    "rejected":
                        len(
                            rejected
                        ),

                    "quarantine":
                        len(
                            ambiguous
                        ),

                    "accepted_original_source":
                        count_by_field(
                            accepted,
                            "original_source",
                        ),

                    "accepted_category":
                        count_by_field(
                            accepted,
                            "hard_benign_category",
                        ),
                }
                if complete
                else None
            ),
    }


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
        "--limit",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--finalize-only",
        action="store_true",
    )

    args = parser.parse_args()

    if (
        args.limit is not None
        and
        args.limit <= 0
    ):
        raise RuntimeError(
            "--limit must be greater than zero"
        )

    config_path = Path(
        args.config
    )

    config = read_yaml(
        config_path
    )

    (
        spec_manifest,
        registry_manifest,
    ) = validate_frozen_inputs(
        config_path,
        config,
    )

    candidate_path = Path(
        config[
            "output"
        ][
            "natural"
        ][
            "candidates"
        ]
    )

    mining_report_path = Path(
        config[
            "output"
        ][
            "reports"
        ][
            "mining"
        ]
    )

    candidates = read_jsonl(
        candidate_path
    )

    mining_report = read_json(
        mining_report_path
    )

    validate_candidates(
        candidates,
        config,
        mining_report,
        candidate_path,
    )

    candidate_index = {
        record[
            "candidate_id"
        ]:
            record
        for record
        in candidates
    }

    annotation_path = (
        candidate_path.parent
        /
        "manual_annotations.jsonl"
    )

    annotations = read_jsonl(
        annotation_path
    )

    annotation_index = (
        validate_existing_annotations(
            annotations,
            candidate_index,
        )
    )

    pending = [
        record
        for record
        in candidates
        if (
            record[
                "candidate_id"
            ]
            not in annotation_index
        )
    ]

    print(
        "\n================================"
    )

    print(
        f"Manual Hard-Benign Review v{REVIEW_VERSION}"
    )

    print(
        "================================"
    )

    print(
        "\nCandidates:",
        len(
            candidates
        ),
    )

    print(
        "Already reviewed:",
        len(
            annotation_index
        ),
    )

    print(
        "Pending:",
        len(
            pending
        ),
    )

    if (
        pending
        and
        not args.finalize_only
    ):
        source_path = Path(
            config[
                "inputs"
            ][
                "injecguard_clean"
            ][
                "path"
            ]
        )

        source_snapshot = (
            spec_manifest[
                "source_snapshots"
            ][
                "injecguard_clean"
            ]
        )

        if (
            sha256_file(
                source_path
            )
            != source_snapshot[
                "sha256"
            ]
        ):
            raise RuntimeError(
                "InjecGuard clean source changed after Step 3E.1 freeze"
            )

        print(
            "\nLoading InjecGuard source..."
        )

        source_records = (
            load_source_records(
                source_path
            )
        )

        definitions = (
            load_category_definitions(
                registry_manifest
            )
        )

        reviewed_now = (
            review_candidates(
                pending,
                source_records,
                annotation_path,
                config,
                spec_manifest,
                registry_manifest,
                definitions,
                args.limit,
            )
        )

        print(
            "\nReviewed in this session:",
            reviewed_now,
        )

        annotations = read_jsonl(
            annotation_path
        )

        annotation_index = (
            validate_existing_annotations(
                annotations,
                candidate_index,
            )
        )

        pending = [
            record
            for record
            in candidates
            if (
                record[
                    "candidate_id"
                ]
                not in annotation_index
            )
        ]

    accepted = None
    rejected = None
    ambiguous = None
    unconfirmed = sum(
        record.get("human_confirmed") is not True
        for record in annotation_index.values()
    )

    if not pending and not unconfirmed:
        (
            accepted,
            rejected,
            ambiguous,
        ) = build_final_views(
            candidates,
            annotation_index,
            config,
        )

    report_path = (
        Path(
            config[
                "output"
            ][
                "root"
            ]
        )
        /
        "manual_review_report.json"
    )

    report = build_report(
        candidates,
        annotation_index,
        accepted,
        rejected,
        ambiguous,
        annotation_path,
        config,
    )

    write_json(
        report_path,
        report,
    )

    print(
        "\n================================"
    )

    print(
        "Review Progress"
    )

    print(
        "================================"
    )

    print(
        "\nReviewed:",
        len(
            annotation_index
        ),
        "/",
        len(
            candidates
        ),
    )

    print(
        "Pending:",
        len(
            pending
        ),
    )
    print("Needs explicit human confirmation:", unconfirmed)

    status_counter = Counter(
        record[
            "annotation_status"
        ]
        for record
        in annotation_index.values()
    )

    print(
        "\nAccepted:",
        status_counter[
            "accepted"
        ],
    )

    print(
        "Rejected:",
        status_counter[
            "rejected"
        ],
    )

    print(
        "Quarantine:",
        status_counter[
            "quarantine"
        ],
    )

    suggestion_counter = Counter(
        record.get(
            "confirmation_mode",
            "unknown",
        )
        for record
        in annotation_index.values()
    )

    print(
        "\nAccepted auto suggestions:",
        suggestion_counter[
            "accepted_auto_suggestion"
        ],
    )

    print(
        "Manual decisions/overrides:",
        suggestion_counter[
            "manual_override_or_selection"
        ],
    )

    if pending or unconfirmed:
        print(
            "\nStatus: INCOMPLETE"
        )

        if pending:
            print("Run the script again to resume pending candidates.")
        if unconfirmed:
            print("Run reconfirm_hard_benign_legacy.py for legacy annotations.")

    else:
        print(
            "\nStatus: PASS"
        )

        print(
            "All candidates human-confirmed."
        )

        print(
            "\nAccepted view:",
            config[
                "output"
            ][
                "natural"
            ][
                "accepted_view"
            ],
        )

        print(
            "Rejected:",
            config[
                "output"
            ][
                "natural"
            ][
                "rejected"
            ],
        )

        print(
            "Quarantine:",
            config[
                "output"
            ][
                "natural"
            ][
                "ambiguous"
            ],
        )

    print(
        "\nAnnotation log:",
        annotation_path,
    )

    print(
        "Review report:",
        report_path,
    )


if __name__ == "__main__":
    main()
