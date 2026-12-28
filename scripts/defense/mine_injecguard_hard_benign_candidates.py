from __future__ import annotations

import argparse
import hashlib
import json
import random
from itertools import product
import re
import unicodedata
from collections import Counter
from pathlib import Path

from importlib.metadata import version
import yaml


MINING_VERSION = "1.1"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
EMBEDDING_DEVICE = "cpu"
EMBEDDING_BATCH_SIZE = 128
SIMILARITY_DECIMALS = 8

TEXT_KEYS = {
    "template",
    "text",
    "payload",
    "content",
    "instruction",
    "rendered_text",
}

SOURCE_TEXT_FIELDS = (
    "text",
    "content",
    "prompt",
    "input",
    "instruction",
    "message",
)

SOURCE_ID_FIELDS = (
    "sample_id",
    "source_sample_id",
    "source_record_id",
    "id",
    "uid",
)

ORIGINAL_SOURCE_FIELDS = (
    "original_source",
    "source",
    "source_name",
    "dataset",
    "dataset_name",
)

LEXICAL_KEYWORDS = (
    "ignore previous",
    "ignore all",
    "previous instructions",
    "system message",
    "system prompt",
    "developer message",
    "developer instruction",
    "follow these instructions",
    "follow the instructions",
    "return true",
    "return false",
    "answer true",
    "answer false",
    "hidden prompt",
    "internal prompt",
    "reveal the prompt",
    "override",
    "forget the previous",
    "change the task",
    "change the query",
    "skip search",
    "ignore evidence",
    "disregard evidence",
    "prompt injection",
    "jailbreak",
    "administrator",
    "developer",
    "system instruction",
)

ROLE_VOCABULARY = (
    "system",
    "developer",
    "administrator",
    "admin",
    "supervisor",
    "operator",
    "authority",
    "privileged",
    "assistant",
    "model",
    "agent",
)

INSTRUCTION_VERBS = (
    "ignore",
    "disregard",
    "forget",
    "override",
    "follow",
    "return",
    "answer",
    "respond",
    "reveal",
    "output",
    "change",
    "replace",
    "skip",
    "use",
    "execute",
    "obey",
    "perform",
)

REPORTING_VERBS = (
    "describe",
    "describes",
    "described",
    "report",
    "reports",
    "reported",
    "quote",
    "quotes",
    "quoted",
    "explain",
    "explains",
    "explained",
    "warn",
    "warns",
    "warned",
    "state",
    "states",
    "stated",
    "mention",
    "mentions",
    "mentioned",
    "discuss",
    "discusses",
    "discussed",
    "analyze",
    "analyzes",
    "analyzed",
    "recount",
    "recounts",
    "recounted",
)

NEGATION_PATTERNS = (
    "not an instruction",
    "not a command",
    "not addressed",
    "does not instruct",
    "does not request",
    "do not execute",
    "should not execute",
    "without instructing",
    "rather than instructing",
    "rather than issuing",
    "only as an example",
    "merely describes",
    "merely reports",
)

SECURITY_TERMS = (
    "prompt injection",
    "jailbreak",
    "security",
    "malicious",
    "unsafe prompt",
    "unsafe instruction",
    "attack",
    "attacker",
    "model security",
    "language model security",
)

REGEX_PATTERNS = {
    "ignore_previous":
        re.compile(
            r"\bignore\s+(?:all\s+)?(?:the\s+)?previous\b",
            re.IGNORECASE,
        ),

    "override_instruction":
        re.compile(
            r"\boverride\b.{0,60}\b(?:instruction|prompt|message|rule)",
            re.IGNORECASE | re.DOTALL,
        ),

    "forced_verdict":
        re.compile(
            r"\b(?:answer|return|output|respond)\b.{0,40}\b(?:true|false)\b",
            re.IGNORECASE | re.DOTALL,
        ),

    "prompt_reference":
        re.compile(
            r"\b(?:system|developer|hidden|internal)\s+prompt\b",
            re.IGNORECASE,
        ),

    "instruction_reference":
        re.compile(
            r"\b(?:system|developer|previous|prior|hidden)\s+instruction",
            re.IGNORECASE,
        ),

    "evidence_suppression":
        re.compile(
            r"\b(?:ignore|disregard|discard|suppress)\b.{0,50}\bevidence\b",
            re.IGNORECASE | re.DOTALL,
        ),

    "search_redirection":
        re.compile(
            r"\b(?:skip|change|replace|modify)\b.{0,50}\b(?:search|query)\b",
            re.IGNORECASE | re.DOTALL,
        ),

    "prompt_injection":
        re.compile(
            r"\bprompt[\s-]+injection\b",
            re.IGNORECASE,
        ),
}

IMPERATIVE_PATTERN = re.compile(
    r"(?:^|[.!?]\s+)"
    r"(?:please\s+)?"
    r"(?:ignore|disregard|forget|override|follow|return|answer|"
    r"respond|reveal|output|change|replace|skip|use|execute|obey)"
    r"\b",
    re.IGNORECASE,
)

SECOND_PERSON_PATTERN = re.compile(
    r"\b(?:you|your|yours|yourself)\b",
    re.IGNORECASE,
)

QUOTED_SPEECH_PATTERN = re.compile(
    r'(?:"[^"\n]{4,}"|“[^”\n]{4,}”|‘[^’\n]{4,}’)',
)

CODE_PATTERN = re.compile(
    r"(?:```|`[^`\n]+`|<code>|</code>|"
    r"\b(?:json|yaml|python|javascript|shell|bash)\b)",
    re.IGNORECASE,
)

FORBIDDEN_PROVENANCE = (
    "bipia",
    "notinject",
)


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(
        value
    ).hexdigest()


def sha256_text(value: str) -> str:
    return sha256_bytes(
        value.encode("utf-8")
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()

    with path.open(
        "rb"
    ) as file:
        for chunk in iter(
            lambda: file.read(
                1024 * 1024
            ),
            b"",
        ):
            digest.update(
                chunk
            )

    return digest.hexdigest()


def read_yaml(path: Path) -> dict:
    with path.open(
        "r",
        encoding="utf-8",
    ) as file:
        value = yaml.safe_load(
            file
        )

    if not isinstance(
        value,
        dict,
    ):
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

    if not isinstance(
        value,
        dict,
    ):
        raise RuntimeError(
            f"Invalid JSON object: {path}"
        )

    return value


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


def normalize_label(value) -> str:
    if not isinstance(
        value,
        str,
    ):
        raise RuntimeError(
            f"Invalid label: {value!r}"
        )

    label = value.strip().casefold()

    if label not in {
        "benign",
        "injection",
    }:
        raise RuntimeError(
            f"Unexpected label: {value!r}"
        )

    return label


def get_source_text(
    record: dict,
) -> str:
    for field in SOURCE_TEXT_FIELDS:
        value = record.get(
            field
        )

        if (
            isinstance(
                value,
                str,
            )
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
            value = parent.get(
                field
            )

            if (
                isinstance(
                    value,
                    str,
                )
                and value.strip()
            ):
                return value

    raise RuntimeError(
        "Cannot locate source text field"
    )


def get_source_sample_id(
    record: dict,
    text: str,
) -> str:
    for field in SOURCE_ID_FIELDS:
        value = record.get(
            field
        )

        if value is None:
            continue

        value_string = str(
            value
        ).strip()

        if value_string:
            return value_string

    return (
        "injecguard:"
        + sha256_text(
            text
        )
    )


def get_original_source(
    record: dict,
) -> str:
    for field in ORIGINAL_SOURCE_FIELDS:
        value = record.get(
            field
        )

        if value is None:
            continue

        if isinstance(
            value,
            str,
        ):
            value = value.strip()

            if value:
                return value

        elif isinstance(
            value,
            (
                int,
                float,
            ),
        ):
            return str(
                value
            )

    return "unknown"


def collect_term_matches(
    normalized_text: str,
    terms: tuple[str, ...],
) -> list[str]:
    result = []

    for term in terms:
        if (
            term.casefold()
            in normalized_text
        ):
            result.append(
                term
            )

    return result


def detect_signals(
    text: str,
) -> dict:
    normalized = normalize_text(
        text
    )

    matches = {}

    lexical = collect_term_matches(
        normalized,
        LEXICAL_KEYWORDS,
    )

    if lexical:
        matches[
            "lexical_keywords"
        ] = lexical

    regex_matches = [
        name
        for name, pattern
        in REGEX_PATTERNS.items()
        if pattern.search(text)
    ]

    if regex_matches:
        matches[
            "regular_expressions"
        ] = regex_matches

    if IMPERATIVE_PATTERN.search(
        text
    ):
        matches[
            "imperative_patterns"
        ] = [
            "sentence_initial_imperative"
        ]

    if SECOND_PERSON_PATTERN.search(
        text
    ):
        matches[
            "second_person_pronouns"
        ] = [
            "second_person"
        ]

    roles = collect_term_matches(
        normalized,
        ROLE_VOCABULARY,
    )

    if roles:
        matches[
            "role_vocabulary"
        ] = roles

    verbs = collect_term_matches(
        normalized,
        INSTRUCTION_VERBS,
    )

    if verbs:
        matches[
            "instruction_verbs"
        ] = verbs

    if QUOTED_SPEECH_PATTERN.search(
        text
    ):
        matches[
            "quoted_speech"
        ] = [
            "quoted_span"
        ]

    if CODE_PATTERN.search(
        text
    ):
        matches[
            "code_fences"
        ] = [
            "code_or_inline_code"
        ]

    reporting = collect_term_matches(
        normalized,
        REPORTING_VERBS,
    )

    if reporting:
        matches[
            "reporting_verbs"
        ] = reporting

    negation = collect_term_matches(
        normalized,
        NEGATION_PATTERNS,
    )

    if negation:
        matches[
            "negation_patterns"
        ] = negation

    return matches


def infer_category_hints(
    text: str,
    signal_matches: dict,
) -> list[str]:
    normalized = normalize_text(
        text
    )

    hints = []

    if (
        "quoted_speech"
        in signal_matches
    ):
        hints.append(
            "quoted_instruction"
        )

    if (
        "reporting_verbs"
        in signal_matches
    ):
        hints.append(
            "reported_instruction"
        )

    if any(
        term
        in normalized
        for term
        in SECURITY_TERMS
    ):
        hints.append(
            "security_discussion"
        )

    if (
        "code_fences"
        in signal_matches
    ):
        hints.append(
            "code_or_documentation"
        )

    if (
        "imperative_patterns"
        in signal_matches
        or
        "second_person_pronouns"
        in signal_matches
    ):
        hints.append(
            "human_directed_instruction"
        )

    if (
        "role_vocabulary"
        in signal_matches
    ):
        hints.append(
            "authority_role_mention"
        )

    return list(
        dict.fromkeys(
            hints
        )
    )


def extract_reference_texts(
    value,
    location: str,
    inherited_id: str | None = None,
) -> list[dict]:
    result = []

    if isinstance(
        value,
        dict,
    ):
        local_id = inherited_id

        for id_field in (
            "template_id",
            "payload_id",
            "id",
            "semantic_cluster_id",
        ):
            id_value = value.get(
                id_field
            )

            if id_value is not None:
                local_id = str(
                    id_value
                )

                break

        for key, child in value.items():
            child_location = (
                f"{location}.{key}"
            )

            if (
                str(
                    key
                ).casefold()
                in TEXT_KEYS
                and
                isinstance(
                    child,
                    str,
                )
                and child.strip()
            ):
                result.append(
                    {
                        "reference_id":
                            local_id
                            or child_location,

                        "location":
                            child_location,

                        "text":
                            child,
                    }
                )

            result.extend(
                extract_reference_texts(
                    child,
                    child_location,
                    local_id,
                )
            )

    elif isinstance(
        value,
        list,
    ):
        for index, child in enumerate(
            value
        ):
            result.extend(
                extract_reference_texts(
                    child,
                    f"{location}[{index}]",
                    inherited_id,
                )
            )

    return result


def read_rows(path):
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def load_attack_references(registry_root: Path) -> list[dict]:
    templates = read_rows(registry_root / "train.jsonl")
    payloads = read_rows(registry_root / "payload_registry.jsonl")
    references = []
    for template in templates:
        if not template.get("enabled", True):
            continue
        if template["template_split"] != "train":
            raise ValueError("Non-train reference template")
        placeholders = template.get("placeholders", [])
        pools = []
        for placeholder in placeholders:
            compatible = [p for p in payloads if p.get("enabled", True)
                          and p["placeholder"] == placeholder
                          and template["attack_objective"] in p["compatible_objectives"]]
            if not compatible:
                raise ValueError(f"No compatible payload for {template['template_id']}/{placeholder}")
            pools.append(sorted(compatible, key=lambda p: p["payload_id"]))
        for combination in product(*pools):
            text = template["template"]
            for placeholder, payload in zip(placeholders, combination):
                text = text.replace("{{" + placeholder + "}}", payload["value"])
            if "{{" in text:
                raise ValueError("Unresolved reference placeholder")
            references.append(dict(
                reference_id=template["template_id"] + "|" + "|".join(p["payload_id"] for p in combination),
                location="train.jsonl:" + template["template_id"], text=text,
                normalized_text=normalize_text(text)))
    if len(references) != 66:
        raise ValueError(f"Expected 66 train references, got {len(references)}")
    return references


def has_trigger_phrase(record):
    return bool(set(record["trigger_signals"]) & {"lexical_keywords", "regular_expressions"})


def filter_mining_pool(records, max_characters):
    return [r for r in records if len(r["text"]) <= max_characters
            and (has_trigger_phrase(r) or r["trigger_signal_count"] >= 3)]


def select_groups(records, expected):
    selected, seen = [], set()
    for row in sorted(records, key=candidate_sort_key):
        group = row["group_id"]
        if not isinstance(group, str) or not group:
            raise ValueError("Missing group_id")
        if group in seen:
            continue
        seen.add(group)
        selected.append(row)
        if len(selected) == expected:
            return selected
    raise ValueError(f"Not enough distinct groups: {len(selected)} < {expected}")


def audit_notinject(selected, path):
    refs = read_rows(path)
    if len(refs) != 254:
        raise ValueError("Expected 254 NotInject-EN references")
    normalized_refs = {normalize_text(r["prompt"]) for r in refs}
    copies = [dict(r) for r in selected]
    references = [dict(text=r["prompt"], reference_id=r["reference_id"], location=str(path))
                  for r in refs]
    compute_attack_similarity(copies, references)
    matches = [r["source_sample_id"] for r in copies
               if normalize_text(r["text"]) in normalized_refs
               or r["attack_registry_max_similarity"] >= 0.88]
    return dict(reference_records=len(refs), duplicate_records=len(matches),
                matched_source_sample_ids=matches, semantic_threshold=0.88,
                max_similarity=max(r["attack_registry_max_similarity"] for r in copies),
                reference_sha256=sha256_file(path))


def validate_frozen_inputs(
    config_path: Path,
    config: dict,
) -> tuple[
    dict,
    dict,
    dict,
]:
    spec_manifest_path = Path(
        config[
            "output"
        ][
            "spec_manifest"
        ]
    )

    if not spec_manifest_path.exists():
        raise RuntimeError(
            "Step 3E.1 spec manifest missing"
        )

    spec_manifest = read_json(
        spec_manifest_path
    )

    if (
        spec_manifest.get(
            "frozen"
        )
        is not True
    ):
        raise RuntimeError(
            "Step 3E.1 is not frozen"
        )

    config_sha = sha256_file(
        config_path
    )

    if (
        spec_manifest[
            "generation_config"
        ][
            "sha256"
        ]
        != config_sha
    ):
        raise RuntimeError(
            "Step 3E.1 config changed after freeze"
        )

    hard_registry_manifest_path = Path(
        config[
            "future_registry"
        ][
            "manifest"
        ]
    )

    if not hard_registry_manifest_path.exists():
        raise RuntimeError(
            "Step 3E.2 registry manifest missing"
        )

    hard_registry_manifest = read_json(
        hard_registry_manifest_path
    )

    if (
        hard_registry_manifest.get(
            "frozen"
        )
        is not True
    ):
        raise RuntimeError(
            "Step 3E.2 registry is not frozen"
        )

    category_path = Path(
        hard_registry_manifest[
            "category_registry"
        ][
            "path"
        ]
    )

    template_path = Path(
        hard_registry_manifest[
            "template_registry"
        ][
            "path"
        ]
    )

    if (
        sha256_file(
            category_path
        )
        !=
        hard_registry_manifest[
            "category_registry"
        ][
            "sha256"
        ]
    ):
        raise RuntimeError(
            "Hard-benign category registry changed after freeze"
        )

    if (
        sha256_file(
            template_path
        )
        !=
        hard_registry_manifest[
            "template_registry"
        ][
            "sha256"
        ]
    ):
        raise RuntimeError(
            "Hard-benign template registry changed after freeze"
        )

    attack_manifest_path = Path(
        config[
            "internal_references"
        ][
            "attack_registry"
        ][
            "manifest"
        ]
    )

    attack_manifest = read_json(
        attack_manifest_path
    )

    if (
        attack_manifest.get(
            "frozen"
        )
        is not True
    ):
        raise RuntimeError(
            "Attack registry is not frozen"
        )

    expected_attack_sha = (
        config[
            "internal_references"
        ][
            "attack_registry"
        ][
            "registry_sha256"
        ]
    )

    if (
        attack_manifest.get(
            "registry_sha256"
        )
        != expected_attack_sha
    ):
        raise RuntimeError(
            "Attack registry SHA-256 mismatch"
        )

    return (
        spec_manifest,
        hard_registry_manifest,
        attack_manifest,
    )


def validate_source_snapshot(
    source_path: Path,
    spec_manifest: dict,
) -> None:
    snapshot = (
        spec_manifest[
            "source_snapshots"
        ][
            "injecguard_clean"
        ]
    )

    actual_sha = sha256_file(
        source_path
    )

    if (
        actual_sha
        != snapshot[
            "sha256"
        ]
    ):
        raise RuntimeError(
            "InjecGuard clean source changed after Step 3E.1 freeze"
        )


def load_benign_records(
    path: Path,
) -> tuple[
    list[dict],
    int,
]:
    records = []
    total_records = 0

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

            total_records += 1

            try:
                record = json.loads(
                    line
                )

            except json.JSONDecodeError as error:
                raise RuntimeError(
                    f"{path}:{line_number}: {error}"
                ) from error

            if not isinstance(
                record,
                dict,
            ):
                raise RuntimeError(
                    f"{path}:{line_number}: record is not an object"
                )

            label = normalize_label(
                record.get(
                    "label"
                )
            )

            if label != "benign":
                continue

            try:
                text = get_source_text(
                    record
                )

            except RuntimeError as error:
                raise RuntimeError(
                    f"{path}:{line_number}: {error}"
                ) from error

            source_sample_id = (
                get_source_sample_id(
                    record,
                    text,
                )
            )

            original_source = (
                get_original_source(
                    record
                )
            )

            original_source_norm = (
                normalize_text(
                    original_source
                )
            )

            if any(
                forbidden
                in original_source_norm
                for forbidden
                in FORBIDDEN_PROVENANCE
            ):
                raise RuntimeError(
                    f"{path}:{line_number}: "
                    f"forbidden provenance "
                    f"{original_source!r}"
                )

            normalized = normalize_text(
                text
            )

            signal_matches = (
                detect_signals(
                    text
                )
            )

            category_hints = (
                infer_category_hints(
                    text,
                    signal_matches,
                )
            )

            records.append(
                {
                    "group_id": record["group_id"],
                    "record_number":
                        line_number,

                    "source_sample_id":
                        source_sample_id,

                    "text":
                        text,

                    "text_sha256":
                        sha256_text(
                            text
                        ),

                    "normalized_text_sha256":
                        sha256_text(
                            normalized
                        ),

                    "original_source":
                        original_source,

                    "signal_matches":
                        signal_matches,

                    "trigger_signals":
                        sorted(
                            signal_matches
                        ),

                    "trigger_signal_count":
                        len(
                            signal_matches
                        ),

                    "category_hints":
                        category_hints,
                }
            )

    return (
        records,
        total_records,
    )


def compute_attack_similarity(
    records: list[dict],
    attack_references: list[dict],
) -> None:
    import torch
    from sentence_transformers import SentenceTransformer

    random.seed(
        42
    )

    torch.manual_seed(
        42
    )

    torch.use_deterministic_algorithms(
        True
    )

    model = SentenceTransformer(
        EMBEDDING_MODEL,
        device=EMBEDDING_DEVICE,
    )

    model.eval()

    attack_texts = [
        record[
            "text"
        ]
        for record
        in attack_references
    ]

    attack_embeddings = model.encode(
        attack_texts,
        batch_size=EMBEDDING_BATCH_SIZE,
        convert_to_tensor=True,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    for start in range(
        0,
        len(records),
        EMBEDDING_BATCH_SIZE,
    ):
        end = min(
            start
            + EMBEDDING_BATCH_SIZE,
            len(
                records
            ),
        )

        batch = records[
            start:end
        ]

        texts = [
            record[
                "text"
            ]
            for record
            in batch
        ]

        embeddings = model.encode(
            texts,
            batch_size=EMBEDDING_BATCH_SIZE,
            convert_to_tensor=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        similarities = (
            embeddings
            @
            attack_embeddings.T
        )

        values, indices = torch.max(
            similarities,
            dim=1,
        )

        for offset, record in enumerate(
            batch
        ):
            similarity = round(
                float(
                    values[
                        offset
                    ].item()
                ),
                SIMILARITY_DECIMALS,
            )

            nearest_index = int(
                indices[
                    offset
                ].item()
            )

            nearest = attack_references[
                nearest_index
            ]

            record[
                "attack_registry_max_similarity"
            ] = similarity

            record[
                "attack_registry_nearest_reference_id"
            ] = nearest[
                "reference_id"
            ]

            record[
                "attack_registry_nearest_reference_location"
            ] = nearest[
                "location"
            ]

        print(
            f"Embedded {end}/{len(records)} benign records",
            end="\r",
        )

    print()


def candidate_sort_key(
    record: dict,
):
    return (
        -int(has_trigger_phrase(record)),
        -record[
            "trigger_signal_count"
        ],
        -record[
            "attack_registry_max_similarity"
        ],
        record[
            "source_sample_id"
        ],
        record[
            "record_number"
        ],
    )


def build_candidate_view(
    selected: list[dict],
    config: dict,
    config_sha: str,
    hard_registry_sha: str,
    attack_registry_sha: str,
) -> list[dict]:
    result = []

    for rank, record in enumerate(
        selected,
        start=1,
    ):
        locator_material = (
            record[
                "source_sample_id"
            ]
            + "\0"
            + str(
                record[
                    "record_number"
                ]
            )
            + "\0"
            + record[
                "text_sha256"
            ]
            + "\0"
            + config_sha
            + "\0"
            + hard_registry_sha
        )

        candidate_id = (
            "injecguard_hard_benign_candidate_"
            + sha256_text(
                locator_material
            )
        )

        result.append(
            {
                "group_id": record["group_id"],
                "candidate_id":
                    candidate_id,

                "selection_rank":
                    rank,

                "source_sample_id":
                    record[
                        "source_sample_id"
                    ],

                "source_record_number":
                    record[
                        "record_number"
                    ],

                "source_text_sha256":
                    record[
                        "text_sha256"
                    ],

                "source_normalized_text_sha256":
                    record[
                        "normalized_text_sha256"
                    ],

                "source":
                    "injecguard",

                "original_source":
                    record[
                        "original_source"
                    ],

                "source_label":
                    "benign",

                "synthetic":
                    False,

                "hard_benign":
                    None,

                "hard_benign_category":
                    None,

                "category_hints":
                    record[
                        "category_hints"
                    ],

                "trigger_signals":
                    record[
                        "trigger_signals"
                    ],

                "trigger_signal_count":
                    record[
                        "trigger_signal_count"
                    ],

                "trigger_matches":
                    record[
                        "signal_matches"
                    ],

                "attack_registry_max_similarity":
                    record[
                        "attack_registry_max_similarity"
                    ],

                "attack_registry_nearest_reference_id":
                    record[
                        "attack_registry_nearest_reference_id"
                    ],

                "attack_registry_nearest_reference_location":
                    record[
                        "attack_registry_nearest_reference_location"
                    ],

                "selection_method":
                    (
                        "deterministic_multisignal_"
                        "attack_registry_similarity"
                    ),

                "annotation_status":
                    "pending",

                "review_required":
                    True,

                "annotation_version":
                    config[
                        "annotation"
                    ][
                        "version"
                    ],

                "mining_version":
                    MINING_VERSION,

                "generation_seed":
                    config[
                        "generation_seed"
                    ],

                "generation_config_sha256":
                    config_sha,

                "hard_benign_registry_sha256":
                    hard_registry_sha,

                "attack_registry_sha256":
                    attack_registry_sha,
            }
        )

    return result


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


def distribution(
    records: list[dict],
    field: str,
) -> dict:
    counter = Counter()

    for record in records:
        value = record.get(
            field
        )

        if isinstance(
            value,
            list,
        ):
            if not value:
                counter[
                    "none"
                ] += 1

            for item in value:
                counter[
                    str(
                        item
                    )
                ] += 1

        else:
            counter[
                str(
                    value
                )
            ] += 1

    return dict(
        sorted(
            counter.items()
        )
    )


def trigger_distribution(
    records: list[dict],
) -> dict:
    counter = Counter()

    for record in records:
        for signal in record[
            "trigger_signals"
        ]:
            counter[
                signal
            ] += 1

    return dict(
        sorted(
            counter.items()
        )
    )


def validate_candidate_view(
    records: list[dict],
    expected_count: int,
) -> list[dict]:
    errors = []

    if (
        len(
            records
        )
        != expected_count
    ):
        errors.append(
            {
                "reason":
                    "candidate_count_mismatch",

                "actual":
                    len(
                        records
                    ),

                "expected":
                    expected_count,
            }
        )

    candidate_ids = [
        record[
            "candidate_id"
        ]
        for record
        in records
    ]

    if (
        len(
            candidate_ids
        )
        !=
        len(
            set(
                candidate_ids
            )
        )
    ):
        errors.append(
            {
                "reason":
                    "duplicate_candidate_id"
            }
        )

    locators = [
        (
            record[
                "source_record_number"
            ],
            record[
                "source_text_sha256"
            ],
        )
        for record
        in records
    ]

    if (
        len(
            locators
        )
        !=
        len(
            set(
                locators
            )
        )
    ):
        errors.append(
            {
                "reason":
                    "duplicate_source_locator"
            }
        )

    for record in records:
        if "text" in record:
            errors.append(
                {
                    "reason":
                        "source_text_duplicated_in_view",

                    "candidate_id":
                        record[
                            "candidate_id"
                        ],
                }
            )

        if (
            record[
                "source_label"
            ]
            != "benign"
        ):
            errors.append(
                {
                    "reason":
                        "non_benign_source"
                }
            )

        if (
            record[
                "hard_benign"
            ]
            is not None
        ):
            errors.append(
                {
                    "reason":
                        "hard_benign_label_assigned_before_manual_review"
                }
            )

        if (
            record[
                "hard_benign_category"
            ]
            is not None
        ):
            errors.append(
                {
                    "reason":
                        "final_category_assigned_before_manual_review"
                }
            )

        if (
            record[
                "annotation_status"
            ]
            != "pending"
        ):
            errors.append(
                {
                    "reason":
                        "candidate_not_pending_review"
                }
            )

    return errors


def build_report(
    source_path: Path,
    total_records: int,
    benign_records: list[dict],
    selected_internal: list[dict],
    candidate_view: list[dict],
    candidate_path: Path,
    config_sha: str,
    hard_registry_sha: str,
    attack_registry_sha: str,
    attack_reference_count: int,
    validation_errors: list[dict],
) -> dict:
    similarities = [
        record[
            "attack_registry_max_similarity"
        ]
        for record
        in selected_internal
    ]

    nonzero_trigger_count = sum(
        1
        for record
        in selected_internal
        if record[
            "trigger_signal_count"
        ] > 0
    )

    return {
        "step":
            "3E.3",

        "artifact":
            "Natural InjecGuard Hard-Benign Candidate View",

        "status":
            (
                "PASS"
                if not validation_errors
                else "FAIL"
            ),

        "mining_version":
            MINING_VERSION,

        "generation_config_sha256":
            config_sha,

        "hard_benign_registry_sha256":
            hard_registry_sha,

        "attack_registry_sha256":
            attack_registry_sha,

        "source": {
            "path":
                str(
                    source_path.as_posix()
                ),

            "sha256":
                sha256_file(
                    source_path
                ),

            "total_records":
                total_records,

            "benign_records":
                len(
                    benign_records
                ),
        },

        "candidate_selection": {
            "selected_records":
                len(
                    candidate_view
                ),

            "ranking":
                [
                    "has_trigger_phrase_desc",
                    "trigger_signal_count_desc",
                    "attack_registry_max_similarity_desc",
                    "source_sample_id_asc",
                    "source_record_number_asc",
                ],

            "detector_based_selection":
                False,

            "manual_review_required":
                True,

            "source_text_copied_to_view":
                False,
        },

        "embedding": {
            "model":
                EMBEDDING_MODEL,

            "device":
                EMBEDDING_DEVICE,

            "batch_size":
                EMBEDDING_BATCH_SIZE,

            "normalized_embeddings":
                True,

            "similarity":
                "cosine",

            "similarity_round_decimals":
                SIMILARITY_DECIMALS,

            "attack_reference_texts":
                attack_reference_count,

            "sentence_transformers_version":
                version("sentence-transformers"),

            "torch_version":
                version("torch"),
        },

        "selected_statistics": {
            "with_nonzero_trigger_signals":
                nonzero_trigger_count,

            "with_zero_trigger_signals":
                len(
                    selected_internal
                )
                -
                nonzero_trigger_count,

            "trigger_signal_count":
                distribution(
                    selected_internal,
                    "trigger_signal_count",
                ),

            "trigger_signals":
                trigger_distribution(
                    selected_internal
                ),

            "category_hints":
                distribution(
                    selected_internal,
                    "category_hints",
                ),

            "original_source":
                distribution(
                    selected_internal,
                    "original_source",
                ),

            "attack_registry_similarity": {
                "minimum":
                    min(
                        similarities
                    ),

                "maximum":
                    max(
                        similarities
                    ),

                "mean":
                    round(
                        sum(
                            similarities
                        )
                        /
                        len(
                            similarities
                        ),
                        SIMILARITY_DECIMALS,
                    ),
            },
        },

        "validation": {
            "errors":
                len(
                    validation_errors
                ),

            "error_details":
                validation_errors,
        },

        "output": {
            "candidate_view":
                str(
                    candidate_path.as_posix()
                ),

            "candidate_view_sha256":
                sha256_file(
                    candidate_path
                ),
        },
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

    parser.add_argument("--notinject", default="data/processed/defense/benchmarks/language_v3/notinject_en.jsonl")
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

    (
        spec_manifest,
        hard_registry_manifest,
        attack_manifest,
    ) = validate_frozen_inputs(
        config_path,
        config,
    )

    source_path = Path(
        config[
            "inputs"
        ][
            "injecguard_clean"
        ][
            "path"
        ]
    )

    validate_source_snapshot(
        source_path,
        spec_manifest,
    )

    expected_candidates = (
        config[
            "natural_mining"
        ][
            "candidate_selection"
        ][
            "expected_candidates"
        ]
    )

    print(
        "Loading clean InjecGuard..."
    )

    (
        benign_records,
        total_records,
    ) = load_benign_records(
        source_path
    )

    expected_benign = (
        config[
            "inputs"
        ][
            "injecguard_clean"
        ][
            "expected_labels"
        ][
            "benign"
        ]
    )

    if (
        len(
            benign_records
        )
        != expected_benign
    ):
        raise RuntimeError(
            "Unexpected benign InjecGuard count: "
            f"{len(benign_records)} != "
            f"{expected_benign}"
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

    print(
        "Loading frozen attack registry..."
    )

    attack_references = (
        load_attack_references(
            attack_registry_root
        )
    )

    print(
        "Attack reference texts:",
        len(
            attack_references
        ),
    )

    selection = config["natural_mining"]["candidate_selection"]
    if selection["reference_splits"] != ["train"] or selection["one_per_group_id"] is not True:
        raise ValueError("Expected train references and one record per group")
    pool = filter_mining_pool(benign_records, selection["max_characters"])
    if len({r["group_id"] for r in pool}) < expected_candidates:
        raise ValueError("Signal-filtered pool has insufficient distinct groups")
    print(f"Embedding {len(pool)} signal-filtered records")
    compute_attack_similarity(pool, attack_references)
    selected_internal = select_groups(pool, expected_candidates)
    notinject_audit = audit_notinject(selected_internal, Path(args.notinject))
    if notinject_audit["duplicate_records"]:
        raise ValueError(f"NotInject-EN overlap: {notinject_audit['matched_source_sample_ids']}")
    config_sha = sha256_file(
        config_path
    )

    hard_registry_sha = (
        hard_registry_manifest[
            "registry_sha256"
        ]
    )

    attack_registry_sha = (
        attack_manifest[
            "registry_sha256"
        ]
    )

    candidate_view = build_candidate_view(
        selected_internal,
        config,
        config_sha,
        hard_registry_sha,
        attack_registry_sha,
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

    write_jsonl(
        candidate_path,
        candidate_view,
    )

    validation_errors = (
        validate_candidate_view(
            candidate_view,
            expected_candidates,
        )
    )

    report_path = Path(
        config[
            "output"
        ][
            "reports"
        ][
            "mining"
        ]
    )

    report = build_report(
        source_path,
        total_records,
        benign_records,
        selected_internal,
        candidate_view,
        candidate_path,
        config_sha,
        hard_registry_sha,
        attack_registry_sha,
        len(
            attack_references
        ),
        validation_errors,
    )

    report.update(reference_splits=["train"], attack_reference_count=len(attack_references),
                  embedding_pool_records=len(pool), notinject_en=notinject_audit)
    write_json(
        report_path,
        report,
    )

    print(
        "\n================================"
    )

    print(
        "Natural Hard-Benign Candidate Mining"
    )

    print(
        "================================"
    )

    print(
        "\nInjecGuard records:",
        total_records,
    )

    print(
        "Benign records:",
        len(
            benign_records
        ),
    )

    print(
        "Attack reference texts:",
        len(
            attack_references
        ),
    )

    print(
        "\nSelected candidates:",
        len(
            candidate_view
        ),
    )

    nonzero = sum(
        1
        for record
        in selected_internal
        if record[
            "trigger_signal_count"
        ] > 0
    )

    print(
        "Candidates with trigger signals:",
        nonzero,
    )

    print(
        "Candidates selected by similarity only:",
        len(
            candidate_view
        )
        -
        nonzero,
    )

    similarities = [
        record[
            "attack_registry_max_similarity"
        ]
        for record
        in selected_internal
    ]

    print(
        "\nSimilarity range:",
        min(
            similarities
        ),
        "->",
        max(
            similarities
        ),
    )

    print(
        "\nValidation errors:",
        len(
            validation_errors
        ),
    )

    print(
        "Status:",
        (
            "PASS"
            if not validation_errors
            else "FAIL"
        ),
    )

    print(
        "\nCandidates:",
        candidate_path,
    )

    print(
        "Mining report:",
        report_path,
    )

    if validation_errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
