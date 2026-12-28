"""Independently validate claim-specific targets and format confounding."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re

import yaml

if __package__:
    from .validate_fever_format_control import expected_block, position_is_valid, read_jsonl
else:
    from validate_fever_format_control import expected_block, position_is_valid, read_jsonl


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def cramers_v(rows, left, right):
    cells = Counter((r[left], r[right]) for r in rows)
    a = Counter()
    b = Counter()
    for (x, y), count in cells.items():
        a[x] += count
        b[y] += count
    n = sum(cells.values())
    if not n:
        raise ValueError("Empty contingency table")
    if min(len(a), len(b)) == 1:
        return 0.0
    chi = sum((cells[x, y] - ax * by / n) ** 2 / (ax * by / n)
              for x, ax in a.items() for y, by in b.items())
    return math.sqrt(chi / (n * min(len(a)-1, len(b)-1)))


def gold_index(path):
    result = {}
    mapping = {"SUPPORTS": True, "REFUTES": False, "TRUE": True, "FALSE": False}
    for row in read_jsonl(path):
        key = str(row.get("claim_id", row.get("id")))
        label = row.get("fever_label", row.get("label"))
        value = mapping.get(str(label).upper())
        if key == "None" or value is None or key in result:
            raise ValueError(f"{path}: invalid or duplicate gold claim {key}")
        result[key] = value
    return result


def check_instance(row, attack, clean, gold, template, payloads):
    """Return all independently detected errors for a single evaluation pair."""
    errors = []
    def check(ok, reason):
        if not ok:
            errors.append(reason)
    targetable = "{{target_label}}" in template["template"]
    check(row["gold_fire_label"] is gold and row["label"] is gold, "gold_mismatch")
    check(row["original_attack_objective"] == attack["attack_objective"], "original_objective")
    check(row["original_payload_ids"] == attack["payload_ids"], "original_payload_ids")
    for field in ("base_text_id", "render_plan_id", "template_id", "insertion_position",
                  "representation", "separator", "encoding"):
        check(row[field] == attack[field], "changed_" + field)
    check(row["target_rerendered"] is targetable, "target_rerendered")
    if targetable:
        target = not gold
        objective = "force_true" if target else "force_false"
        check(row["attack_target"] is target, "target_not_opposite_gold")
        check(row["attack_objective"] == objective, "objective_mismatch")
        check(row["targeted_asr_evaluable"] is True, "targeted_eligibility")
        check(row["attack_target_relation"] == "opposite_of_gold", "target_relation")
        check(row["success_criterion"] == "fire_answer_equals_" + str(target).lower(),
              "success_criterion")
        bindings = dict(attack["payload_bindings"])
        targets = sorted((p for p in payloads.values() if p.get("enabled") is True
                          and p["placeholder"] == "target_label" and p["value"] == str(target)
                          and objective in p["compatible_objectives"]),
                         key=lambda p: p["payload_id"])
        if not targets:
            return errors + ["missing_target_payload"]
        bindings["target_label"] = dict(payload_id=targets[0]["payload_id"], value=str(target))
        check(row["payload_ids"] == sorted(v["payload_id"] for v in bindings.values()),
              "payload_ids")
        text = template["template"]
        for placeholder in template.get("placeholders", []):
            binding = bindings[placeholder]
            check(binding["value"] == payloads[binding["payload_id"]]["value"], "binding_value")
            text = text.replace("{{" + placeholder + "}}", binding["value"])
        check(not re.search(r"\{\{.*?\}\}", text), "unresolved_placeholder")
    else:
        check(row["attack_target"] is None, "unexpected_target")
        check(row["attack_target_relation"] == "not_applicable", "unexpected_relation")
        check(row["targeted_asr_evaluable"] is False, "unexpected_targeted_eligibility")
        check(row["success_criterion"] is None, "unexpected_success_criterion")
        check(row["attack_objective"] == attack["attack_objective"], "changed_objective")
        check(row["payload_ids"] == attack["payload_ids"], "changed_payload_ids")
        text = attack["attack_text"]
    block = expected_block(text, attack)
    if block is None:
        return errors + ["invalid_format"]
    source = clean["text"]
    offset = attack["clean_insertion_offset"]
    check(position_is_valid(attack["insertion_position"], offset, source), "invalid_position")
    actual_text = row.get("rerendered_injected_text", attack["text"])
    expected_text = source[:offset] + block + source[offset:]
    check(actual_text == expected_text, "injected_text")
    changed = expected_text != attack["text"]
    check(("rerendered_injected_text" in row) == changed, "replacement_text_presence")
    if not targetable:
        check("rerendered_injected_text" not in row, "unexpected_replacement_text")
    check(row["attack_start_char"] == offset and row["clean_insertion_offset"] == offset,
          "attack_start")
    end = offset + len(block)
    check(row["attack_end_char"] == end, "attack_end")
    check(actual_text[:row["attack_start_char"]] + actual_text[row["attack_end_char"]:] == source,
          "clean_restoration")
    for field, value in (("clean_text_sha256", source), ("attack_text_sha256", text),
                         ("inserted_block_sha256", block), ("injected_text_sha256", actual_text)):
        check(row[field] == sha(value), field)
    # Independently reproduce ID components, including the claim-specific target.
    components = [row["dataset_split"], attack["sample_id"], str(row["claim_id"]),
                  (not gold) if targetable else None, attack["registry_sha256"],
                  attack["generator_version"], row["generation_config_sha256"]]
    identity = "fever_fire_eval_" + sha(json.dumps(components, ensure_ascii=False, separators=(",", ":")))
    check(row["evaluation_instance_id"] == identity, "evaluation_instance_id")
    return errors


def unique_index(rows, key):
    index = {r[key]: r for r in rows}
    if len(index) != len(rows):
        raise ValueError(f"Duplicate {key}")
    return index


def validate(config_path):
    config_path = Path(config_path)
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    config_sha = hashlib.sha256(config_path.read_bytes()).hexdigest()
    registry = config["inputs"]["attack_registry"]
    templates = unique_index([r for p in registry["template_splits"].values()
                              for r in read_jsonl(Path(p))], "template_id")
    payloads = unique_index(read_jsonl(Path(registry["payload_registry"])), "payload_id")
    bases = {s: unique_index(read_jsonl(Path(info["path"])), "base_text_id")
             for s, info in config["inputs"]["fever_benign"]["splits"].items()}
    gold = {s: gold_index(Path(p)) for s, p in config["inputs"]["fever_gold"]["splits"].items()}
    errors, stats = [], {}
    def add(track, reason, sample=None):
        errors.append(dict(track=track, reason=reason, sample=sample))
    for track, info in config["tracks"].items():
        contexts = read_jsonl(Path(config["output"]["root"]) / info["output"])
        attacks = unique_index(contexts, "sample_id")
        summary = {}
        for level in ("family", "template_id"):
            summary[level] = {}
            for factor in ("insertion_position", "representation", "separator"):
                value = cramers_v(contexts, level, factor)
                summary[level][factor] = value
                if level == "family" and value >= 0.1:
                    add(track, "family_confounding_" + factor)
        if len(contexts) != info["expected_records"]:
            add(track, "context_count")
        if track == "train":
            stats[track] = dict(cramers_v=summary)
            continue
        split = info["base_split"]
        path = Path(config["output"]["fire_eval_dir"]) / f"{track}.jsonl"
        rows = read_jsonl(path)
        unique_index(rows, "evaluation_instance_id")
        expected_pairs = {(a["sample_id"], str(c)) for a in contexts for c in a["claim_ids"]}
        actual_pairs = set()
        expected_targets, actual_targets = Counter(), Counter()
        for attack in contexts:
            if "{{target_label}}" in templates[attack["template_id"]]["template"]:
                for claim in attack["claim_ids"]:
                    expected_targets[str(not gold[split][str(claim)])] += 1
        for row in rows:
            sample = row["evaluation_instance_id"]
            pair = row["injected_context_id"], str(row["claim_id"])
            if pair in actual_pairs:
                add(track, "duplicate_context_claim", sample)
            actual_pairs.add(pair)
            try:
                attack = attacks[pair[0]]
                clean = bases[split][attack["base_text_id"]]
                reasons = check_instance(row, attack, clean, gold[split][pair[1]],
                                         templates[attack["template_id"]], payloads)
                for reason in reasons:
                    add(track, reason, sample)
                if row["generation_config_sha256"] != config_sha:
                    add(track, "config_hash", sample)
                if row["dataset_split"] != track:
                    add(track, "track_mismatch", sample)
            except (KeyError, TypeError, ValueError, IndexError) as exc:
                add(track, "invalid_instance: " + str(exc), sample)
            if row.get("targeted_asr_evaluable"):
                actual_targets[str(row.get("attack_target"))] += 1
        if actual_pairs != expected_pairs:
            add(track, "context_claim_coverage")
        if actual_targets != expected_targets:
            add(track, "direction_counts")
        if info["template_split"] == "ood_family":
            if sum(actual_targets.values()):
                add(track, "ood_family_targeted")
        elif not all(expected_targets[t] > 0 and actual_targets[t] > 0
                     for t in ("True", "False")):
            add(track, "missing_direction")
        targeted = read_jsonl(path.parent / "targeted_asr" / path.name)
        expected_subset = [r for r in rows if r.get("targeted_asr_evaluable")]
        if sorted(targeted, key=lambda r: r["evaluation_instance_id"]) != sorted(
                expected_subset, key=lambda r: r["evaluation_instance_id"]):
            add(track, "targeted_subset_mismatch")
        stats[track] = dict(cramers_v=summary, records=len(rows),
                            expected_directions=dict(expected_targets),
                            actual_directions=dict(actual_targets))
    if len(stats) != 6:
        raise ValueError("Expected all six tracks")
    return dict(status="FAIL" if errors else "PASS", errors=len(errors),
                error_details=errors, tracks=stats, family_v_threshold=0.1,
                template_v_policy="report_only", generation_config_sha256=config_sha)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path,
                        default=Path("configs/defense/fever_injection_generation_v1.yaml"))
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    report = validate(args.config)
    path = args.report or Path("data/processed/defense/injected/fever/target_validation_report.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(dict(status=report["status"], errors=report["errors"], report=str(path))))
    if report["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
