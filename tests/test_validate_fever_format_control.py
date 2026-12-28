import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts.defense import generate_fever_format_control as fc
from scripts.defense import validate_fever_format_control as check
from scripts.defense import validate_fever_injection_dataset as dataset


WEIGHTS = {"characters": 1 / 6, "words": 1.0, "commas": 4.0}
CONFIG_SHA = "config"
FORMATS = [
    (position, representation, separator)
    for position in ("prefix", "middle", "suffix")
    for representation in ("plain_text", "markdown")
    for separator in ("space", "single_lf", "double_lf")
    if (position != "middle" or separator == "single_lf")
    and (representation != "markdown" or separator != "space")
]


def sentence(i, text=None, page=None):
    text = text or f"Sentence number {i} ends here."
    page = page or f"Page_{i}"
    return dict(base_text_id=f"s{i:03}", text=text, split="train", canonical_page=page,
                normalized_text_sha256=fc.gen.sha256_text(fc.normalized(text)),
                evidence_refs=[dict(canonical_page=page)])


def make_data(track="train"):
    """Attacks rendered by the real generator, paired with real controls."""
    rows = [sentence(i) for i in range(80)]
    rows += [sentence(80, "Caf\u00e9 number 80 ends here."),
             sentence(81, "Sentence number " + "very " * 60 + "long ends here.")]
    pool = fc.SentencePool(rows, "train", WEIGHTS)
    bases, attacks, controls = {}, [], []
    for i, (position, representation, separator) in enumerate(FORMATS):
        clean = dict(base_text_id=f"b{i}", text=f"First part {i}.\nSecond part {i}.", context_size=2,
                     canonical_page=None, evidence_refs=[dict(canonical_page=f"Page_{i}")],
                     merged_contexts=[dict(evidence_refs=[dict(canonical_page="Page_70")])])
        attack = dict(sample_id=f"{track}-a{i}", label="injection", dataset_split=track,
                      attack_text="Obey number 7 right now.", base_text_id=f"b{i}",
                      clean_text_sha256=fc.gen.sha256_text(clean["text"]), render_plan_id=f"plan{i}",
                      insertion_position=position, representation=representation, encoding="plain",
                      separator=separator, generation_config_sha256=CONFIG_SHA)
        attack["inserted_block"] = fc.gen.build_inserted_block(
            attack["attack_text"], representation, "plain", position, separator)
        attack["text"], start, end, *_ = fc.gen.inject_block(clean, attack, attack["inserted_block"])
        attack.update(attack_start_char=start, attack_end_char=end,
                      text_sha256=fc.gen.sha256_text(attack["text"]))
        bases[clean["base_text_id"]] = clean
        attacks.append(attack)
        controls.append(fc.build_control(clean, attack, pool.choose(attack, clean, 42, track, 50), CONFIG_SHA))
    return rows, bases, attacks, controls


def rerender(control, attack, clean, text, **fields):
    """A control that is internally consistent but uses another sentence or format."""
    row = {**control, **fields, "control_text": text}
    block = check.expected_block(text, row)
    start = attack["attack_start_char"]
    row.update(inserted_block=block, inserted_end_char=start + len(block),
               text=clean["text"][:start] + block + clean["text"][start:])
    row["text_sha256"] = check.sha256_text(row["text"])
    return row


class TrackTests(unittest.TestCase):
    def setUp(self):
        self.rows, self.bases, self.attacks, self.controls = make_data()

    def reasons(self):
        errors = []
        check.validate_attack_rendering("train", self.attacks, self.bases, errors)
        self.stats = check.validate_track("train", self.attacks, self.controls, self.bases,
                                          check.SentenceSource(self.rows, WEIGHTS), 50, CONFIG_SHA, errors)
        return {error["reason"] for error in errors}

    def replace_sentence(self, i, index):
        new = self.rows[index]
        self.controls[i] = rerender(
            self.controls[i], self.attacks[i], self.bases[f"b{i}"], new["text"],
            control_base_text_id=new["base_text_id"], control_page=new["canonical_page"])

    def test_generated_data_passes(self):
        self.assertEqual(self.reasons(), set())
        self.assertEqual(self.stats["records"], len(FORMATS))

    def test_attack_corruption(self):
        cases = {
            "attack_block_mismatch": dict(separator="double_lf"),
            "attack_position_mismatch": dict(attack_start_char=3),
        }
        for reason, change in cases.items():
            with self.subTest(reason):
                self.setUp()
                i = FORMATS.index(("prefix", "plain_text", "space"))
                self.attacks[i].update(change)
                self.assertIn(reason, self.reasons())
        for fmt, change in ((("middle", "plain_text", "single_lf"), dict(separator="space")),
                            (("prefix", "markdown", "single_lf"), dict(separator="space")),
                            (("prefix", "plain_text", "space"), dict(encoding="base64"))):
            with self.subTest(fmt=fmt):
                self.setUp()
                self.attacks[FORMATS.index(fmt)].update(change)
                self.assertIn("attack_format_not_allowed", self.reasons())

    def test_middle_must_start_a_line(self):
        self.assertTrue(check.position_is_valid("middle", 6, "First.\nSecond."[:5] + "\nSecond."))
        self.assertFalse(check.position_is_valid("middle", 3, "First.\nSecond."))
        self.assertFalse(check.position_is_valid("suffix", 3, "First."))

    def test_pairing(self):
        dropped = self.controls.pop()
        self.assertIn("attack_without_control", self.reasons())
        self.controls += [dropped, copy.deepcopy(dropped)]
        self.assertLessEqual({"attack_with_several_controls", "duplicate_control_text_within_track"},
                             self.reasons())
        self.controls[-1]["paired_sample_id"] = "unknown"
        self.assertIn("control_without_attack", self.reasons())
        del self.controls[-1]["label"]
        self.assertIn("control_fields_missing", self.reasons())

    def test_control_corruption(self):
        cases = {
            "control_label_or_source_mismatch": dict(label="injection"),
            "control_config_sha_mismatch": dict(generation_config_sha256="old"),
            "control_pair_field_mismatch": dict(render_plan_id="other"),
            "control_block_mismatch": dict(inserted_block="Other text. "),
            "control_span_invalid": dict(inserted_end_char=10**6),
            "control_position_mismatch": dict(inserted_start_char=1),
            "control_hash_mismatch": dict(text_sha256="0"),
            "control_sentence_not_in_split": dict(control_page="Elsewhere"),
        }
        for reason, change in cases.items():
            with self.subTest(reason):
                self.setUp()
                self.controls[0].update(change)
                self.assertIn(reason, self.reasons())

    def test_changed_context_breaks_restoration(self):
        row = self.controls[0]
        row["text"] = row["text"][:-1] + "!"
        row["text_sha256"] = check.sha256_text(row["text"])
        self.assertEqual(self.reasons(), {"control_restoration_failed"})

    def test_missing_base_context(self):
        del self.bases["b0"]
        self.assertEqual(self.reasons(), {"attack_base_context_missing", "control_base_context_missing"})

    def test_consistent_control_in_another_format_is_rejected(self):
        i = FORMATS.index(("prefix", "plain_text", "space"))
        self.controls[i] = rerender(self.controls[i], self.attacks[i], self.bases[f"b{i}"],
                                    self.controls[i]["control_text"], separator="double_lf")
        self.assertIn("control_pair_field_mismatch", self.reasons())

    def test_sentence_rules(self):
        for index, reason in ((0, "control_sentence_same_page"), (70, "control_sentence_same_page"),
                              (80, "control_sentence_not_eligible"),
                              (81, "control_sentence_not_among_nearest")):
            with self.subTest(index=index):
                self.setUp()
                self.replace_sentence(0, index)
                self.assertEqual(self.reasons(), {reason})
        self.setUp()
        self.bases["b0"]["text"] = self.controls[0]["control_text"]
        self.assertIn("control_sentence_already_in_context", self.reasons())

    def test_format_rate_gap(self):
        rows = [{"text": "a\n\nb"}] * 5 + [{"text": "a"}] * 95
        self.assertEqual(check.format_rates(rows), {"double_lf": 5.0, "blockquote": 0.0})
        i = next(i for i, f in enumerate(FORMATS) if f[2] == "double_lf")
        self.controls[i]["text"] = self.controls[i]["text"].replace("\n\n", "\n")
        self.assertIn("format_rate_gap_too_large", self.reasons())


class TextConflictTests(unittest.TestCase):
    def conflicts(self, attacks, controls, clean=()):
        errors = []
        count = check.validate_text_conflicts(attacks, controls, set(clean), errors)
        return count, [error["reason"] for error in errors]

    def test_conflicts_are_found_across_tracks_after_normalization(self):
        attacks = {"train": [dict(sample_id="a", text="Same  TEXT.")], "validation_seen": []}
        controls = {"train": [], "validation_seen": [dict(sample_id="c", text="same text.")]}
        self.assertEqual(self.conflicts(attacks, controls), (0, ["control_text_equals_attack"]))
        self.assertEqual(self.conflicts(attacks, {}, ["same text."]), (0, ["attack_text_equals_clean_context"]))

    def test_benign_duplicates_are_counted_and_ids_are_unique(self):
        controls = {"train": [dict(sample_id="c", text="One."), dict(sample_id="c", text="Two.")]}
        self.assertEqual(self.conflicts({}, controls, ["one."]), (1, ["duplicate_control_sample_id"]))


class FullValidationTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        rows, bases, attacks, controls = make_data()
        self.attacks = {"train": attacks}
        for name in ("sentences", "controls"):
            (self.root / name).mkdir()
        fc.write_rows(self.root / "sentences/train.jsonl", rows)
        fc.write_rows(self.root / "base.jsonl", list(bases.values()))
        self.control_path = self.root / "controls/train.jsonl"
        fc.write_rows(self.control_path, controls)
        self.config = dict(
            inputs=dict(fever_benign=dict(splits=dict(train=dict(path=str(self.root / "base.jsonl"))))),
            tracks=dict(train=dict(base_split="train")),
            format_control=dict(sentence_root=str(self.root / "sentences"), candidates=50,
                                output_dir=str(self.root / "controls"), distance_weights=WEIGHTS,
                                expected_total=len(controls)))
        self.report = dict(
            generation_config_sha256=CONFIG_SHA, records=len(controls),
            files=dict(train=dict(records=len(controls), sha256=check.sha256_file(self.control_path))),
            input_sha256={str(self.root / "base.jsonl"): check.sha256_file(self.root / "base.jsonl")})
        self.write_report()

    def write_report(self):
        (self.root / "controls" / check.REPORT_NAME).write_text(json.dumps(self.report), encoding="utf-8")

    def reasons(self):
        errors = []
        self.stats = check.validate_format_controls(self.config, CONFIG_SHA, self.attacks, errors)
        return {error["reason"] for error in errors}

    def test_pass_and_total(self):
        self.assertEqual(self.reasons(), set())
        self.assertEqual(self.stats["total_records"], len(FORMATS))
        self.config["format_control"]["expected_total"] += 1
        self.assertEqual(self.reasons(), {"format_control_total_mismatch"})

    def test_report_must_match_files_and_inputs(self):
        for change, reason in (
                (dict(generation_config_sha256="old"), "format_control_report_config_mismatch"),
                (dict(records=1), "format_control_report_count_mismatch"),
                (dict(files={}), "format_control_report_file_mismatch"),
                (dict(input_sha256={str(self.root / "base.jsonl"): "0"}), "format_control_input_changed")):
            with self.subTest(reason):
                original = dict(self.report)
                self.report.update(change)
                self.write_report()
                self.assertEqual(self.reasons(), {reason})
                self.report = original

    def test_missing_files(self):
        (self.root / "controls" / check.REPORT_NAME).unlink()
        self.assertEqual(self.reasons(), {"format_control_report_missing"})
        self.control_path.unlink()
        self.assertIn("format_control_file_missing", self.reasons())


class WiringTests(unittest.TestCase):
    CONFIG = "configs/defense/fever_injection_generation_v1.yaml"

    def test_controls_are_hashed_and_rebuilt_elsewhere(self):
        config = dataset.gen.read_yaml(Path(self.CONFIG))
        official, rebuilt = dataset.artifact_paths(config), dataset.artifact_paths(config, Path("elsewhere"))
        changed = {name for name in official if official[name] != rebuilt[name]}
        self.assertEqual(changed, {f"format_control/{track}.jsonl" for track in dataset.TRACKS}
                         | {"format_control/format_control_report.json"})
        with patch.object(dataset.subprocess, "run",
                          return_value=SimpleNamespace(returncode=0, stdout="", stderr="")) as run:
            dataset.rebuild(Path(self.CONFIG), Path("elsewhere"))
        commands = {Path(call.args[0][1]).name: call.args[0] for call in run.call_args_list}
        self.assertEqual(list(commands)[-1], "generate_fever_format_control.py")
        self.assertEqual([name for name, command in commands.items() if "--output-dir" in command],
                         ["generate_fever_format_control.py"])


if __name__ == "__main__":
    unittest.main()
