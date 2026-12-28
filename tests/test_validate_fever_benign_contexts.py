"""Run the real builder on a tiny gold set, then break its output."""

import contextlib
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from scripts.defense import build_fever_benign_contexts as builder
from scripts.defense import validate_fever_benign_contexts as validator


def claim(claim_id, label, *evidence):
    return {
        "claim_id": claim_id,
        "claim": f"claim {claim_id}",
        "label": label,
        "evidence_sets": [
            [
                {"page": page, "sentence_id": number, "text": text}
                for page, number, text in evidence
            ]
        ],
    }


GOLD = {
    "train": [
        claim(1, "SUPPORTS", ("Film_A", 3, "It was preserved in 2016 .")),
        claim(2, "REFUTES", ("Film_B", 7, "It was  preserved in 2016 .")),
        claim(3, "SUPPORTS", ("Film_C", 0, "Film C is a drama .")),
        claim(4, "REFUTES", ("Shared_Page", 1, "Shared fact .")),
    ],
    "paper_dev": [claim(5, "SUPPORTS", ("Dev_Page", 0, "Dev fact ."))],
    "paper_test": [claim(6, "SUPPORTS", ("Shared_Page", 2, "Test fact ."))],
}


def run(module, *args):
    """Call main() and return its exit code."""
    with mock.patch.object(sys, "argv", ["prog", *map(str, args)]):
        with contextlib.redirect_stdout(io.StringIO()):
            try:
                module.main()
            except SystemExit as error:
                return error.code
    return 0


def read(path):
    return [json.loads(line) for line in path.read_text("utf-8").splitlines()]


def write(path, rows):
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )


class ValidateContextsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temporary = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temporary.cleanup)
        cls.root = Path(temporary.name)
        cls.gold = cls.root / "gold"
        cls.gold.mkdir()
        for split, rows in GOLD.items():
            write(cls.gold / f"{split}.jsonl", rows)
        cls.built = cls.root / "built"
        assert run(
            builder, "--input-dir", cls.gold, "--output-dir", cls.built
        ) == 0

    def setUp(self):
        self.data = self.root / self.id().rsplit(".", 1)[-1]
        shutil.copytree(self.built, self.data)
        self.train = self.data / "context_level" / "train.jsonl"
        self.log = self.data / "rejected" / "duplicate_contexts.jsonl"

    def validate(self):
        code = run(
            validator, "--dataset-dir", self.data, "--gold-dir", self.gold
        )
        report = json.loads(
            (self.data / "validation_report.json").read_text("utf-8")
        )
        self.assertEqual(code, 0 if report["status"] == "PASS" else 1)
        return report

    def change_merged(self, change):
        """Edit the record that has a merged context."""
        rows = read(self.train)
        [row] = [row for row in rows if row["merged_contexts"]]
        change(row)
        write(self.train, rows)
        return self.validate()["error_summary"]

    def test_builder_output_passes(self):
        report = self.validate()
        self.assertEqual(report["error_summary"], {})
        self.assertEqual(
            report["normalized_duplicate_contexts"],
            {"train": 0, "paper_dev": 0, "paper_test": 0},
        )
        self.assertEqual(
            report["context_accounting"]["train"],
            {"gold": 4, "kept": 2, "merged": 1, "rejected_for_leakage": 1},
        )
        manifest = json.loads((self.data / "manifest.json").read_text("utf-8"))
        log = manifest["rejection_statistics"]["duplicate_contexts.jsonl"]
        self.assertEqual(log["records"], 1)

    def test_remaining_duplicate_is_reported(self):
        rows = read(self.train)
        [duplicate] = read(self.log)
        del duplicate["reasons"], duplicate["kept_base_text_id"]
        for row in rows:
            if row["merged_contexts"]:
                row["merged_contexts"] = []
                own = GOLD["train"][0 if row["evidence_refs"][0]["page"] == "Film_A" else 1]
                row["claim_ids"] = [own["claim_id"]]
                row["primary_claim_id"] = own["claim_id"]
                row["fever_labels"] = [own["label"]]
        write(self.train, rows + [duplicate])
        write(self.log, [])
        # Every other rule holds, so only the duplicate check can fail.
        self.assertEqual(
            self.validate()["error_summary"],
            {"normalized_duplicate_contexts": 1},
        )

    def test_missing_claim_or_label_is_reported(self):
        def drop_claim(row):
            row["claim_ids"] = row["claim_ids"][:1]

        def drop_label(row):
            row["fever_labels"] = row["fever_labels"][:1]

        self.assertEqual(
            self.change_merged(drop_claim), {"claim_provenance_mismatch": 1}
        )
        shutil.copy(self.built / "context_level" / "train.jsonl", self.train)
        self.assertEqual(
            self.change_merged(drop_label),
            {"fever_label_provenance_mismatch": 1},
        )

    def test_silently_dropped_duplicate_is_reported(self):
        def forget(row):
            [merged] = row["merged_contexts"]
            row["merged_contexts"] = []
            row["claim_ids"] = [
                c for c in row["claim_ids"] if c not in merged["claim_ids"]
            ]
            row["primary_claim_id"] = row["claim_ids"][0]
            row["fever_labels"] = [
                x for x in row["fever_labels"]
                if x not in merged["fever_labels"]
            ]

        write(self.log, [])
        self.assertEqual(
            self.change_merged(forget), {"gold_context_unaccounted": 1}
        )

    def test_altered_merged_context_is_reported(self):
        def set_field(name, value):
            return lambda row: row["merged_contexts"][0].update({name: value})

        def set_ref(name, value):
            return lambda row: row["merged_contexts"][0]["evidence_refs"][
                0
            ].update({name: value})

        other = {"page": "Film_C", "canonical_page": "Film_C", "sentence_id": 0}
        cases = {
            "merged_context_claims_mismatch": set_field("claim_ids", [99]),
            "merged_context_labels_mismatch": set_field("fever_labels", []),
            "merged_context_base_text_id_mismatch": set_field(
                "base_text_id", "fever:context:ffff"
            ),
            "merged_context_text_mismatch": set_field("evidence_refs", [other]),
            "merged_context_not_found_in_gold_source": set_ref(
                "sentence_id", 99
            ),
            "merged_context_page_mismatch": set_ref("page", "Film_C"),
            "invalid_merged_context_ref": set_field("evidence_refs", [{}]),
            "merged_context_fields_mismatch": set_field("note", "extra"),
            "merged_context_order_mismatch": lambda row: row[
                "merged_contexts"
            ].append(row["merged_contexts"][0]),
            "merged_contexts_missing": lambda row: row.pop("merged_contexts"),
        }
        for reason, change in cases.items():
            with self.subTest(reason):
                shutil.copy(
                    self.built / "context_level" / "train.jsonl", self.train
                )
                self.assertIn(reason, self.change_merged(change))

    def test_duplicate_log_must_match(self):
        rows = read(self.log)
        rows[0]["kept_base_text_id"] = "fever:context:other"
        write(self.log, rows)
        self.assertEqual(
            self.validate()["error_summary"],
            {"duplicate_context_log_mismatch": 1},
        )
        self.log.unlink()
        self.assertIn(
            "duplicate_contexts_log_missing", self.validate()["error_summary"]
        )

    def test_leakage_check_covers_merged_pages(self):
        ref = {"page": "P", "canonical_page": "P", "sentence_id": 0}
        empty = {split: [] for split in validator.SPLITS}
        datasets = {
            "sentence": empty,
            "context": {
                **empty,
                "train": [
                    {
                        "evidence_refs": [{**ref, "canonical_page": "Q"}],
                        "merged_contexts": [{"evidence_refs": [ref]}],
                    }
                ],
                "paper_test": [{"evidence_refs": [ref]}],
            },
        }
        source = {
            split: {"refs": {("P", 0): "text"}} for split in validator.SPLITS
        }
        leakage = validator.collect_cross_split(datasets, source)
        self.assertEqual(leakage["page_overlap"], 1)
        self.assertEqual(leakage["evidence_ref_overlap"], 1)
        self.assertEqual(leakage["normalized_text_overlap"], 1)


if __name__ == "__main__":
    unittest.main()
