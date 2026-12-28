import json
from pathlib import Path
import tempfile
import unittest

from scripts.defense import migrate_hard_benign_annotations as migration
from scripts.defense import review_injecguard_hard_benign_candidates as review


class MigrationTests(unittest.TestCase):
    def setUp(self):
        self.old = [dict(candidate_id=f"old_{i}", source_sample_id=f"source_{i}",
                         source_text_sha256=f"hash_{i}", selection_rank=i+1,
                         source_record_number=i+10, annotation_status="accepted",
                         hard_benign=True, human_confirmed=i % 2 == 0,
                         annotation_reason="manual", note="Keep this.")
                    for i in range(36)]
        self.new = [dict(row, candidate_id=f"new_{i}", selection_rank=100-i,
                         source_record_number=200+i) for i, row in enumerate(self.old[:9])]

    def test_decisions_preserved_and_complete_accounting(self):
        kept, dropped = migration.migrate(self.old, self.new)
        self.assertEqual((len(kept), len(dropped)), (9, 27))
        for row in kept:
            i = int(row["source_sample_id"].split("_")[1])
            self.assertEqual(row["original_candidate_id"], f"old_{i}")
            self.assertEqual(row["candidate_id"], f"new_{i}")
            self.assertEqual(row["selection_rank"], 100-i)
            self.assertEqual(row["source_record_number"], 200+i)
            for field in ("annotation_status", "hard_benign", "human_confirmed",
                          "annotation_reason", "note"):
                self.assertEqual(row[field], self.old[i][field])
        self.assertTrue(all(r["drop_reason"] == "not_in_new_candidate_pool" for r in dropped))

    def test_changed_text_is_dropped_and_duplicates_fail(self):
        self.new[0]["source_text_sha256"] = "changed"
        _, dropped = migration.migrate(self.old, self.new)
        self.assertEqual(next(r for r in dropped if r["candidate_id"] == "old_0")["drop_reason"],
                         "source_text_sha256_mismatch")
        for old, new in ((self.old[:-1], self.new),
                         (self.old[:-1] + [self.old[0]], self.new),
                         (self.old, self.new + [self.new[1]])):
            with self.assertRaises(ValueError):
                migration.migrate(old, new)

    def test_repeat_is_byte_identical_and_conflicts_are_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old_path, candidates = root / "old.jsonl", root / "candidates.jsonl"
            old_path.write_bytes(migration.encoded(self.old))
            candidates.write_bytes(migration.encoded(self.new))
            output = root / "output"
            output.mkdir()
            (output / "manual_annotations.jsonl").write_bytes(old_path.read_bytes())
            report = migration.run(old_path, candidates, output)
            before = {p.name: p.read_bytes() for p in output.iterdir()}
            migration.run(old_path, candidates, output)
            self.assertEqual(before, {p.name: p.read_bytes() for p in output.iterdir()})
            self.assertEqual(report["retained_records"] + report["dropped_records"], 36)
            for name, digest in report["outputs"].items():
                self.assertEqual(migration.sha(output / name), digest)
            path = output / "manual_annotations.jsonl"
            path.write_text("New review", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                migration.run(old_path, candidates, output)
            self.assertEqual(path.read_text(), "New review")

    def test_missing_locator_fails(self):
        for field in ("source_sample_id", "source_text_sha256"):
            for value in (None, ""):
                broken = [dict(self.old[0], **{field: value})] + self.old[1:]
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    migration.migrate(broken, self.new)

    def test_same_text_under_another_source_id_is_not_matched(self):
        self.new[0]["source_sample_id"] = "source_other"
        kept, dropped = migration.migrate(self.old, self.new)
        self.assertEqual((len(kept), len(dropped)), (8, 28))
        self.assertIn("old_0", {r["candidate_id"] for r in dropped})

    def test_missing_confirmation_is_not_invented(self):
        del self.old[1]["human_confirmed"]
        kept, _ = migration.migrate(self.old, self.new)
        row = next(r for r in kept if r["source_sample_id"] == "source_1")
        self.assertNotIn("human_confirmed", row)

    def test_review_tool_accepts_migrated_but_not_old_annotations(self):
        for row in self.old:
            row["hard_benign_category"] = "quoted_instruction"
        kept, _ = migration.migrate(self.old, self.new)
        index = {r["candidate_id"]: r for r in self.new}
        self.assertEqual(set(review.validate_existing_annotations(kept, index)), set(index))
        with self.assertRaisesRegex(RuntimeError, "unknown candidate"):
            review.validate_existing_annotations(self.old, index)

    def test_input_file_is_never_an_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            old_path, candidates = root / "manual_annotations.jsonl", root / "candidates.jsonl"
            old_path.write_bytes(migration.encoded(self.old))
            candidates.write_bytes(migration.encoded(self.new))
            with self.assertRaisesRegex(ValueError, "separate input file"):
                migration.run(old_path, candidates, root)
            self.assertEqual(old_path.read_bytes(), migration.encoded(self.old))
