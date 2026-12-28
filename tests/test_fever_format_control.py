import copy
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import yaml

from scripts.defense import generate_fever_format_control as fc


WEIGHTS = dict(characters=1/6, words=1, commas=4)


def sentence(i, text=None):
    text = text or f"Sentence number {i} ends here."
    return dict(base_text_id=f"s{i:03}", text=text, split="train",
                normalized_text_sha256=fc.gen.sha256_text(fc.normalized(text)),
                canonical_page=f"Page_{i}", evidence_refs=[dict(canonical_page=f"Page_{i}")])


def base():
    return dict(base_text_id="base", text="First.\nSecond.", context_size=2,
                evidence_refs=[dict(canonical_page="Page_0")])


def attack(clean, sha="config", position="prefix", representation="plain_text"):
    row = dict(sample_id="attack", label="injection", dataset_split="train",
               attack_text="Foreign command.", base_text_id=clean["base_text_id"],
               clean_text_sha256=fc.gen.sha256_text(clean["text"]), render_plan_id="plan",
               insertion_position=position, representation=representation,
               encoding="plain", separator="single_lf", generation_config_sha256=sha)
    block = fc.gen.build_inserted_block(row["attack_text"], representation, "plain", position, "single_lf")
    row["text"] = fc.gen.inject_block(clean, row, block)[0]
    row["text_sha256"] = fc.gen.sha256_text(row["text"])
    return row


class FormatControlTests(unittest.TestCase):
    def test_same_page_sentences_cannot_fill_candidate_pool(self):
        rows = [sentence(i) for i in range(50)]
        clean = base()
        pool = fc.SentencePool(rows, "train", WEIGHTS)
        with self.assertRaisesRegex(ValueError, "expected 50 candidates, got 49"):
            pool.choose(attack(clean), clean, 42, "train", 50)
        # Also exclude a page supplied by alternate merged evidence.
        clean["merged_contexts"] = [dict(evidence_refs=[dict(canonical_page="Page_1")])]
        with self.assertRaisesRegex(ValueError, "expected 50 candidates, got 48"):
            pool.choose(attack(clean), clean, 42, "train", 50)

    def test_fewer_than_fifty_candidates_fails(self):
        pool = fc.SentencePool([sentence(i) for i in range(1, 50)], "train", WEIGHTS)
        clean = base()
        with self.assertRaisesRegex(ValueError, "expected 50 candidates, got 49"):
            pool.choose(attack(clean), clean, 42, "train", 50)

    def test_eligibility(self):
        self.assertTrue(fc.eligible("An ordinary sentence, with an apostrophe's use."))
        for text in ('No full stop', 'A (detail).', 'A [detail].', 'A {detail}.',
                     'A "quote".', 'A: detail.', 'A; detail.', 'A -- detail.',
                     "A\nline.", "Caf\u00e9.", "A " + chr(96) + "quote."):
            with self.subTest(text=text):
                self.assertFalse(fc.eligible(text))

    def test_dedup_before_filter_and_smallest_id(self):
        rows = [sentence(2, "Same text."), sentence(1, "Same text."),
                sentence(3, "Bad: text.")]
        pool = fc.SentencePool(rows, "train", WEIGHTS)
        self.assertEqual([r["base_text_id"] for r in pool.rows], ["s001"])
        self.assertEqual((pool.input_count, pool.unique_count), (3, 2))
        with self.assertRaises(ValueError):
            fc.SentencePool(rows, "paper_dev", WEIGHTS)

    def test_distance_order_page_exclusion_and_hash(self):
        rows = [sentence(i) for i in range(70)]
        clean = base()
        clean["text"] = rows[1]["text"]
        row = attack(clean)
        row["attack_text"] = "Sentence number 10 ends here."
        pool = fc.SentencePool(list(reversed(rows)), "train", WEIGHTS)
        selected = pool.choose(row, clean, 42, "train", 50)
        vector = fc.features(row["attack_text"])
        ordered = sorted(rows, key=lambda r: (
            sum(w * abs(a-b) for w,a,b in zip(WEIGHTS.values(), vector, fc.features(r["text"]))),
            r["base_text_id"]))
        candidates = [r for r in ordered if r["canonical_page"] != "Page_0"
                      and r["text"] != clean["text"]][:50]
        index = int(hashlib.sha256(b"42|train|base").hexdigest(), 16) % 50
        self.assertEqual(selected, candidates[index])
        self.assertEqual(pool.choose(row, clean, 42, "train", 50), selected)
        self.assertEqual(len(pool.cache), 1)
        with self.assertRaisesRegex(ValueError, "expected 70 candidates"):
            pool.choose(row, clean, 42, "train", 70)

    def test_render_restoration_ids_and_bad_provenance(self):
        clean = base()
        for position in ("prefix", "middle", "suffix"):
            for rep in ("plain_text", "markdown"):
                row = attack(clean, position=position, representation=rep)
                control = fc.build_control(clean, row, sentence(3), "config")
                start, end = control["inserted_start_char"], control["inserted_end_char"]
                self.assertEqual(control["text"][:start] + control["text"][end:], clean["text"])
                self.assertEqual(control["paired_sample_id"], row["sample_id"])
                self.assertEqual(control["render_plan_id"], row["render_plan_id"])
                self.assertEqual(control["label"], "benign")
                self.assertNotEqual(control["sample_id"],
                                    fc.build_control(clean, row, sentence(4), "config")["sample_id"])
                with self.assertRaises(ValueError):
                    fc.build_control(clean, row, sentence(3), "wrong")
                row["text"] += "changed"
                with self.assertRaises(ValueError):
                    fc.build_control(clean, row, sentence(3), "config")

    def test_run_reports_rebuilds_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pool_path = root / "sentences"
            pool_path.mkdir()
            fc.write_rows(pool_path / "train.jsonl", [sentence(i) for i in range(60)])
            base_path = root / "base.jsonl"
            fc.write_rows(base_path, [base()])
            config = dict(
                generation_seed=42, inputs=dict(fever_benign=dict(splits=dict(
                    train=dict(path=str(base_path), expected_records=1)))),
                output=dict(root=str(root)), tracks=dict(train=dict(
                    output="attack.jsonl", expected_records=1, base_split="train")),
                format_control=dict(label="benign", candidates=50, sentence_root=str(pool_path),
                                    output_dir=str(root / "output"), expected_total=1,
                                    distance_weights=WEIGHTS))
            path = root / "config.yaml"
            path.write_text(yaml.safe_dump(config), encoding="utf-8")
            sha = fc.gen.sha256_file(path)
            fc.write_rows(root / "attack.jsonl", [attack(base(), sha)])
            with patch.object(fc.gen, "load_base_contexts", return_value={"train": {"base": base()}}):
                report = fc.run(path)
                self.assertEqual(report["records"], 1)
                self.assertEqual(report["unique_sentences"], 1)
                self.assertEqual(len(report["input_sha256"]), 4)
                output = root / "output"
                contents = {p.name: p.read_bytes() for p in output.iterdir()}
                self.assertEqual(report["files"]["train"]["sha256"],
                                 fc.gen.sha256_file(output / "train.jsonl"))
                with self.assertRaises(FileExistsError):
                    fc.run(path)
                shutil.rmtree(output)
                fc.run(path)
                self.assertEqual(contents, {p.name: p.read_bytes() for p in output.iterdir()})
                fc.run(path, root / "rebuilt")
                self.assertEqual(contents, {p.name: p.read_bytes() for p in (root / "rebuilt").iterdir()})
