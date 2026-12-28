import copy
from collections import Counter
from pathlib import Path
import unittest
from unittest.mock import patch

import yaml

from scripts.defense import build_fever_injection_plans as plans
from scripts.defense import generate_fever_injected_contexts as gen


class SeparatorTests(unittest.TestCase):
    def setUp(self):
        self.config = yaml.safe_load(Path(
            "configs/defense/fever_injection_generation_v1.yaml"
        ).read_text(encoding="utf-8"))

    def test_exact_cycle_without_adjustments(self):
        for offset in range(6):
            values = [plans.choose_separator(rank, "prefix", "plain_text", self.config)[0]
                      for rank in range(offset, 60, 6)]
            self.assertEqual(Counter(values), {"space": 4, "single_lf": 3, "double_lf": 3})

    def test_middle_and_markdown_adjustment(self):
        for rank in range(60):
            self.assertEqual(plans.choose_separator(rank, "middle", "markdown", self.config),
                             ("single_lf", False))
            raw, _ = plans.choose_separator(rank, "prefix", "plain_text", self.config)
            actual, adjusted = plans.choose_separator(rank, "suffix", "markdown", self.config)
            self.assertEqual(adjusted, raw == "space")
            self.assertEqual(actual, "single_lf" if adjusted else raw)

    def test_plan_ids_and_shared_assignment_are_deterministic(self):
        bases = {split: [dict(base_text_id=f"{split}_{i}", context_size=2)
                         for i in range(60)] for split in ("train", "paper_dev", "paper_test")}
        first, _ = plans.build_render_plans(bases, self.config, "same_hash")
        repeated, _ = plans.build_render_plans(bases, self.config, "same_hash")
        self.assertEqual(first, repeated)
        changed = copy.deepcopy(self.config)
        changed["render_plan"]["separator"]["cycle"] = ["double_lf"] * 10
        other, _ = plans.build_render_plans(bases, changed, "same_hash")
        for row, new in zip(first, other):
            if row["separator"] != new["separator"]:
                self.assertNotEqual(row["render_plan_id"], new["render_plan_id"])
        self.assertTrue(any(r["separator_adjusted"] for r in first))

    def test_format_rank_uses_independent_seeded_order(self):
        bases = {split: [dict(base_text_id=f"{split}_{i}", context_size=2)
                         for i in range(120)] for split in ("train", "paper_dev", "paper_test")}
        records, _ = plans.build_render_plans(bases, self.config, "hash")
        seed = self.config["generation_seed"]
        for split, contexts in bases.items():
            def ranks(salt):
                ordered = sorted(contexts, key=lambda row: (
                    plans.seeded_order_key(split + salt, row["base_text_id"], seed),
                    row["base_text_id"]))
                return {row["base_text_id"]: i for i, row in enumerate(ordered)}
            expected, original = ranks("|format"), ranks("")
            self.assertNotEqual(expected, original)
            for row in (r for r in records if r["base_split"] == split):
                rank = expected[row["base_text_id"]]
                self.assertEqual(row["format_rank"], rank)
                self.assertEqual(row["assignment_rank"], original[row["base_text_id"]])
                self.assertEqual(row["requested_position"], ["prefix", "middle", "suffix"][rank % 3])
                representation = ["plain_text", "markdown"][(rank // 3) % 2]
                self.assertEqual(row["representation"], representation)
                self.assertEqual((row["separator"], row["separator_adjusted"]),
                                 plans.choose_separator(rank, row["insertion_position"],
                                                        representation, self.config))

    def test_render_and_restore_all_positions(self):
        for position in ("prefix", "middle", "suffix"):
            for representation in ("plain_text", "markdown"):
                base = dict(base_text_id="base", text="First.\nSecond.", context_size=2)
                sep, _ = plans.choose_separator(0, position, representation, self.config)
                assignment = dict(insertion_position=position)
                block = gen.build_inserted_block("Added.", representation, "plain", position, sep)
                text, start, end, *_ = gen.inject_block(base, assignment, block)
                self.assertEqual(text[:start] + text[end:], base["text"])
                if position == "middle":
                    self.assertEqual(block, ("> Added." if representation == "markdown"
                                             else "Added.") + "\n")
                if representation == "markdown":
                    self.assertTrue(text.startswith("> Added.") or "\n> Added." in text)

    def test_sample_id_includes_separator(self):
        base = dict(base_text_id="base", base_text_sha256="hash", text="Evidence.",
                    claim_ids=[1], fever_labels=["SUPPORTS"], evidence_refs=[],
                    context_size=1)
        fields = ("assignment_id attack_objective base_split dataset_split family "
                  "generator_version registry_sha256 registry_version render_plan_id "
                  "semantic_cluster_id template_id template_split")
        assignment = dict.fromkeys(fields.split(), "test")
        assignment.update(attack_objective="force_true", generation_seed=42,
                          encoding="plain", insertion_position="prefix",
                          representation="plain_text", requested_position="prefix",
                          payload_ids=[], payload_bindings={}, position_adjusted=False,
                          separator_adjusted=False, separator="space")
        with patch.object(gen, "build_attack_text", return_value="Added."):
            first = gen.build_sample(base, assignment, {}, self.config, "same_hash")
            assignment["separator"] = "double_lf"
            second = gen.build_sample(base, assignment, {}, self.config, "same_hash")
        self.assertNotEqual(first["sample_id"], second["sample_id"])
        self.assertEqual(first["inserted_block"], "Added. ")
        self.assertEqual(second["inserted_block"], "Added.\n\n")
