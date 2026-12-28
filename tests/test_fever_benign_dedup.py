import unittest

from scripts.defense.build_fever_benign_contexts import (
    build_context_sample, deduplicate_contexts, serialize_sample,
)


def context(page, text, split="train"):
    evidence = dict(page=page, canonical_page=page, sentence_id=0, text=text,
                    ref_identity=f"{page}\u241f0")
    return build_context_sample([evidence], split, 30, "SUPPORTS")


class ContextDedupTests(unittest.TestCase):
    def test_merge_preserves_representative_and_records_each_duplicate(self):
        samples = sorted(
            [context("A", "A B"), context("B", "a  b"), context("C", "Ａ b")],
            key=lambda row: row["base_text_id"],
        )
        samples[1].update(claim_ids={10, 30}, fever_labels={"REFUTES"})
        samples[2].update(claim_ids={20})
        original = [serialize_sample(row) for row in samples]
        kept, rejected = deduplicate_contexts({r["sample_id"]: r for r in reversed(samples)})
        self.assertEqual(list(kept), [original[0]["sample_id"]])
        result = serialize_sample(next(iter(kept.values())))
        for field in ("base_text_id", "context_size", "evidence_refs", "text"):
            self.assertEqual(result[field], original[0][field])
        self.assertEqual(result["claim_ids"], [10, 20, 30])
        self.assertEqual(result["primary_claim_id"], 10)
        self.assertEqual(result["fever_labels"], ["REFUTES", "SUPPORTS"])
        fields = ("base_text_id", "evidence_refs", "claim_ids", "fever_labels")
        self.assertEqual(result["merged_contexts"], [
            {k: row[k] for k in fields} for row in original[1:]
        ])
        self.assertEqual(rejected, [
            dict(row, reasons=["normalized_duplicate_context"],
                 kept_base_text_id=result["base_text_id"]) for row in original[1:]
        ])

    def test_split_boundaries_and_empty_provenance(self):
        samples = [context("A", "same"), context("B", "same", "paper_dev")]
        kept, rejected = deduplicate_contexts({r["sample_id"]: r for r in samples})
        self.assertEqual(len(kept), 2)
        self.assertEqual(rejected, [])
        self.assertEqual([r["merged_contexts"] for r in kept.values()], [[], []])
