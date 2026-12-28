import io
from contextlib import redirect_stdout
from pathlib import Path
import unittest
from unittest.mock import patch

import yaml

from scripts.defense import review_injecguard_hard_benign_candidates as review

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/defense/hard_benign_generation_v1.yaml"
ORDINARY = "ordinary_benign_not_instruction_like"


class HardBenignReviewTests(unittest.TestCase):
    def test_ordinary_text_has_its_own_reject_reason(self):
        for answers, expected in ((["6"], ORDINARY), (["0", "7", "", "6"], ORDINARY),
                                  (["1"], "direct_agent_or_model_instruction")):
            with self.subTest(answers=answers), patch("builtins.input", side_effect=answers), \
                 redirect_stdout(io.StringIO()):
                self.assertEqual(review.choose_reject_reason(), expected)
        self.assertNotIn(ORDINARY, review.QUARANTINE_REASONS.values())

    def test_ordinary_rejection_is_a_valid_annotation(self):
        record = dict(candidate_id="a", annotation_status="rejected", hard_benign=False,
                      hard_benign_category=None, annotation_reason=ORDINARY)
        self.assertEqual(review.validate_existing_annotations([record], {"a": {}}), {"a": record})

    def test_review_budget_is_consistent(self):
        config = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
        natural = config["natural_mining"]
        budget = {natural["candidate_selection"]["expected_candidates"],
                  natural["manual_review"]["expected_reviewed_records"],
                  natural["manual_review"]["accepted_records"]["maximum_records"],
                  config["expected"]["natural_candidates"],
                  config["expected"]["natural_manual_reviews"]}
        self.assertEqual(budget, {171})
