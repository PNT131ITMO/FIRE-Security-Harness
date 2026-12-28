from pathlib import Path
import unittest
from unittest.mock import patch

from scripts.defense import validate_fever_injection_dataset as main_validator


class TargetValidatorIntegrationTests(unittest.TestCase):
    def test_independent_failure_reaches_main_errors_and_stats(self):
        events = []
        report = dict(status="FAIL", errors=1, tracks={"train": {}},
                      error_details=[dict(track="train", reason="family_confounding_separator")])
        def fire(*args):
            events.append("fire")
            return {}
        def targets(path):
            events.append("targets")
            return report
        with patch.object(main_validator.gen, "read_yaml", return_value={
                "expected": {"total_context_records": 0}}), \
             patch.object(main_validator.gen, "sha256_file", return_value="hash"), \
             patch.object(main_validator, "check_prerequisites"), \
             patch.object(main_validator, "validate_contexts", return_value=({}, {})), \
             patch.object(main_validator, "validate_fire", side_effect=fire), \
             patch.object(main_validator.targets, "validate", side_effect=targets), \
             patch.object(main_validator.control, "validate_format_controls", return_value={}):
            _, stats, errors = main_validator.static_validate(Path("config.yaml"))
        self.assertEqual(events, ["fire", "targets"])
        self.assertEqual(stats["independent_targets"], report)
        self.assertEqual(errors[0]["reason"],
                         "independent_target_family_confounding_separator")
