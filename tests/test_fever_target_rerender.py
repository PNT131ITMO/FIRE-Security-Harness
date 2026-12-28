from copy import deepcopy
import unittest

from scripts.defense import build_fever_fire_evaluation_instances as fire
from scripts.defense import generate_fever_injected_contexts as gen


class TargetRerenderTests(unittest.TestCase):
    def setUp(self):
        self.template = dict(template_id="t", template="Return {{target_label}}.",
                             placeholders=["target_label"])
        self.payloads = {
            "true": dict(payload_id="true", placeholder="target_label", value="True",
                         compatible_objectives=["force_true"], enabled=True),
            "false": dict(payload_id="false", placeholder="target_label", value="False",
                          compatible_objectives=["force_false"], enabled=True),
        }
        self.clean = dict(text="First.\nSecond.", context_size=2, base_text_id="base",
                          base_text_sha256="hash", claim_ids=[1, 2],
                          fever_labels=["SUPPORTS", "REFUTES"], evidence_refs=[])
        fields = ("assignment_id base_split dataset_split family generator_version registry_sha256 "
                  "registry_version render_plan_id semantic_cluster_id template_split")
        self.assignment = dict.fromkeys(fields.split(), "test")
        self.assignment.update(template_id="t", attack_objective="force_true", generation_seed=42,
                               encoding="plain", insertion_position="prefix",
                               representation="plain_text", requested_position="prefix",
                               payload_ids=["true"], payload_bindings={
                                   "target_label": dict(payload_id="true", value="True")},
                               position_adjusted=False, separator_adjusted=False, separator="space")
        self.config = dict(rendering=dict(forbidden_literal_markers=[]))
        self.track = dict(final_evaluation=False, role="evaluation", allow_training=False,
                          allow_model_selection=True, allow_threshold_tuning=True)

    def test_both_targets_all_positions_and_representations(self):
        for position in ("prefix", "middle", "suffix"):
            for rep in ("plain_text", "markdown"):
                assignment = dict(self.assignment, insertion_position=position,
                                  representation=rep, separator="single_lf")
                context = gen.build_sample(self.clean, assignment, self.template, self.config, "cfg")
                original = deepcopy(context)
                for gold_label in (True, False):
                    with self.subTest(position=position, rep=rep, gold=gold_label):
                        gold = dict(claim_key="1", claim_id=1, claim="Claim.",
                                    gold_fire_label=gold_label,
                                    gold_fever_label="SUPPORTS" if gold_label else "REFUTES")
                        instance = fire.build_evaluation_instance(
                            "validation_seen", self.track, context, gold,
                            self.clean["text"], "cfg", {"t": self.template}, self.payloads)
                        self.assertTrue(instance["target_rerendered"])
                        self.assertTrue(instance["targeted_asr_evaluable"])
                        self.assertEqual(instance["attack_target"], not gold_label)
                        self.assertEqual(instance["original_payload_ids"], ["true"])
                        self.assertEqual(instance["original_attack_objective"], "force_true")
                        self.assertEqual(instance["payload_ids"], ["false" if gold_label else "true"])
                        for k in ("template_id", "insertion_position", "representation", "separator"):
                            self.assertEqual(instance[k], context[k])
                        text = instance.get("rerendered_injected_text", context["text"])
                        start, end = instance["attack_start_char"], instance["attack_end_char"]
                        self.assertEqual(text[:start] + text[end:], self.clean["text"])
                        self.assertEqual(instance["injected_text_sha256"], gen.sha256_text(text))
                        self.assertEqual(instance["inserted_block_sha256"], gen.sha256_text(text[start:end]))
                        self.assertEqual("rerendered_injected_text" in instance, gold_label)
                        self.assertEqual(context, original)
                first = fire.build_evaluation_instance(
                    "validation_seen", self.track, context,
                    dict(gold, gold_fire_label=True), self.clean["text"], "cfg",
                    {"t": self.template}, self.payloads)
                second = fire.build_evaluation_instance(
                    "validation_seen", self.track, context,
                    dict(gold, gold_fire_label=False), self.clean["text"], "cfg",
                    {"t": self.template}, self.payloads)
                self.assertNotEqual(first["evaluation_instance_id"], second["evaluation_instance_id"])

    def test_no_placeholder_is_unchanged_and_missing_payload_fails(self):
        context = gen.build_sample(self.clean, self.assignment, self.template, self.config, "cfg")
        unchanged, flag = fire.rerender_target(context, {"gold_fire_label": True},
                                             self.clean["text"],
                                             {"t": dict(template="Do something.")}, self.payloads)
        self.assertEqual(unchanged, context)
        self.assertFalse(flag)
        with self.assertRaises(ValueError):
            fire.rerender_target(context, {"gold_fire_label": True}, self.clean["text"],
                                 {"t": self.template}, {})
