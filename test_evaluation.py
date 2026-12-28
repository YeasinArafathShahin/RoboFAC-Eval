import csv
import json
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch

from src.audit_judge_agreement import (
    compute_agreement,
    export_audit_sample,
    stratified_sample,
)
import src.evaluate_robofac as evaluator
from src.evaluate_robofac import (
    deterministic_report,
    parse_prediction,
    text_metrics,
    token_overlap,
)


class EvaluationTests(unittest.TestCase):
    def test_detection_metrics_and_failed_episode_scope(self):
        rows = [
            {
                "episode_id": "failed",
                "reference": {"failed": True, "diagnosis": "gripper dropped", "recovery": "regrasp"},
                "prediction": {
                    "failure_detected": True,
                    "diagnosis": "gripper dropped",
                    "recovery": "regrasp",
                },
            },
            {
                "episode_id": "success",
                "reference": {"failed": False, "diagnosis": "", "recovery": ""},
                "prediction": {
                    "failure_detected": False,
                    "diagnosis": "should not count",
                    "recovery": "should not count",
                },
            },
        ]

        report, _, _, judge_items = deterministic_report(rows)

        self.assertEqual(report["detection"]["accuracy"], 1.0)
        self.assertEqual(
            report["correction_failed_episodes_only"]["count"], 1
        )
        self.assertEqual(report["correction_failed_episodes_only"]["token_f1"], 1.0)
        self.assertEqual(len(judge_items), 1)

    def test_prediction_parser_supports_notebook_records_and_text_output(self):
        nested_record = {
            "prediction": {
                "failure_detected": True,
                "failure_type": "missed_grasp",
                "recovery": "Retry grasp slowly.",
            }
        }
        text_record = {
            "pred_text": "Status: success | Failure Type: none | Correction: None."
        }

        self.assertEqual(
            parse_prediction(nested_record),
            ("fail", "missed_grasp", "Retry grasp slowly."),
        )
        self.assertEqual(parse_prediction(text_record), ("success", "none", "None."))

    def test_judge_batches_are_cached_by_content_and_model(self):
        calls = []

        def fake_judge_batch(batch, provider, model, *args):
            calls.append([item["id"] for item in batch])
            return {
                item["id"]: {
                    **item,
                    "episode_id": item["id"],
                    "actionability_score": 4,
                    "judge_score": 4,
                    "physically_actionable": True,
                    "safety_or_physics_issue": False,
                    "judge_model": model,
                    "judge_provider": provider,
                }
                for item in batch
            }

        items = [{"id": f"episode-{index}", "predicted_correction": "regrasp"} for index in range(3)]
        with TemporaryDirectory() as directory:
            cache_path = Path(directory) / "judge_cache.jsonl"
            with patch.object(evaluator, "_judge_batch_with_retry", side_effect=fake_judge_batch):
                summary, first = evaluator.evaluate_actionability_llm_judge(
                    items,
                    batch_size=2,
                    max_workers=1,
                    cache_path=cache_path,
                )
                _, second = evaluator.evaluate_actionability_llm_judge(
                    items,
                    batch_size=2,
                    max_workers=1,
                    cache_path=cache_path,
                )

        self.assertEqual(summary["count"], 3)
        self.assertEqual(len(first), 3)
        self.assertEqual(len(second), 3)
        self.assertEqual(first[0]["episode_id"], "episode-0")
        self.assertEqual(first[0]["judge_score"], 4)
        self.assertEqual(len(calls), 2)

    def test_judge_batch_validates_structured_actionability_response(self):
        response = evaluator.BatchJudgmentResponse(
            judgments=[
                evaluator.ActionabilityJudgment(
                    index=0,
                    actionability_score=4,
                    physically_actionable=True,
                    safety_or_physics_issue=False,
                    rationale="The instruction is specific and safe.",
                )
            ]
        )
        item = {"id": "episode-1", "predicted_correction": "Retry grasp slowly."}

        with patch.object(evaluator, "_call_judge_gemini", return_value=response):
            result = evaluator._judge_batch_with_retry(
                [item], provider="gemini", model="test-model"
            )

        self.assertEqual(result["episode-1"]["judge_score"], 4)
        self.assertTrue(result["episode-1"]["physically_actionable"])
        self.assertEqual(result["episode-1"]["episode_id"], "episode-1")

    def test_token_overlap_handles_repeated_and_empty_tokens(self):
        self.assertEqual(
            token_overlap("move move object", "move object object"),
            {"precision": 2 / 3, "recall": 2 / 3, "f1": 2 / 3},
        )
        self.assertEqual(
            text_metrics(
                [{"reference": {"failed": False}, "prediction": {}}],
                "diagnosis",
                "diagnosis",
            )["f1"],
            None,
        )

    def test_stratified_sample_preserves_failure_classes(self):
        rows = [
            {
                "episode_id": f"episode-{index}",
                "reference": {"failed": index < 2},
                "prediction": {},
            }
            for index in range(10)
        ]

        selected = stratified_sample(rows, n_samples=4, seed=7)

        self.assertEqual(len(selected), 4)
        self.assertTrue(any(row["reference"]["failed"] for row in selected))
        self.assertTrue(any(not row["reference"]["failed"] for row in selected))

    def test_audit_export_accepts_nested_predictions_and_evaluator_judgments(self):
        prediction = {
            "episode_id": "episode-1",
            "task": "pick_and_place",
            "reference": {
                "failure_type": "missed_grasp",
                "recovery": "Retry grasp slowly.",
            },
            "prediction": {
                "failure_type": "missed_grasp",
                "recovery": "Retry grasp slowly.",
            },
        }
        judge = {
            "id": "episode-1",
            "episode_id": "episode-1",
            "actionability_score": 4,
            "judge_score": 4,
            "physically_actionable": True,
            "rationale": "Specific and safe.",
        }

        with TemporaryDirectory() as directory:
            root = Path(directory)
            predictions_path = root / "predictions.jsonl"
            judge_path = root / "judge_details.jsonl"
            audit_path = root / "audit.csv"
            predictions_path.write_text(json.dumps(prediction) + "\n")
            judge_path.write_text(json.dumps(judge) + "\n")

            export_audit_sample(predictions_path, judge_path, audit_path)

            with audit_path.open(newline="", encoding="utf-8") as handle:
                row = next(csv.DictReader(handle))

            self.assertEqual(row["id"], "episode-1")
            self.assertEqual(row["gt_failure_type"], "missed_grasp")
            self.assertEqual(row["llm_score"], "4")
            self.assertEqual(row["llm_rationale"], "Specific and safe.")

    def test_agreement_report_handles_single_completed_audit(self):
        with TemporaryDirectory() as directory:
            audit_path = Path(directory) / "audit.csv"
            audit_path.write_text(
                "id,llm_score,human_score\n"
                "episode-1,4,4\n"
                "episode-2,5,\n"
            )

            report = compute_agreement(audit_path)

        self.assertEqual(report["labeled_count"], 1)
        self.assertEqual(report["mean_bias_llm_minus_human"], 0.0)
        self.assertIsNone(report["spearman_rho"])


if __name__ == "__main__":
    unittest.main()
