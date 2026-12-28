import unittest

from src.audit_judge_agreement import stratified_sample
from src.evaluate_robofac import deterministic_report, text_metrics, token_overlap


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

        report = deterministic_report(rows)

        self.assertEqual(report["failure_detection"]["accuracy"], 1.0)
        self.assertEqual(
            report["actionable_recovery_overlap"]["n_failed_episodes"], 1
        )
        self.assertEqual(report["actionable_recovery_overlap"]["f1"], 1.0)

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


if __name__ == "__main__":
    unittest.main()
