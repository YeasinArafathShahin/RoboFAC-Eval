import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import cohen_kappa_score


def parse_args():
    parser = argparse.ArgumentParser(
        description="Export human audits and measure agreement with LLM judgments."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    sample = commands.add_parser("sample", help="Export a stratified audit CSV.")
    sample.add_argument("--predictions", required=True, type=Path)
    sample.add_argument("--judge-details", required=True, type=Path)
    sample.add_argument(
        "--out-csv",
        default=Path("eval_outputs/human_audit_sample.csv"),
        type=Path,
    )
    sample.add_argument("--n-samples", type=int, default=50)
    sample.add_argument("--seed", type=int, default=42)

    score = commands.add_parser("score", help="Compute human/judge agreement.")
    score.add_argument("--audit-csv", required=True, type=Path)
    score.add_argument("--threshold", type=int, default=4)
    score.add_argument("--output", type=Path)
    return parser.parse_args()


def load_jsonl(path):
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from error
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_number}: expected a JSON object")
            rows.append(row)
    return rows


def row_id(row):
    return str(row.get("id", row.get("episode_id", "")))


def stratified_sample(rows, n_samples, seed):
    if n_samples < 1:
        raise ValueError("--n-samples must be positive")
    if not rows:
        return []

    groups = {}
    for row in rows:
        if "actionability_score" in row or "judge_score" in row:
            group = int(row.get("actionability_score", row.get("judge_score")))
        else:
            reference = row.get("reference")
            if not isinstance(reference, dict):
                raise ValueError("Prediction rows require a reference object")
            group = bool(reference.get("failed"))
        groups.setdefault(group, []).append(row)

    rng = np.random.default_rng(seed)
    target = min(n_samples, len(rows))
    quotas = {
        group: target * len(group_rows) // len(rows)
        for group, group_rows in groups.items()
    }
    remaining = target - sum(quotas.values())
    priority = sorted(
        groups,
        key=lambda group: (
            target * len(groups[group]) % len(rows),
            len(groups[group]),
        ),
        reverse=True,
    )
    for group in priority:
        if remaining and quotas[group] < len(groups[group]):
            quotas[group] += 1
            remaining -= 1

    selected = []
    for group, group_rows in groups.items():
        indices = rng.choice(len(group_rows), size=quotas[group], replace=False)
        selected.extend(group_rows[int(index)] for index in indices)
    rng.shuffle(selected)
    return selected


def _episode_context(row):
    reference = row.get("reference", {})
    prediction = row.get("prediction", {})
    if not isinstance(reference, dict):
        reference = {}
    if not isinstance(prediction, dict):
        prediction = {}
    return {
        "task": row.get("task", ""),
        "gt_failure_type": reference.get(
            "failure_type", row.get("failure_type", "")
        ),
        "pred_failure_type": prediction.get(
            "failure_type", row.get("pred_failure_type", "")
        ),
        "reference_correction": reference.get(
            "recovery", reference.get("correction", row.get("correction", ""))
        ),
        "predicted_correction": prediction.get(
            "recovery",
            prediction.get(
                "correction",
                row.get("pred_correction", row.get("pred_text", "")),
            ),
        ),
    }


def export_audit_sample(
    predictions_path,
    judge_details_path,
    out_csv,
    n_samples=50,
    seed=42,
):
    predictions = {}
    for index, row in enumerate(load_jsonl(predictions_path)):
        episode_id = row_id(row) or f"row_{index}"
        if episode_id in predictions:
            raise ValueError(f"Duplicate prediction for episode {episode_id}")
        predictions[episode_id] = row

    judges = load_jsonl(judge_details_path)
    if not judges:
        raise ValueError(f"{judge_details_path}: no judge records found")
    seen_judge_ids = set()
    for row in judges:
        episode_id = row_id(row)
        if not episode_id:
            raise ValueError(f"{judge_details_path}: judge record is missing an ID")
        if episode_id in seen_judge_ids:
            raise ValueError(f"Duplicate judge result for episode {episode_id}")
        seen_judge_ids.add(episode_id)
        if episode_id not in predictions:
            raise ValueError(f"No prediction record for judged episode {episode_id}")
        score = row.get("actionability_score", row.get("judge_score"))
        if not isinstance(score, (int, float)) or not 1 <= score <= 5:
            raise ValueError(f"Judge score for episode {episode_id} must be 1..5")

    selected = stratified_sample(judges, n_samples, seed)
    fields = [
        "id",
        "task",
        "gt_failure_type",
        "pred_failure_type",
        "reference_correction",
        "predicted_correction",
        "llm_score",
        "llm_physically_actionable",
        "llm_rationale",
        "human_score",
        "human_notes",
    ]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for judge_row in selected:
            episode_id = row_id(judge_row)
            prediction = predictions[episode_id]
            context = _episode_context(prediction)
            writer.writerow(
                {
                    "id": episode_id,
                    **context,
                    "llm_score": judge_row.get(
                        "actionability_score", judge_row.get("judge_score")
                    ),
                    "llm_physically_actionable": judge_row.get(
                        "physically_actionable", ""
                    ),
                    "llm_rationale": judge_row.get(
                        "rationale", judge_row.get("judge_reason", "")
                    ),
                    "human_score": "",
                    "human_notes": "",
                }
            )
    print(f"Exported {len(selected)} rows -> {out_csv}")


def _parse_score(value, label, row_number):
    try:
        numeric = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label} on CSV row {row_number} must be a score from 1 to 5") from error
    if not numeric.is_integer() or not 1 <= numeric <= 5:
        raise ValueError(f"{label} on CSV row {row_number} must be an integer from 1 to 5")
    return int(numeric)


def _finite_or_none(value):
    return float(value) if value is not None and math.isfinite(float(value)) else None


def compute_agreement(audit_csv, threshold=4):
    if not 1 <= threshold <= 5:
        raise ValueError("--threshold must be between 1 and 5")
    human_scores, judge_scores = [], []
    with audit_csv.open("r", newline="", encoding="utf-8") as handle:
        for row_number, row in enumerate(csv.DictReader(handle), 2):
            raw_human = (row.get("human_score") or "").strip()
            if not raw_human:
                continue
            judge_field = "llm_score" if row.get("llm_score") is not None else "judge_score"
            raw_judge = (row.get(judge_field) or "").strip()
            if not raw_judge:
                raise ValueError(f"LLM score is missing on CSV row {row_number}")
            human_scores.append(_parse_score(raw_human, "Human score", row_number))
            judge_scores.append(_parse_score(raw_judge, "LLM score", row_number))

    if not human_scores:
        raise ValueError("No completed human scores found in the audit CSV")
    human = np.asarray(human_scores, dtype=int)
    judge = np.asarray(judge_scores, dtype=int)
    rho, p_value = (float("nan"), float("nan"))
    if len(human) >= 2 and len(np.unique(human)) > 1 and len(np.unique(judge)) > 1:
        rho, p_value = spearmanr(human, judge)

    weighted_kappa = float("nan")
    if len(human) >= 2 and len(np.unique(np.concatenate((human, judge)))) > 1:
        weighted_kappa = cohen_kappa_score(
            human, judge, labels=[1, 2, 3, 4, 5], weights="quadratic"
        )
    human_binary = (human >= threshold).astype(int)
    judge_binary = (judge >= threshold).astype(int)
    binary_kappa = float("nan")
    if len(human) >= 2 and len(np.unique(np.concatenate((human_binary, judge_binary)))) > 1:
        binary_kappa = cohen_kappa_score(
            human_binary, judge_binary, labels=[0, 1]
        )
    report = {
        "labeled_count": int(len(human)),
        "actionable_threshold": threshold,
        "cohens_kappa_quadratic_weighted_1_to_5": _finite_or_none(weighted_kappa),
        "cohens_kappa_binary_actionable": _finite_or_none(binary_kappa),
        "spearman_rho": _finite_or_none(rho),
        "spearman_p_value": _finite_or_none(p_value),
        "mean_bias_llm_minus_human": float(np.mean(judge - human)),
    }
    print(json.dumps(report, indent=2, allow_nan=False))
    return report


def main():
    args = parse_args()
    try:
        if args.command == "sample":
            export_audit_sample(
                args.predictions,
                args.judge_details,
                args.out_csv,
                args.n_samples,
                args.seed,
            )
        else:
            report = compute_agreement(args.audit_csv, args.threshold)
            if args.output:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(
                    json.dumps(report, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8",
                )
    except (OSError, ValueError, KeyError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
