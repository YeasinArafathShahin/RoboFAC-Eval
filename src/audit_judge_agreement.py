import argparse
import csv
import json
import random
import sys
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="Create or score a blind human audit.")
    commands = parser.add_subparsers(dest="command", required=True)

    sample = commands.add_parser("sample", help="Export a stratified blind audit CSV.")
    sample.add_argument("--predictions", required=True)
    sample.add_argument("--judge-details", required=True)
    sample.add_argument("--out-csv", required=True)
    sample.add_argument("--n-samples", type=int, default=50)
    sample.add_argument("--seed", type=int, default=42)

    score = commands.add_parser("score", help="Compare human scores with judge scores.")
    score.add_argument("--audit-csv", required=True)
    score.add_argument("--judge-details", required=True)
    score.add_argument("--output", help="Optional JSON report path.")
    return parser.parse_args()


def read_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number}: invalid JSON") from error
    return rows


def stratified_sample(rows, n_samples, seed):
    if n_samples < 1:
        raise ValueError("--n-samples must be positive")
    groups = {}
    for row in rows:
        reference = row.get("reference")
        prediction = row.get("prediction")
        if not isinstance(reference, dict) or not isinstance(prediction, dict):
            raise ValueError("Each prediction row needs reference and prediction objects")
        group = bool(reference.get("failed"))
        groups.setdefault(group, []).append(row)
    rng = random.Random(seed)
    target = min(n_samples, len(rows))
    quotas = {
        group: target * len(group_rows) // len(rows)
        for group, group_rows in groups.items()
    }
    remaining = target - sum(quotas.values())
    priority = sorted(
        groups,
        key=lambda group: (target * len(groups[group]) % len(rows), len(groups[group])),
        reverse=True,
    )
    for group in priority:
        if remaining and quotas[group] < len(groups[group]):
            quotas[group] += 1
            remaining -= 1
    selected = []
    for group, group_rows in groups.items():
        selected.extend(rng.sample(group_rows, quotas[group]))
    return selected


def load_judge_scores(path):
    scores = {}
    for row in read_jsonl(path):
        episode_id = str(row["episode_id"])
        if episode_id in scores:
            raise ValueError(f"Duplicate judge result for episode {episode_id}")
        scores[episode_id] = int(row["judge_score"])
    return scores


def sample(args):
    rows = read_jsonl(args.predictions)
    details = load_judge_scores(args.judge_details)
    selected = stratified_sample(rows, args.n_samples, args.seed)
    fields = [
        "episode_id",
        "prediction_failure_detected",
        "prediction_failure_type",
        "prediction_diagnosis",
        "prediction_recovery",
        "human_score",
    ]
    out_path = Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in selected:
            episode_id = str(row["episode_id"])
            if episode_id not in details:
                raise ValueError(f"No judge result for episode {episode_id}")
            prediction = row["prediction"]
            writer.writerow(
                {
                    "episode_id": episode_id,
                    "prediction_failure_detected": prediction["failure_detected"],
                    "prediction_failure_type": prediction.get("failure_type", ""),
                    "prediction_diagnosis": prediction.get("diagnosis", ""),
                    "prediction_recovery": prediction.get("recovery", ""),
                    "human_score": "",
                }
            )
    print(f"Blind audit sample ({len(selected)} rows) written to {out_path}")


def score(args):
    judge_scores = load_judge_scores(args.judge_details)
    human_scores, paired_judges = [], []
    with open(args.audit_csv, "r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            episode_id = str(row.get("episode_id", ""))
            if not row.get("human_score", "").strip():
                continue
            try:
                human_score = int(row["human_score"])
            except ValueError as error:
                raise ValueError(f"Human score for {episode_id} must be an integer 1..5") from error
            if human_score < 1 or human_score > 5:
                raise ValueError(f"Human score for {episode_id} must be an integer 1..5")
            if episode_id not in judge_scores:
                raise ValueError(f"No judge result for episode {episode_id}")
            human_scores.append(human_score)
            paired_judges.append(judge_scores[episode_id])
    if not human_scores:
        raise ValueError("No completed human scores found in the audit CSV")
    observed = sorted(set(human_scores) | set(paired_judges))
    total = len(human_scores)
    observed_agreement = sum(
        human == judge for human, judge in zip(human_scores, paired_judges)
    ) / total
    human_counts = {score: human_scores.count(score) for score in observed}
    judge_counts = {score: paired_judges.count(score) for score in observed}
    expected_agreement = sum(
        human_counts[score] * judge_counts[score] for score in observed
    ) / (total * total)
    kappa = (
        (observed_agreement - expected_agreement) / (1 - expected_agreement)
        if expected_agreement < 1
        else None
    )
    result = {
        "n_paired_scores": total,
        "percent_agreement": observed_agreement,
        "cohens_kappa": kappa,
    }
    rendered = json.dumps(result, indent=2)
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(rendered + "\n", encoding="utf-8")
        print(f"Agreement report written to {output_path}")
    print(rendered)


def main():
    args = parse_args()
    try:
        if args.command == "sample":
            sample(args)
        else:
            score(args)
    except (OSError, ValueError, KeyError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
