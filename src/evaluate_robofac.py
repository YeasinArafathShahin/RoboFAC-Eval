import argparse
import hashlib
import json
import os
import re
import sys
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate RoboFAC predictions against episode references."
    )
    parser.add_argument("--config", default="configs/eval_config.json")
    parser.add_argument("--input", help="Input JSONL episode records.")
    parser.add_argument("--output-dir")
    parser.add_argument(
        "--enable-llm-judge", dest="enable_llm_judge", action="store_true"
    )
    parser.add_argument(
        "--disable-llm-judge", dest="enable_llm_judge", action="store_false"
    )
    parser.set_defaults(enable_llm_judge=None)
    parser.add_argument("--judge-model")
    return parser.parse_args()


def read_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{path}:{line_number}: invalid JSON: {error}") from error
            validate_record(row, path, line_number)
            rows.append(row)
    if not rows:
        raise ValueError(f"{path}: no episode records found")
    episode_ids = [str(row["episode_id"]) for row in rows]
    if len(set(episode_ids)) != len(episode_ids):
        raise ValueError(f"{path}: episode_id values must be unique")
    return rows


def validate_record(row, path, line_number):
    if not isinstance(row, dict):
        raise ValueError(f"{path}:{line_number}: each record must be a JSON object")
    if not row.get("episode_id"):
        raise ValueError(f"{path}:{line_number}: episode_id is required")
    for key in ("reference", "prediction"):
        if not isinstance(row.get(key), dict):
            raise ValueError(f"{path}:{line_number}: {key} must be an object")
    if not isinstance(row["reference"].get("failed"), bool):
        raise ValueError(f"{path}:{line_number}: reference.failed must be boolean")
    if not isinstance(row["prediction"].get("failure_detected"), bool):
        raise ValueError(
            f"{path}:{line_number}: prediction.failure_detected must be boolean"
        )


def token_overlap(reference, prediction):
    tokenize = lambda text: re.findall(r"\w+", str(text or "").lower())
    ref_tokens, pred_tokens = tokenize(reference), tokenize(prediction)
    if not ref_tokens and not pred_tokens:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    if not ref_tokens or not pred_tokens:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    ref_counts, pred_counts = {}, {}
    for token in ref_tokens:
        ref_counts[token] = ref_counts.get(token, 0) + 1
    for token in pred_tokens:
        pred_counts[token] = pred_counts.get(token, 0) + 1
    overlap = sum(min(count, pred_counts.get(token, 0)) for token, count in ref_counts.items())
    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def text_metrics(rows, reference_field, prediction_field):
    failed = [row for row in rows if row["reference"]["failed"]]
    if not failed:
        return {"n_failed_episodes": 0, "precision": None, "recall": None, "f1": None}
    scores = [
        token_overlap(
            row["reference"].get(reference_field, ""),
            row["prediction"].get(prediction_field, ""),
        )
        for row in failed
    ]
    return {
        "n_failed_episodes": len(failed),
        **{
            key: sum(score[key] for score in scores) / len(scores)
            for key in ("precision", "recall", "f1")
        },
    }


def deterministic_report(rows):
    truth = [row["reference"]["failed"] for row in rows]
    predicted = [row["prediction"]["failure_detected"] for row in rows]
    true_positive = sum(actual and guess for actual, guess in zip(truth, predicted))
    false_positive = sum(not actual and guess for actual, guess in zip(truth, predicted))
    false_negative = sum(actual and not guess for actual, guess in zip(truth, predicted))
    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    return {
        "n_episodes": len(rows),
        "failure_detection": {
            "accuracy": sum(actual == guess for actual, guess in zip(truth, predicted)) / len(rows),
            "precision": precision,
            "recall": recall,
            "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        },
        "failure_diagnosis_overlap": text_metrics(rows, "diagnosis", "diagnosis"),
        "actionable_recovery_overlap": text_metrics(rows, "recovery", "recovery"),
    }


def load_cache(path):
    cache = {}
    if path.exists():
        with open(path, "r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(f"{path}:{line_number}: invalid JSON") from error
                cache[(item["episode_id"], item["model"], item["content_hash"])] = item
    return cache


def judge_episodes(rows, model, output_dir, temperature, cache_file):
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("Set GEMINI_API_KEY to enable Gemini judging")
    try:
        from google import genai
    except ImportError as error:
        raise RuntimeError("Install google-genai to enable LLM judging") from error

    client = genai.Client(api_key=api_key)
    cache_path = Path(cache_file)
    if not cache_path.is_absolute():
        cache_path = output_dir / cache_path
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache = load_cache(cache_path)
    details_path = output_dir / "judge_details.jsonl"
    details = []
    with open(cache_path, "a", encoding="utf-8") as cache_file:
        for row in rows:
            content = json.dumps(
                {"reference": row["reference"], "prediction": row["prediction"]},
                sort_keys=True,
                ensure_ascii=False,
            )
            content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
            key = (str(row["episode_id"]), model, content_hash)
            item = cache.get(key)
            if item is None:
                prompt = (
                    "Score the robotic failure analysis from 1 (incorrect or unsafe) "
                    "to 5 (accurate and actionable). Judge the prediction against the "
                    "reference, considering diagnosis and recovery. Reply only as JSON "
                    'with keys "score" (integer 1..5) and "reason" (string).\n\n'
                    f"{content}"
                )
                response = client.models.generate_content(
                    model=model,
                    contents=prompt,
                    config={
                        "temperature": temperature,
                        "response_mime_type": "application/json",
                    },
                )
                try:
                    result = json.loads(response.text)
                    score = int(result["score"])
                    reason = str(result.get("reason", ""))
                except (TypeError, ValueError, KeyError, json.JSONDecodeError) as error:
                    raise ValueError(
                        f"Judge returned invalid JSON for episode {row['episode_id']}"
                    ) from error
                if score < 1 or score > 5:
                    raise ValueError(
                        f"Judge score for episode {row['episode_id']} must be 1..5"
                    )
                item = {
                    "episode_id": str(row["episode_id"]),
                    "model": model,
                    "content_hash": content_hash,
                    "judge_score": score,
                    "judge_reason": reason,
                }
                cache_file.write(json.dumps(item, ensure_ascii=False) + "\n")
                cache_file.flush()
                cache[key] = item
            details.append(item)
    with open(details_path, "w", encoding="utf-8") as handle:
        for item in details:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    return details


def main():
    args = parse_args()
    try:
        with open(args.config, "r", encoding="utf-8") as handle:
            config = json.load(handle)
        if not isinstance(config, dict):
            raise ValueError(f"{args.config}: config must be a JSON object")
        evaluation_config = config.get("evaluation", {})
        if not isinstance(evaluation_config, dict):
            raise ValueError(f"{args.config}: evaluation must be a JSON object")
        judge_config = evaluation_config.get("llm_judge", {})
        if not isinstance(judge_config, dict):
            raise ValueError(f"{args.config}: evaluation.llm_judge must be an object")
        input_path = args.input or config.get("input")
        output_path = args.output_dir or config.get("output_dir")
        judge_enabled = (
            args.enable_llm_judge
            if args.enable_llm_judge is not None
            else judge_config.get(
                "enabled", config.get("enable_llm_judge", False)
            )
        )
        judge_model = args.judge_model or judge_config.get(
            "model", config.get("judge_model", "gemini-3-flash-preview")
        )
        judge_temperature = judge_config.get("temperature", 0.0)
        judge_cache_file = judge_config.get("cache_file", "judge_cache.jsonl")
        if not isinstance(judge_temperature, (float, int)) or not 0 <= judge_temperature <= 2:
            raise ValueError("evaluation.llm_judge.temperature must be between 0 and 2")
        if not isinstance(judge_cache_file, str) or not judge_cache_file:
            raise ValueError("evaluation.llm_judge.cache_file must be a non-empty path")
        if not input_path or not output_path:
            raise ValueError(
                "Set input and output_dir in the config or provide --input and --output-dir"
            )
        rows = read_jsonl(input_path)
        output_dir = Path(output_path)
        output_dir.mkdir(parents=True, exist_ok=True)
        report = deterministic_report(rows)
        if judge_enabled:
            details = judge_episodes(
                rows,
                judge_model,
                output_dir,
                judge_temperature,
                judge_cache_file,
            )
            report["llm_judge"] = {
                "model": judge_model,
                "mean_score": sum(item["judge_score"] for item in details) / len(details),
                "n_judged": len(details),
            }
        report_path = output_dir / "evaluation_report.json"
        with open(report_path, "w", encoding="utf-8") as handle:
            json.dump(report, handle, indent=2)
        print(json.dumps(report, indent=2))
        print(f"Report written to {report_path}")
    except (OSError, ValueError, RuntimeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
