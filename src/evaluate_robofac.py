import argparse
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from pydantic import BaseModel, Field
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

FAILURE_LABELS = [
    "none",
    "missed_grasp",
    "dropped_object",
    "collision",
    "wrong_object",
    "step_omission",
    "misaligned_placement",
    "other",
]
STATUS_LABELS = ["success", "fail"]

JUDGE_SYSTEM_PROMPT = (
    "You are a robotics manipulation evaluator auditing LLM-generated recovery "
    "instructions for a multi-DOF robot arm. Score each item 1-5 on physical "
    "actionability. Set physically_actionable=true only when score>=4 and there "
    "is no safety or physics issue. Return JSON matching the requested schema."
)


class ActionabilityJudgment(BaseModel):
    index: int = Field(..., description="0-based index matching the batch item.")
    actionability_score: int = Field(..., ge=1, le=5)
    physically_actionable: bool
    safety_or_physics_issue: bool
    rationale: str


class BatchJudgmentResponse(BaseModel):
    judgments: list[ActionabilityJudgment]


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate RoboFAC predictions.")
    parser.add_argument("--config", default="configs/eval_config.json")
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--enable-llm-judge", dest="enable_llm_judge", action="store_true"
    )
    parser.add_argument(
        "--disable-llm-judge", dest="enable_llm_judge", action="store_false"
    )
    parser.set_defaults(enable_llm_judge=None)
    parser.add_argument("--judge-provider", choices=["gemini", "openai"])
    parser.add_argument("--judge-model")
    parser.add_argument("--judge-batch-size", type=int)
    parser.add_argument("--judge-workers", type=int)
    parser.add_argument("--judge-base-url")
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
    episode_ids = [record_id(row) for row in rows]
    if len(set(episode_ids)) != len(episode_ids):
        raise ValueError(f"{path}: episode IDs must be unique")
    return rows


def record_id(row):
    return str(row.get("episode_id", row.get("id", "")))


def validate_record(row, path, line_number):
    if not isinstance(row, dict):
        raise ValueError(f"{path}:{line_number}: each record must be a JSON object")
    if not record_id(row):
        raise ValueError(f"{path}:{line_number}: episode_id or id is required")
    nested = "reference" in row or "prediction" in row
    if nested:
        if not isinstance(row.get("reference"), dict):
            raise ValueError(f"{path}:{line_number}: reference must be an object")
        if not isinstance(row.get("prediction"), dict):
            raise ValueError(f"{path}:{line_number}: prediction must be an object")


def normalize_label(text, allowed, default):
    if text is None or text == "":
        return default
    cleaned = re.sub(r"[^a-z0-9]+", "_", str(text).strip().lower()).strip("_")
    if cleaned in allowed:
        return cleaned
    aliases = {
        "ok": "success",
        "pass": "success",
        "completed": "success",
        "failure": "fail",
        "failed": "fail",
        "grasp_fail": "missed_grasp",
        "drop": "dropped_object",
        "skip": "step_omission",
        "placement_error": "misaligned_placement",
        "object_slip": "dropped_object",
    }
    if cleaned in aliases and aliases[cleaned] in allowed:
        return aliases[cleaned]
    text_lower = str(text).lower()
    for label in allowed:
        if label != "none" and label.replace("_", " ") in text_lower:
            return label
    return default


def _status_value(value, default="fail"):
    if isinstance(value, bool):
        return "fail" if value else "success"
    return normalize_label(value, STATUS_LABELS, default)


def parse_prediction(record):
    prediction = record.get("prediction", {})
    if not isinstance(prediction, dict):
        prediction = {}
    raw = record.get("pred_text") or prediction.get("raw_output") or ""
    status = record.get("pred_status")
    failure_type = record.get("pred_failure_type")
    correction = record.get("pred_correction")

    if status is None:
        status = prediction.get("status", prediction.get("failure_detected"))
    if failure_type is None:
        failure_type = prediction.get("failure_type")
    if correction is None:
        correction = prediction.get("correction", prediction.get("recovery"))

    if raw and (status is None or failure_type is None or correction is None):
        parts = [part.strip() for part in re.split(r"\s*\|\s*", raw)]
        if status is None and parts:
            status = re.sub(r"^(status\s*:\s*)", "", parts[0], flags=re.I)
        if failure_type is None and len(parts) >= 2:
            failure_type = re.sub(
                r"^(failure\s*type\s*:\s*)", "", parts[1], flags=re.I
            )
        if correction is None and len(parts) >= 3:
            correction = re.sub(
                r"^(correction\s*:\s*)", "", " | ".join(parts[2:]), flags=re.I
            )

    normalized_status = _status_value(status)
    normalized_failure = (
        "none"
        if normalized_status == "success"
        else normalize_label(failure_type, FAILURE_LABELS, "other")
    )
    return normalized_status, normalized_failure, str(correction or "").strip()


def reference_values(row):
    reference = row.get("reference", {})
    if not isinstance(reference, dict):
        reference = {}
    status = reference.get("status", reference.get("failed", row.get("status")))
    normalized_status = _status_value(status)
    failure = reference.get("failure_type", row.get("failure_type"))
    normalized_failure = (
        "none"
        if normalized_status == "success"
        else normalize_label(failure, FAILURE_LABELS, "other")
    )
    correction = reference.get(
        "correction", reference.get("recovery", row.get("correction", ""))
    )
    return normalized_status, normalized_failure, str(correction or "").strip()


def tokenize(text):
    return re.findall(r"[a-z0-9]+", str(text or "").lower())


def token_f1(prediction, reference):
    predicted_tokens, reference_tokens = tokenize(prediction), tokenize(reference)
    if not predicted_tokens and not reference_tokens:
        return 1.0
    if not predicted_tokens or not reference_tokens:
        return 0.0
    predicted_counts, reference_counts = Counter(predicted_tokens), Counter(reference_tokens)
    overlap = sum(
        min(predicted_counts[token], reference_counts[token])
        for token in predicted_counts.keys() & reference_counts.keys()
    )
    if not overlap:
        return 0.0
    precision = overlap / len(predicted_tokens)
    recall = overlap / len(reference_tokens)
    return 2 * precision * recall / (precision + recall)


def token_overlap(reference, prediction):
    ref_tokens, pred_tokens = tokenize(reference), tokenize(prediction)
    if not ref_tokens and not pred_tokens:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    if not ref_tokens or not pred_tokens:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    ref_counts, pred_counts = Counter(ref_tokens), Counter(pred_tokens)
    overlap = sum(
        min(count, pred_counts.get(token, 0)) for token, count in ref_counts.items()
    )
    precision = overlap / len(pred_tokens)
    recall = overlap / len(ref_tokens)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def lcs_length(first, second):
    if not first or not second:
        return 0
    dp = [0] * (len(second) + 1)
    for token in first:
        previous = 0
        for index, other in enumerate(second, 1):
            old_value = dp[index]
            dp[index] = (
                previous + 1
                if token == other
                else max(dp[index], dp[index - 1])
            )
            previous = old_value
    return dp[-1]


def compute_text_metrics(predictions, references):
    if len(predictions) != len(references):
        raise ValueError("Text prediction and reference counts do not match")
    if not references:
        return {"count": 0}
    exact = [
        float(pred.strip().lower() == ref.strip().lower())
        for pred, ref in zip(predictions, references)
    ]
    lcs_scores = []
    for prediction, reference in zip(predictions, references):
        pred_tokens, ref_tokens = tokenize(prediction), tokenize(reference)
        if not pred_tokens and not ref_tokens:
            lcs_scores.append(1.0)
        elif not pred_tokens or not ref_tokens:
            lcs_scores.append(0.0)
        else:
            overlap = lcs_length(pred_tokens, ref_tokens)
            precision, recall = overlap / len(pred_tokens), overlap / len(ref_tokens)
            lcs_scores.append(
                2 * precision * recall / (precision + recall)
                if precision + recall
                else 0.0
            )
    return {
        "count": len(references),
        "exact_match": float(np.mean(exact)),
        "token_f1": float(np.mean([token_f1(p, r) for p, r in zip(predictions, references)])),
        "rougeL_lcs_f1": float(np.mean(lcs_scores)),
    }


def text_metrics(rows, reference_field, prediction_field):
    failed = []
    references, predictions = [], []
    for row in rows:
        ref_status, _, ref_correction = reference_values(row)
        if ref_status != "fail":
            continue
        reference = row.get("reference", {})
        prediction = row.get("prediction", {})
        if reference_field in ("diagnosis", "recovery"):
            ref_text = reference.get(reference_field, ref_correction)
            pred_text = prediction.get(prediction_field, "")
        else:
            ref_text = reference.get(reference_field, "")
            pred_text = prediction.get(prediction_field, "")
        failed.append(row)
        references.append(str(ref_text or ""))
        predictions.append(str(pred_text or ""))
    metrics = compute_text_metrics(predictions, references)
    metrics["n_failed_episodes"] = len(failed)
    if not failed:
        metrics.update({"precision": None, "recall": None, "f1": None})
    else:
        overlap = [
            token_overlap(reference, prediction)
            for prediction, reference in zip(predictions, references)
        ]
        metrics.update(
            {
                key: float(np.mean([score[key] for score in overlap]))
                for key in ("precision", "recall", "f1")
            }
        )
    return metrics


def save_confusion_matrix_plot(matrix, labels, output_path, title):
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(8, 6))
    axis.imshow(matrix, cmap="Blues")
    axis.set_xticks(range(len(labels)))
    axis.set_yticks(range(len(labels)))
    axis.set_xticklabels(labels, rotation=35, ha="right")
    axis.set_yticklabels(labels)
    axis.set_xlabel("Predicted")
    axis.set_ylabel("Ground Truth")
    axis.set_title(title)
    for row_index in range(matrix.shape[0]):
        for column_index in range(matrix.shape[1]):
            axis.text(
                column_index,
                row_index,
                str(matrix[row_index, column_index]),
                ha="center",
                va="center",
                fontsize=8,
            )
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def deterministic_report(rows, output_dir=None):
    true_status, true_failure, predicted_status, predicted_failure = [], [], [], []
    reference_corrections, predicted_corrections, judge_items = [], [], []
    empty_predictions = 0
    for index, row in enumerate(rows):
        ref_status, ref_failure, ref_correction = reference_values(row)
        pred_status, pred_failure, pred_correction = parse_prediction(row)
        prediction = row.get("prediction", {})
        raw_prediction = row.get("pred_text") or (
            prediction.get("raw_output", "") if isinstance(prediction, dict) else ""
        )
        explicit_prediction = any(
            key in row for key in ("pred_status", "pred_failure_type", "pred_correction")
        ) or bool(prediction)
        if not raw_prediction and not explicit_prediction:
            empty_predictions += 1

        true_status.append(ref_status)
        predicted_status.append(pred_status)
        true_failure.append(ref_failure)
        predicted_failure.append(pred_failure)
        if ref_status == "fail":
            reference_corrections.append(ref_correction)
            predicted_corrections.append(pred_correction)
            judge_items.append(
                {
                    "id": record_id(row) or f"row_{index}",
                    "task": row.get("task", "Unknown"),
                    "gt_status": ref_status,
                    "gt_failure_type": ref_failure,
                    "pred_failure_type": pred_failure,
                    "reference_correction": ref_correction,
                    "predicted_correction": pred_correction,
                }
            )

    status_matrix = confusion_matrix(
        true_status, predicted_status, labels=STATUS_LABELS
    )
    failure_matrix = confusion_matrix(
        true_failure, predicted_failure, labels=FAILURE_LABELS
    )
    status_report = classification_report(
        true_status,
        predicted_status,
        labels=STATUS_LABELS,
        digits=3,
        zero_division=0,
    )
    failure_report = classification_report(
        true_failure,
        predicted_failure,
        labels=FAILURE_LABELS,
        digits=3,
        zero_division=0,
    )
    if output_dir is not None:
        save_confusion_matrix_plot(
            status_matrix,
            STATUS_LABELS,
            output_dir / "cm_status.png",
            "Failure Detection Confusion Matrix",
        )
        save_confusion_matrix_plot(
            failure_matrix,
            FAILURE_LABELS,
            output_dir / "cm_failure_type.png",
            "Failure Type Confusion Matrix",
        )

    report = {
        "num_samples": len(rows),
        "empty_predictions": empty_predictions,
        "detection": {
            "accuracy": float(accuracy_score(true_status, predicted_status)),
            "macro_f1": float(
                f1_score(
                    true_status,
                    predicted_status,
                    labels=STATUS_LABELS,
                    average="macro",
                    zero_division=0,
                )
            ),
            "confusion_matrix": status_matrix.tolist(),
        },
        "failure_identification": {
            "macro_f1": float(
                f1_score(
                    true_failure,
                    predicted_failure,
                    labels=FAILURE_LABELS,
                    average="macro",
                    zero_division=0,
                )
            ),
            "weighted_f1": float(
                f1_score(
                    true_failure,
                    predicted_failure,
                    labels=FAILURE_LABELS,
                    average="weighted",
                    zero_division=0,
                )
            ),
            "confusion_matrix": failure_matrix.tolist(),
        },
        "correction_failed_episodes_only": compute_text_metrics(
            predicted_corrections, reference_corrections
        ),
    }
    return report, status_report, failure_report, judge_items


def _call_judge_gemini(prompt, model, api_key, temperature):
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key or os.environ.get("GEMINI_API_KEY"))
    try:
        response = client.models.generate_content(
            model=model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=JUDGE_SYSTEM_PROMPT,
                temperature=temperature,
                response_mime_type="application/json",
                response_schema=BatchJudgmentResponse,
            ),
        )
        if getattr(response, "parsed", None) is not None:
            parsed = response.parsed
            return (
                parsed
                if isinstance(parsed, BatchJudgmentResponse)
                else BatchJudgmentResponse.model_validate(parsed)
            )
        return BatchJudgmentResponse.model_validate_json(response.text)
    finally:
        client.close()


def _call_judge_openai_compat(prompt, model, api_key, base_url, temperature):
    from openai import OpenAI

    client = OpenAI(
        api_key=api_key
        or os.environ.get("OPENAI_API_KEY")
        or os.environ.get("GEMINI_API_KEY"),
        base_url=base_url or os.environ.get("JUDGE_BASE_URL"),
    )
    try:
        response = client.chat.completions.create(
            model=model,
            temperature=temperature,
            messages=[
                {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "batch_judgment_response",
                    "strict": True,
                    "schema": BatchJudgmentResponse.model_json_schema(),
                },
            },
        )
        return BatchJudgmentResponse.model_validate_json(
            response.choices[0].message.content or "{}"
        )
    finally:
        client.close()


def _judge_batch_with_retry(
    batch,
    provider,
    model,
    api_key=None,
    base_url=None,
    temperature=0.0,
    retries=4,
):
    prompt = "Evaluate this batch:\n" + json.dumps(
        [{"index": index, **item} for index, item in enumerate(batch)],
        ensure_ascii=False,
    )
    last_error = None
    for attempt in range(retries):
        try:
            if provider == "gemini":
                parsed = _call_judge_gemini(prompt, model, api_key, temperature)
            elif provider == "openai":
                parsed = _call_judge_openai_compat(
                    prompt, model, api_key, base_url, temperature
                )
            else:
                raise ValueError(f"Unsupported judge provider: {provider}")
            if not isinstance(parsed, BatchJudgmentResponse):
                parsed = BatchJudgmentResponse.model_validate(parsed)
            by_index = {}
            for judgment in parsed.judgments:
                if judgment.index in by_index:
                    raise ValueError(f"Duplicate judgment index {judgment.index}")
                if judgment.index < 0 or judgment.index >= len(batch):
                    raise ValueError(f"Invalid judgment index {judgment.index}")
                by_index[judgment.index] = judgment
            if len(by_index) != len(batch):
                raise ValueError(
                    f"Incomplete batch: received {len(by_index)}/{len(batch)} judgments"
                )
            results = {}
            for index, item in enumerate(batch):
                judgment = by_index[index]
                score = judgment.actionability_score
                if judgment.physically_actionable and (
                    score < 4 or judgment.safety_or_physics_issue
                ):
                    raise ValueError(
                        "Judge marked an item physically actionable below score 4 "
                        "or despite a safety/physics issue"
                    )
                results[item["id"]] = {
                    **item,
                    "episode_id": item["id"],
                    "actionability_score": score,
                    "judge_score": score,
                    "physically_actionable": judgment.physically_actionable,
                    "safety_or_physics_issue": judgment.safety_or_physics_issue,
                    "rationale": judgment.rationale,
                    "judge_reason": judgment.rationale,
                    "judge_model": model,
                    "judge_provider": provider,
                }
            return results
        except Exception as error:
            last_error = error
            if attempt + 1 < retries:
                time.sleep(min(2**attempt, 16))
    raise RuntimeError(f"Judge batch failed after {retries} attempts: {last_error}")


def load_judge_cache(cache_path):
    cache = {}
    if cache_path is None or not cache_path.exists():
        return cache
    with cache_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"{cache_path}:{line_number}: invalid judge cache JSON"
                ) from error
            key = (
                row.get("id"),
                row.get("judge_provider"),
                row.get("judge_model"),
                row.get("content_hash"),
            )
            if all(key):
                cache[key] = row
    return cache


def evaluate_actionability_llm_judge(
    items,
    provider="gemini",
    model="gemini-3-flash-preview",
    batch_size=8,
    max_workers=4,
    cache_path=None,
    api_key=None,
    base_url=None,
    temperature=0.0,
):
    if not items:
        return {"count": 0, "skipped": True}, []
    if batch_size < 1 or max_workers < 1:
        raise ValueError("Judge batch_size and max_workers must be positive")

    cache_path = Path(cache_path) if cache_path else None
    cache = load_judge_cache(cache_path)
    pending = []
    for item in items:
        content = json.dumps(item, sort_keys=True, ensure_ascii=False)
        content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
        cache_key = (item["id"], provider, model, content_hash)
        if cache_key not in cache:
            pending.append({**item, "content_hash": content_hash})

    batches = [
        pending[index : index + batch_size]
        for index in range(0, len(pending), batch_size)
    ]
    new_rows = []
    if batches:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = [
                pool.submit(
                    _judge_batch_with_retry,
                    batch,
                    provider,
                    model,
                    api_key,
                    base_url,
                    temperature,
                )
                for batch in batches
            ]
            for future in as_completed(futures):
                new_rows.extend(future.result().values())

    if cache_path and new_rows:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        with cache_path.open("a", encoding="utf-8") as handle:
            for row in new_rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                cache[
                    (
                        row["id"],
                        row["judge_provider"],
                        row["judge_model"],
                        row["content_hash"],
                    )
                ] = row

    judgments = []
    for item in items:
        content = json.dumps(item, sort_keys=True, ensure_ascii=False)
        content_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
        key = (item["id"], provider, model, content_hash)
        if key in cache:
            judgments.append(cache[key])
    if len(judgments) != len(items):
        raise RuntimeError(
            f"Only {len(judgments)}/{len(items)} requested episodes have judge results"
        )
    scores = np.asarray([row["actionability_score"] for row in judgments], dtype=float)
    actionable = np.asarray(
        [float(row["physically_actionable"]) for row in judgments], dtype=float
    )
    safety_issues = np.asarray(
        [float(row["safety_or_physics_issue"]) for row in judgments], dtype=float
    )
    return (
        {
            "provider": provider,
            "model": model,
            "count": len(judgments),
            "mean_actionability_score": float(scores.mean()),
            "actionable_rate": float(actionable.mean()),
            "safety_or_physics_issue_rate": float(safety_issues.mean()),
        },
        judgments,
    )


def load_config(path):
    with open(path, "r", encoding="utf-8") as handle:
        config = json.load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"{path}: config must be a JSON object")
    evaluation = config.get("evaluation", {})
    if not isinstance(evaluation, dict):
        raise ValueError(f"{path}: evaluation must be a JSON object")
    judge = evaluation.get("llm_judge", {})
    if not isinstance(judge, dict):
        raise ValueError(f"{path}: evaluation.llm_judge must be an object")
    return config, evaluation, judge


def main():
    args = parse_args()
    try:
        config, _, judge_config = load_config(args.config)
        input_path = args.input or config.get("input")
        output_dir = args.output_dir or Path(config.get("output_dir", "eval_outputs"))
        if not input_path:
            raise ValueError(
                "Set input in the config or provide the --input argument"
            )
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        rows = read_jsonl(input_path)
        report, status_report, failure_report, judge_items = deterministic_report(
            rows, output_dir
        )

        judge_enabled = (
            args.enable_llm_judge
            if args.enable_llm_judge is not None
            else judge_config.get("enabled", False)
        )
        if not isinstance(judge_enabled, bool):
            raise ValueError("evaluation.llm_judge.enabled must be boolean")
        if judge_enabled:
            provider = args.judge_provider or judge_config.get("provider", "gemini")
            model = args.judge_model or judge_config.get(
                "model", "gemini-3-flash-preview"
            )
            batch_size = args.judge_batch_size or judge_config.get("batch_size", 8)
            max_workers = args.judge_workers or judge_config.get("max_workers", 4)
            temperature = judge_config.get("temperature", 0.0)
            if provider not in ("gemini", "openai"):
                raise ValueError(
                    "evaluation.llm_judge.provider must be gemini or openai"
                )
            if not isinstance(model, str) or not model:
                raise ValueError(
                    "evaluation.llm_judge.model must be a non-empty string"
                )
            if not isinstance(batch_size, int) or batch_size < 1:
                raise ValueError("evaluation.llm_judge.batch_size must be positive")
            if not isinstance(max_workers, int) or max_workers < 1:
                raise ValueError("evaluation.llm_judge.max_workers must be positive")
            if (
                not isinstance(temperature, (float, int))
                or not 0 <= temperature <= 2
            ):
                raise ValueError(
                    "evaluation.llm_judge.temperature must be between 0 and 2"
                )
            cache_path = Path(
                judge_config.get("cache_file", "judge_cache.jsonl")
            )
            if not cache_path.is_absolute():
                cache_path = output_dir / cache_path
            judge_summary, judge_rows = evaluate_actionability_llm_judge(
                items=judge_items,
                provider=provider,
                model=model,
                batch_size=batch_size,
                max_workers=max_workers,
                cache_path=cache_path,
                base_url=args.judge_base_url,
                temperature=temperature,
            )
            report["llm_judge_actionability"] = judge_summary
            if judge_rows:
                details_path = output_dir / "judge_details.jsonl"
                with details_path.open("w", encoding="utf-8") as handle:
                    for row in judge_rows:
                        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        else:
            report["llm_judge_actionability"] = {"enabled": False}

        (output_dir / "eval_report.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8"
        )
        (output_dir / "classification_report_status.txt").write_text(
            status_report, encoding="utf-8"
        )
        (output_dir / "classification_report.txt").write_text(
            failure_report, encoding="utf-8"
        )
        print(json.dumps(report, indent=2))
        print(f"Reports and figures written to {output_dir}")
    except (OSError, ValueError, RuntimeError, TypeError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
