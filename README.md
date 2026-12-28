# Multimodal Robotic Failure Detection, Diagnosis, and Actionable Recovery Auditing
Evaluate whether a vision-language model (VLM) can detect robotic task failures, diagnose their causes, and recommend safe, actionable recovery steps using RoboFAC data.
A reproducible Master's-level Embodied Intelligence repository built around [RoboFAC](https://github.com/MINT-SJTU/RoboFAC) and [RoboFAC-dataset](https://github.com/MINT-SJTU/RoboFAC-dataset). It is designed for Kaggle/Colab GPUs, exports structured evaluation artifacts for an assignment or paper, and publishes cleanly to GitHub.

## Contributions
As the only author and developer on RoboFAC-Eval, I created the research process from end to end. This included modifying Kaggle notebooks to use zero-shot inference and 4-bit QLoRA on Qwen/Qwen2-VL-2B-Instruct. I wrote the code to evaluate the model’s predictions deterministically (evaluate_robofac.py), to use an LLM as a judge on predictions in batch mode with caching, and to compare the LLM judge’s output to that of human judges (audit_judge_agreement.py). Finally, I structured the repository for public release on GitHub, performed GPU verified runs on RoboFAC, undertook the blind human evaluation and compiled the final results and limitations of the system.

## Quick start

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the Kaggle notebook (`notebooks/01_kaggle_robofac_baseline_qlora.ipynb`) with a GPU enabled (for example, T4/P100). Verify that real RoboFAC records load before reporting metrics. The evaluation JSONL format is documented below.

Run deterministic evaluation:

```bash
python src/evaluate_robofac.py \
  --input runs/predictions_qlora.jsonl \
  --output-dir runs/qlora_eval \
  --disable-llm-judge
```

Optionally add Gemini LLM-as-a-Judge scores. Set `GEMINI_API_KEY` before running:

```bash
python src/evaluate_robofac.py \
  --input runs/predictions_qlora.jsonl \
  --output-dir runs/qlora_eval \
  --enable-llm-judge \
  --judge-model gemini-3-flash-preview
```

Export a sample stratified by judge score for human auditing:

```bash
python src/audit_judge_agreement.py sample \
  --predictions runs/predictions_qlora.jsonl \
  --judge-details runs/qlora_eval/judge_details.jsonl \
  --out-csv runs/qlora_eval/human_audit_sample.csv \
  --n-samples 50
```

Fill `human_score` with an integer from 1 to 5 (and optionally add `human_notes`), then calculate agreement:

```bash
python src/audit_judge_agreement.py score \
  --audit-csv runs/qlora_eval/human_audit_sample.csv \
  --threshold 4 \
  --output runs/qlora_eval/human_agreement.json
```

The audit export includes judge scores and rationales for comparison, so it is **not blind** to the annotator. If a blinded audit is required, remove or hide the `llm_*` columns while humans score the records. Agreement reports quadratic-weighted 1–5 kappa, binary actionable kappa, Spearman correlation, and mean judge-minus-human score bias.

## Input format

Provide one JSON object per line, with a unique `episode_id`, a `reference`, and a `prediction`:

```json
{
  "episode_id": "episode-001",
  "reference": {
    "failed": true,
    "failure_type": "object_slip",
    "diagnosis": "The object slipped from the gripper during lifting.",
    "recovery": "Regrasp the object and lower it slowly."
  },
  "prediction": {
    "failure_detected": true,
    "failure_type": "object_slip",
    "diagnosis": "The object slipped while being lifted.",
    "recovery": "Regrasp it and lift at a lower speed."
  }
}
```

The evaluator reports failure detection and failure-type classification metrics, plus exact match, token F1, and ROUGE-L F1 for recovery instructions on failed reference episodes only. It also writes status and failure-type confusion-matrix plots and classification reports. Optional batched Gemini/OpenAI-compatible judging scores physical actionability and safety. Evaluation writes `eval_report.json`; LLM judging additionally writes `judge_details.jsonl` and a resumable `judge_cache.jsonl`.

## Key guardrails

- Failed-episode text metrics are reported separately; successful episodes do not inflate recovery scores.
- Cached LLM-as-a-Judge outputs use temperature `0.0` and are keyed to the episode content and model.
- Human/judge agreement is computed only after human scores are entered. Blind auditors must not receive the `llm_*` columns in the exported CSV.
- Offline VQA evaluation does not replace closed-loop physical execution, hardware safety verification, or blind human kappa audits.

## About Me

**Yeasin Arafath** — MSc Computer Technology (Master of Electronic &amp; Information Engineering), Harbin Institute of Technology Shenzhen Graduate School (Shenzhen/China)

[LinkedIn](https://www.linkedin.com/in/yeasin-arafath-shahin/) · yeasinarfatshahinbu@gmail.com

