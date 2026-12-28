# RoboFAC-Eval

**Multimodal Robotic Failure Detection, Diagnosis, and Actionable Recovery Auditing**

RoboFAC-Eval is a research repository for evaluating multimodal robotic failure analysis systems. It provides a baseline QLoRA training notebook and reproducible scripts for measuring failure detection, diagnosis quality, actionable recovery quality, and agreement between automated judges.

## Repository layout

```text
robofac-failure-audit/
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   └── 01_kaggle_robofac_baseline_qlora.ipynb
├── src/
│   ├── evaluate_robofac.py
│   └── audit_judge_agreement.py
├── configs/
│   └── eval_config.json
├── paper_assets/
│   ├── tables/
│   └── figures/
└── docs/
    └── 26SF51036RoboFAC lab Assignment.md
```

## Quick start

Create an environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run the evaluation entry point:

```bash
python src/evaluate_robofac.py --config configs/eval_config.json
```

Audit agreement between judge outputs:

```bash
python src/audit_judge_agreement.py --config configs/eval_config.json
```

The scripts currently provide a configuration-driven evaluation scaffold. Replace the placeholder data loaders and metric implementations with project-specific dataset and model integrations.

## Evaluation goals

- Detect when a robotic task failed.
- Diagnose the failure mode and relevant evidence.
- Propose actionable, safe recovery steps.
- Measure judge-to-human and judge-to-judge agreement.
- Preserve reproducible evaluation configuration and outputs.

## Notebooks

`notebooks/01_kaggle_robofac_baseline_qlora.ipynb` contains the baseline Kaggle QLoRA workflow entry point.

## License

Add a license before distributing or publishing derived datasets and model outputs.
