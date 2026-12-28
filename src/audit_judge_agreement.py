import argparse
import json
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Audit agreement between automated RoboFAC judges."
    )
    parser.add_argument("--config", default="configs/eval_config.json")
    return parser.parse_args()


def load_config(path):
    with open(path, "r", encoding="utf-8") as handle:
        return json.load(handle)


def main():
    args = parse_args()
    config = load_config(args.config)
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    report = {
        "status": "scaffold",
        "judge_fields": config["judge_fields"],
        "agreement_metrics": ["percent_agreement", "cohens_kappa"],
    }
    report_path = output_dir / "judge_agreement_report.json"
    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)

    print(json.dumps(report, indent=2))
    print(f"Report written to {report_path}")


if __name__ == "__main__":
    main()
