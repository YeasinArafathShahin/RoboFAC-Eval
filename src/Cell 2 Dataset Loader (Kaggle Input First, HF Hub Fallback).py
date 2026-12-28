OUT_DIR = Path("/kaggle/working/robofac_run")
OUT_DIR.mkdir(parents=True, exist_ok=True)

MAX_EVAL_SAMPLES = 150     # Increase for full run
MAX_TRAIN_SAMPLES = 200    # Keep small on T4 for smoke tests; set 0 to skip training
NUM_FRAMES = 4             # 4-6 frames keeps T4 VRAM safe
MODEL_ID = "Qwen/Qwen2-VL-2B-Instruct"  #


def find_local_robofac_records(limit: int = 500):
    candidates = glob.glob("/kaggle/input/**/*.json", recursive=True) + glob.glob(
        "/kaggle/input/**/*.jsonl", recursive=True
    )
    records = []
    for path in sorted(candidates):
        p = Path(path)
        if p.name.startswith("dataset_info") or "config" in p.name.lower():
            continue
        try:
            if p.suffix == ".jsonl":
                rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
            else:
                data = json.loads(p.read_text(encoding="utf-8"))
                rows = data if isinstance(data, list) else data.get("data", data.get("samples", []))
            if not isinstance(rows, list):
                continue
            for i, r in enumerate(rows):
                if not isinstance(r, dict):
                    continue
                q = r.get("question") or r.get("prompt") or "Did the robot succeed or fail, and how should it recover?"
                ans = r.get("answer") or r.get("response") or ""
                if not ans and isinstance(r.get("conversations"), list) and len(r["conversations"]) >= 2:
                    q = r["conversations"][0].get("value", q)
                    ans = r["conversations"][1].get("value", "")
                status = str(r.get("status", "fail" if "fail" in ans.lower() or "error" in ans.lower() else "success")).lower()
                ftype = str(r.get("failure_type", "missed_grasp" if status == "fail" else "none")).lower()
                records.append({
                    "id": str(r.get("id", f"{p.stem}_{i}")),
                    "task": str(r.get("task", p.parent.name)),
                    "status": "success" if "success" in status else "fail",
                    "failure_type": ftype,
                    "correction": str(r.get("correction", ans)),
                    "question": str(q),
                    "answer": str(ans),
                    "video_path": r.get("video") or r.get("video_path"),
                })
                if len(records) >= limit:
                    return records
        except Exception:
            continue
    return records


def load_robofac_subset(limit: int = 350):
    records = find_local_robofac_records(limit=limit)
    if records:
        print(f"Loaded {len(records)} records from /kaggle/input")
        return records

    # Fallback: pull small metadata/JSON entries from MINT-SJTU/RoboFAC-dataset
    try:
        from huggingface_hub import HfApi, hf_hub_download
        api = HfApi()
        files = [f for f in api.list_repo_files("MINT-SJTU/RoboFAC-dataset", repo_type="dataset") if f.endswith(".json")]
        for f in files[:3]:
            local_json = hf_hub_download("MINT-SJTU/RoboFAC-dataset", filename=f, repo_type="dataset")
            data = json.loads(Path(local_json).read_text(encoding="utf-8"))
            rows = data if isinstance(data, list) else data.get("data", [])
            for i, r in enumerate(rows[: limit // max(1, len(files[:3]))]):
                if isinstance(r, dict):
                    records.append({
                        "id": str(r.get("id", f"hf_{i}")),
                        "task": str(r.get("task", Path(f).stem)),
                        "status": str(r.get("status", "fail")).lower(),
                        "failure_type": str(r.get("failure_type", "missed_grasp")).lower(),
                        "correction": str(r.get("correction", r.get("answer", "Retry grasp with lower z-height."))),
                        "question": str(r.get("question", "Diagnose the manipulation failure and propose recovery.")),
                        "answer": str(r.get("answer", "Status: fail | Failure Type: missed_grasp | Correction: Retry grasp.")),
                        "video_path": None,
                    })
        if records:
            print(f"Loaded {len(records)} records from Hugging Face RoboFAC-dataset")
            return records
    except Exception as exc:
        print(f"HF fallback note: {exc}")

    # Last-resort offline smoke-test fixture (clearly non-real)
    print("Using synthetic offline smoke-test rows (replace with RoboFAC input for real results).")
    return [
        {
            "id": f"smoke_{i:03d}",
            "task": "pick_and_place",
            "status": "fail" if i % 3 != 0 else "success",
            "failure_type": "missed_grasp" if i % 3 == 1 else ("dropped_object" if i % 3 == 2 else "none"),
            "correction": "Lower gripper by 2cm, center over object, and close jaws." if i % 3 != 0 else "No correction needed.",
            "question": "Did the robot succeed or fail, and what correction is needed?",
            "answer": "Status: fail | Failure Type: missed_grasp | Correction: Lower gripper by 2cm and retry.",
            "video_path": None,
        }
        for i in range(40)
    ]


all_records = load_robofac_subset(limit=MAX_TRAIN_SAMPLES + MAX_EVAL_SAMPLES)
train_records = all_records[:MAX_TRAIN_SAMPLES]
eval_records = all_records[MAX_TRAIN_SAMPLES : MAX_TRAIN_SAMPLES + MAX_EVAL_SAMPLES] or all_records[:20]
print(f"Train: {len(train_records)} | Eval: {len(eval_records)}")