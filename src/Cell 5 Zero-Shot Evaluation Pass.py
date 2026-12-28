from qwen_vl_utils import process_vision_info


def run_inference(records, out_jsonl: Path, max_new_tokens: int = 96):
    model.eval()
    rows = []
    with torch.no_grad():
        for rec in records:
            frames = sample_video_frames(rec.get("video_path"), num_frames=NUM_FRAMES)
            content = [{"type": "image", "image": im} for im in frames]
            content.append({"type": "text", "text": build_prompt(rec)})
            messages = [{"role": "user", "content": content}]

            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            image_inputs, video_inputs = process_vision_info(messages)
            inputs = processor(
                text=[text],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt",
            ).to(DEVICE)

            gen_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
            trimmed = gen_ids[:, inputs["input_ids"].shape[1] :]
            pred_text = processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()

            rows.append({
                "id": rec["id"],
                "task": rec["task"],
                "status": rec["status"],
                "failure_type": rec["failure_type"],
                "correction": rec["correction"],
                "pred_text": pred_text,
            })

    out_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    print(f"Saved {len(rows)} predictions -> {out_jsonl}")


run_inference(eval_records, OUT_DIR / "predictions_zeroshot.jsonl")