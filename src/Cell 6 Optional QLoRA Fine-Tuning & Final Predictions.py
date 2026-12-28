if train_records:
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0.01)
    grad_accum = 8
    optimizer.zero_grad()

    for step, rec in enumerate(train_records):
        frames = sample_video_frames(rec.get("video_path"), num_frames=NUM_FRAMES)
        target = (
            f"Status: {rec['status']} | Failure Type: {rec['failure_type']} | "
            f"Correction: {rec['correction'] or rec['answer']}"
        )
        messages = [
            {"role": "user", "content": [{"type": "image", "image": im} for im in frames] + [{"type": "text", "text": build_prompt(rec)}]},
            {"role": "assistant", "content": [{"type": "text", "text": target}]},
        ]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        ).to(DEVICE)

        labels = inputs["input_ids"].clone()
        loss = model(**inputs, labels=labels).loss / grad_accum
        loss.backward()

        if (step + 1) % grad_accum == 0 or (step + 1) == len(train_records):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad()

        if (step + 1) % 25 == 0:
            print(f"Step {step+1}/{len(train_records)} | loss={loss.item() * grad_accum:.4f}")

    adapter_dir = OUT_DIR / "qlora_adapter"
    model.save_pretrained(adapter_dir)
    run_inference(eval_records, OUT_DIR / "predictions_qlora.jsonl")