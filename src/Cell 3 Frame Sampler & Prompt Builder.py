from PIL import Image, ImageDraw


def sample_video_frames(video_path, num_frames: int = 4):
    if video_path and Path(video_path).exists():
        try:
            from decord import VideoReader, cpu
            vr = VideoReader(str(video_path), ctx=cpu(0))
            n = len(vr)
            if n > 0:
                idxs = np.linspace(0, n - 1, min(num_frames, n), dtype=int)
                return [Image.fromarray(f) for f in vr.get_batch(idxs).asnumpy()]
        except Exception:
            pass
    # Placeholder frame when running metadata-only JSON slices on Kaggle
    frames = []
    for k in range(num_frames):
        img = Image.new("RGB", (224, 224), color=(30 + k * 15, 40, 60))
        d = ImageDraw.Draw(img)
        d.text((14, 100), f"RoboFAC Frame {k+1}/{num_frames}", fill=(230, 230, 230))
        frames.append(img)
    return frames


def build_prompt(rec: dict) -> str:
    return (
        f"Task: {rec['task']}\n"
        f"Question: {rec['question']}\n"
        "Reply strictly as: Status: <success|fail> | Failure Type: <none|missed_grasp|dropped_object|collision|wrong_object|step_omission|misaligned_placement|other> | Correction: <short actionable robot instruction>"
    )