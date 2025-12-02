# run_paligemma_action_single_frame_clean.py
# ------------------------------------------------------------
# PaliGemma Pedestrian ACTION Prediction
#
# Task:
# Given ONE image showing a pedestrian (with red bounding box), predict:
#   → Will this pedestrian BEGIN crossing the road within the next 30 frames
#     AFTER THE END OF THE 16-FRAME CLIP?
#
# - Only behavior-tagged pedestrians ('b' in pid)
# - 16-frame clips with stride
# - Tail clips padded by repeating last frame
# - Stop creating clips once the last frame is already crossing
# ------------------------------------------------------------

from transformers import AutoProcessor, PaliGemmaForConditionalGeneration
from PIL import Image, ImageDraw
import torch, os, json, pandas as pd
from tqdm import tqdm
from contextlib import nullcontext
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix


# ---------------- CONFIG ----------------
HF_TOKEN = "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"  # or use os.environ.get("HF_TOKEN")
MODEL_NAME = "google/paligemma-3b-mix-224"
BASE = "/home/docker_user/paligemma/JAAD-JAAD_2.0"

DB_PATH = os.path.join(BASE, "intention_db.json")
OUT_IMG_DIR = os.path.join(BASE, "verify_inputs_single_frame")
RESULTS_PATH = os.path.join(BASE, "answer_0322.xlsx")

VIDEO_FILTER = "video_0277"   # set to None to use all videos, or a single "video_xxxx"

FRAMES_PER_CLIP = 16
CLIP_STRIDE = 4
CENTER_INDEX = 7  # 8th frame (0-based)
STOP_AT_ALREADY_CROSSING = True

os.makedirs(OUT_IMG_DIR, exist_ok=True)

# ------------------------------------------------------------
# Helpers
# ------------------------------------------------------------

def draw_red_box(image, bbox, width=3):
    img = image.copy()
    if bbox and len(bbox) == 4:
        draw = ImageDraw.Draw(img)
        draw.rectangle(bbox, outline="red", width=width)
    return img

def load_center_frame(frame_row):
    path = frame_row.get("image_path")
    bbox = frame_row.get("bbox")

    if not path or not os.path.isfile(path):
        return None

    img = Image.open(path).convert("RGB")
    img = draw_red_box(img, bbox)
    return img

def is_already_crossing(frame):
    # we use the binary field from the DB
    try:
        return bool(int(frame.get("is_crossing_now", 0)))
    except Exception:
        return False

# ------------------------------------------------------------
# Prompt Builder
# ------------------------------------------------------------

def build_prompt(frame):
    look = str(frame.get("look", "unknown")).replace("_", " ")
    action = str(frame.get("action", "unknown")).replace("_", " ")

    return (
        "<image><bos>"
        "This image shows a pedestrian highlighted with a red bounding box. "
        f"The pedestrian is currently {action} and is {look}. "
        "The ego vehicle is the camera car observing this road scene. "
        "Will this pedestrian start crossing the road within the next 30 to 60 frames after this clip ends? "
        "Answer with only one word: Yes or No."
    )

# ------------------------------------------------------------
# Clip builder (with tail padding)
# ------------------------------------------------------------

def build_clips(entry):
    """
    Build 16-frame windows over this pedestrian track, with stride CLIP_STRIDE.
    - If not enough frames remain at the end, we pad by repeating the last frame.
    - If STOP_AT_ALREADY_CROSSING is True, we stop once the last frame
      of a clip is already crossing.
    """
    frames = entry.get("frames", [])
    clips = []
    n = len(frames)
    if n == 0:
        return clips

    # Sliding windows while we have at least FRAMES_PER_CLIP frames
    end = FRAMES_PER_CLIP - 1
    while end < n:
        start = end - (FRAMES_PER_CLIP - 1)
        clip = frames[start:end + 1]

        if len(clip) == FRAMES_PER_CLIP:
            clips.append(clip)

            # if last frame is already crossing, stop making any new clips
            if STOP_AT_ALREADY_CROSSING and is_already_crossing(clip[-1]):
                return clips

        end += CLIP_STRIDE

    # Tail clip: ensure we also use last part of the track
    last_frame_in_clips = clips[-1][-1] if clips else None
    last_frame_track = frames[-1]

    # If we haven't used the very last frame as end of a clip yet
    if (last_frame_in_clips is None) or (last_frame_in_clips["frame"] != last_frame_track["frame"]):

        # If last frame itself is already crossing and we obey STOP_AT_ALREADY_CROSSING,
        # we skip adding a tail clip that ends on a crossing frame.
        if STOP_AT_ALREADY_CROSSING and is_already_crossing(last_frame_track):
            return clips

        tail = frames[max(0, n - FRAMES_PER_CLIP):]

        # pad by repeating the last frame if needed
        while len(tail) < FRAMES_PER_CLIP:
            tail.append(tail[-1])

        clips.append(tail)

    return clips

# ------------------------------------------------------------
# Robust model output parsing
# ------------------------------------------------------------

def parse_yes_no(decoded: str) -> str:
    """
    Robustly extract Yes/No from the model's decoded string.
    Example:
      "... answer only: yes or no\nno"  --> "No"
    Strategy:
      - normalize
      - scan tokens from the END and take the last 'yes' or 'no'
    """
    text = decoded.lower().strip()
    # replace punctuation with spaces to isolate tokens
    for ch in [".", ",", "?", "!", "\n", "\t"]:
        text = text.replace(ch, " ")
    tokens = [t for t in text.split(" ") if t]

    last = None
    for tok in reversed(tokens):
        if tok in ("yes", "no"):
            last = tok
            break

    if last == "yes":
        return "Yes"
    if last == "no":
        return "No"
    return "Unknown"

# ------------------------------------------------------------
# Main
# ------------------------------------------------------------

def main():
    # ---- setup model ----
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"✅ Device: {device}")

    model = PaliGemmaForConditionalGeneration.from_pretrained(
        MODEL_NAME,
        token=HF_TOKEN
    ).to(device)

    if device == "cuda":
        model = model.half()

    processor = AutoProcessor.from_pretrained(MODEL_NAME, token=HF_TOKEN)

    autocast_ctx = (
        torch.autocast(device_type="cuda", dtype=torch.float16)
        if device == "cuda"
        else nullcontext()
    )

    # ---- load DB ----
    db = json.load(open(DB_PATH, "r"))

    # Filter to chosen video(s)
    entries = [e for e in db if not VIDEO_FILTER or e["video_id"] == VIDEO_FILTER]

    if not entries:
        print("⚠️ No DB entries matched VIDEO_FILTER. Try setting VIDEO_FILTER = None.")
        return

    results = []

    for entry in tqdm(entries, desc="Pedestrians"):
        pid = str(entry.get("ped_id", ""))

        # Safety: DB already filtered to behavior-tagged, but we keep this
        if "b" not in pid:
            continue

        clips = build_clips(entry)
        if not clips:
            print(f"⚠️ {entry['video_id']}/{pid}: no valid clips (too short or stopped at crossing).")
            continue

        for idx, clip in enumerate(clips):
            if len(clip) < FRAMES_PER_CLIP:
                # should not happen because we pad, but guard anyway
                continue

            center = clip[CENTER_INDEX]
            last_frame = clip[-1]

            img = load_center_frame(center)
            if img is None:
                continue

            # ✅ Ground truth: does the pedestrian start crossing within 30 frames
            # AFTER THE END OF THIS CLIP?
            # This is stored as future_cross for the last frame of the clip.
            gt = int(last_frame.get("future_cross", 0))
            gt_label = "Yes" if gt == 1 else "No"

            prompt = build_prompt(center)

            inputs = processor(
                text=[prompt],
                images=[img],
                return_tensors="pt",
                padding=True
            ).to(device)

            with torch.no_grad():
                with autocast_ctx:
                    output = model.generate(
                        **inputs,
                        max_new_tokens=8,
                        do_sample=False
                    )
                    decoded = processor.tokenizer.decode(
                        output[0],
                        skip_special_tokens=True
                    ).strip()

            model_answer = parse_yes_no(decoded)
            correct = (model_answer == gt_label)

            img_name = f"{entry['video_id']}__{pid}__clip{idx}.png"
            img_path = os.path.join(OUT_IMG_DIR, img_name)
            img.save(img_path)

            results.append({
                "video_id": entry["video_id"],
                "ped_id": pid,
                "clip_index": idx,
                "frame_index_center": center.get("frame"),
                "frame_index_last": last_frame.get("frame"),
                "model_raw_text": decoded,
                "model_output": model_answer,
                "ground_truth": gt_label,
                "correct": correct,
                "image_path": img_path,
            })

    if not results:
        print("⚠️ No results produced (results list is empty). Check VIDEO_FILTER and STOP_AT_ALREADY_CROSSING.")
        return

    df = pd.DataFrame(results).sort_values(["video_id", "ped_id", "clip_index"])
    df.to_excel(RESULTS_PATH, index=False)

    # ---------------- METRICS ----------------

    # Convert Yes/No to binary
    y_true = df["ground_truth"].map({"Yes": 1, "No": 0})
    y_pred = df["model_output"].map({"Yes": 1, "No": 0})

    # Remove rows where model answered "Unknown"
    valid_mask = y_pred.notna()
    y_true = y_true[valid_mask]
    y_pred = y_pred[valid_mask]

    accuracy = (y_true == y_pred).mean()
    precision = precision_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()

    print("\n========= MODEL PERFORMANCE =========")
    print(f"Accuracy : {accuracy * 100:.2f}%")
    print(f"Precision: {precision:.3f}")
    print(f"Recall   : {recall:.3f}")
    print(f"F1-score : {f1:.3f}")

    print("\nConfusion Matrix:")
    print(f"TP: {tp}  FP: {fp}")
    print(f"FN: {fn}  TN: {tn}")

    print(f"\n✅ Results saved to {RESULTS_PATH}")
    print(f"🖼️ Images saved to {OUT_IMG_DIR}")


if __name__ == "__main__":
    main()
