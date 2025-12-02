# create_intention_db.py
# Final: builds prompt-ready intention_db.json for JAAD (test split),
# with action-based future-cross labels (no intent).

import os
import re
import json
import xml.etree.ElementTree as ET
from collections import defaultdict
from jaad_data import JAAD

# ---- Tunables ----
SPLIT_FILE = os.path.join("split_ids", "all_videos", "test.txt")
IOU_THRESHOLD = 0.30
DEBUG = False  # set True for extra prints

# ---- Helpers ----
def safe_int(x):
    try:
        return int(x)
    except:
        return None

def safe_float(x):
    try:
        return float(x)
    except:
        return None

def normalize_pid(pid):
    if isinstance(pid, (list, tuple)):
        while isinstance(pid, (list, tuple)) and len(pid) > 0:
            pid = pid[0]
    return str(pid).strip("[]'\" ").lower()

def iou(b1, b2):
    if (not b1) or (not b2):
        return 0.0
    if any(v is None for v in (b1 + b2)):
        return 0.0
    xA = max(b1[0], b2[0])
    yA = max(b1[1], b2[1])
    xB = min(b1[2], b2[2])
    yB = min(b1[3], b2[3])
    inter = max(0.0, xB - xA) * max(0.0, yB - yA)
    if inter <= 0:
        return 0.0
    a1 = max(0.0, b1[2] - b1[0]) * max(0.0, b1[3] - b1[1])
    a2 = max(0.0, b2[2] - b2[0]) * max(0.0, b2[3] - b2[1])
    denom = a1 + a2 - inter
    return inter / denom if denom > 0 else 0.0

def describe_pedestrian(static):
    if not static:
        return "a pedestrian"
    parts = []
    if static.get("age"):
        parts.append(static["age"])
    if static.get("gender"):
        parts.append(static["gender"])
    if static.get("motion_direction"):
        parts.append(f"moving {static['motion_direction'].lower()}")
    if static.get("group_size") and static["group_size"] not in ("0", "1"):
        parts.append(f"in a group of {static['group_size']}")
    return " ".join(parts) if parts else "a pedestrian"

def is_crossing_label(cross_str):
    """
    Convert JAAD 'cross' string to a binary action label.
    We treat:
      - 'crossing', 'cross-left', 'cross-right', etc. as 1
      - 'not-crossing', 'irrelevant', empty, etc. as 0
    """
    if not cross_str:
        return 0
    s = str(cross_str).lower().strip()

    if "irrelevant" in s:
        return 0
    if "not-cross" in s or "not crossing" in s:
        return 0
    if "cross" in s:
        return 1
    return 0

# ---- Parsers ----
def parse_annotations(ann_dir):
    """
    Reads /annotations/*.xml (main files only).
    Produces:
      ann[vid][pid][frame] = { bbox, look, action, cross }
      scene[vid][frame] = [ {label, bbox, attrs} ... ]  # full per-box attrs for IoU fallback
    """
    ann = defaultdict(lambda: defaultdict(dict))
    scene = defaultdict(lambda: defaultdict(list))
    if not os.path.isdir(ann_dir):
        print(f"⚠️ Missing folder: {ann_dir}")
        return ann, scene

    for fname in os.listdir(ann_dir):
        if not fname.endswith(".xml"):
            continue
        if "_appearance" in fname:
            continue
        vid = os.path.splitext(fname)[0]  # video_XXXX
        fpath = os.path.join(ann_dir, fname)
        try:
            root = ET.parse(fpath).getroot()
        except Exception as e:
            print(f"skip annotations {fname}: {e}")
            continue

        for track in root.findall(".//track"):
            label = (track.get("label") or "").lower()
            if label not in ("pedestrian", "ped", "people"):
                continue

            for box in track.findall("box"):
                frame = safe_int(box.get("frame"))
                if frame is None:
                    continue
                bbox = [
                    safe_float(box.get("xtl")),
                    safe_float(box.get("ytl")),
                    safe_float(box.get("xbr")),
                    safe_float(box.get("ybr")),
                ]

                attrs = {}
                for a in box.findall("attribute"):
                    nm = (a.get("name") or "").strip()
                    val = (a.text or "").strip()
                    attrs[nm] = val

                scene[vid][frame].append({
                    "label": label,
                    "bbox": bbox,
                    "attrs": attrs
                })

                pid = normalize_pid(attrs.get("id", "")) if "id" in attrs else None
                if pid:
                    ann[vid][pid][frame] = {
                        "bbox": bbox,
                        "look": attrs.get("look"),
                        "action": attrs.get("action"),
                        "cross": attrs.get("cross"),
                    }

    return ann, scene

def parse_attributes(attr_dir):
    """
    Reads /annotations_attributes/video_XXXX(_attributes).xml
    Keeps: age, gender, motion_direction, group_size, num_lanes
    """
    meta = defaultdict(dict)
    if not os.path.isdir(attr_dir):
        print(f"⚠️ Missing folder: {attr_dir}")
        return meta

    for fname in os.listdir(attr_dir):
        if not fname.endswith(".xml"):
            continue
        m = re.match(r"(video_\d{4})(?:_attributes)?\.xml$", fname)
        if not m:
            continue
        vid = m.group(1)
        fpath = os.path.join(attr_dir, fname)
        try:
            root = ET.parse(fpath).getroot()
        except Exception as e:
            print(f"skip attributes {fname}: {e}")
            continue

        for ped in root.findall(".//pedestrian"):
            pid = normalize_pid(ped.get("id"))
            if not pid:
                continue
            out = {}
            for k in ("age", "gender", "motion_direction", "group_size", "num_lanes"):
                if ped.get(k) is not None:
                    out[k] = ped.get(k)
            meta[vid][pid] = out

    return meta

def parse_vehicle(veh_dir):
    """
    Reads /annotations_vehicle/video_XXXX_vehicle.xml
    Returns veh[vid][frame] = {'action': ...}
    """
    veh = defaultdict(dict)
    if not os.path.isdir(veh_dir):
        print(f"⚠️ Missing folder: {veh_dir}")
        return veh

    for fname in os.listdir(veh_dir):
        if not fname.endswith(".xml"):
            continue
        m = re.match(r"(video_\d{4})_vehicle\.xml$", fname)
        if not m:
            continue
        vid = m.group(1)
        fpath = os.path.join(veh_dir, fname)
        try:
            root = ET.parse(fpath).getroot()
        except Exception as e:
            print(f"skip vehicle {fname}: {e}")
            continue
        for fr in root.findall(".//frame"):
            fid = safe_int(fr.get("id"))
            if fid is None:
                continue
            veh[vid][fid] = {"action": fr.get("action")}
    return veh

def parse_traffic(traf_dir):
    """
    Reads /annotations_traffic/video_XXXX_traffic.xml
    Returns:
      traf[vid][frame] = { 'traffic_light', 'ped_crossing' }
      road_type_by_vid[vid] = 'street' | 'parking_lot' | ...
    """
    traf = defaultdict(dict)
    road_type_by_vid = {}
    if not os.path.isdir(traf_dir):
        print(f"⚠️ Missing folder: {traf_dir}")
        return traf, road_type_by_vid

    for fname in os.listdir(traf_dir):
        if not fname.endswith(".xml"):
            continue
        m = re.match(r"(video_\d{4})_traffic\.xml$", fname)
        if not m:
            continue
        vid = m.group(1)
        fpath = os.path.join(traf_dir, fname)
        try:
            root = ET.parse(fpath).getroot()
        except Exception as e:
            print(f"skip traffic {fname}: {e}")
            continue

        road_type_by_vid[vid] = root.findtext(".//road_type", default="unknown")
        for fr in root.findall(".//frame"):
            fid = safe_int(fr.get("id"))
            if fid is None:
                continue
            traf[vid][fid] = {
                "traffic_light": fr.get("traffic_light", "n/a"),
                "ped_crossing": fr.get("ped_crossing", "0")
            }

    return traf, road_type_by_vid

# ---- Main builder ----
def create_intention_db(base_dir, save_path):
    print("🧩 Building JAAD Action DB (test split)…")

    # Split videos list
    split_path = os.path.join(base_dir, SPLIT_FILE)
    if not os.path.isfile(split_path):
        raise FileNotFoundError(f"Split file not found: {split_path}")
    with open(split_path) as f:
        split_vids = [ln.strip() for ln in f if ln.strip()]

    # Use JAAD API only to get tracks (we ignore its 'intent' field)
    jaad = JAAD(data_path=base_dir)
    seq = jaad.generate_data_trajectory_sequence(
        "test",
        seq_type="intention",
        data_split_type="default"
    )

    # Filter exactly to split vids
    filtered = {"image": [], "pid": [], "bbox": []}
    for i in range(len(seq["image"])):
        imgs = seq["image"][i]
        if not imgs:
            continue
        vid = imgs[0].split("/")[-2]
        if vid in split_vids:
            filtered["image"].append(seq["image"][i])
            filtered["pid"].append(seq["pid"][i])
            filtered["bbox"].append(seq["bbox"][i])
    seq = filtered

    # Side XMLs
    ann, scene = parse_annotations(os.path.join(base_dir, "annotations"))
    attrs = parse_attributes(os.path.join(base_dir, "annotations_attributes"))
    veh = parse_vehicle(os.path.join(base_dir, "annotations_vehicle"))
    traf, roadtype = parse_traffic(os.path.join(base_dir, "annotations_traffic"))

    db = []
    stats = {"pid_exact": 0, "pid_iou": 0, "pid_miss": 0, "veh_miss": 0, "traf_miss": 0}
    WINDOW = 30  # frames before first crossing considered "future cross"

    for i in range(len(seq["image"])):
        frames = seq["image"][i]
        if not frames:
            continue

        vid = frames[0].split("/")[-2]  # video_XXXX
        pid = normalize_pid(seq["pid"][i])

        # Only keep behaviour-tagged pedestrians
        if "b" not in pid:
            continue

        bboxes = seq["bbox"][i]

        ped_static = attrs.get(vid, {}).get(pid, {})
        ped_desc = describe_pedestrian(ped_static)

        veh_frames = veh.get(vid, {})
        traf_frames = traf.get(vid, {})
        road_type = roadtype.get(vid, "unknown")

        ped_ann_all_frames = ann.get(vid, {}).get(pid, {})

        # ---- Find crossing onset in full track ----
        crossing_onset = None
        if ped_ann_all_frames:
            for f in sorted(ped_ann_all_frames.keys()):
                if is_crossing_label(ped_ann_all_frames[f].get("cross")):
                    crossing_onset = f
                    break

        clip_raw = []
        frame_indices = []

        for j, path in enumerate(frames):
            fidx = safe_int(os.path.splitext(os.path.basename(path))[0])
            if fidx is None:
                continue

            frame_indices.append(fidx)

            ann_hit = ped_ann_all_frames.get(fidx)
            if ann_hit:
                stats["pid_exact"] += 1
            else:
                # IoU fallback vs all ped/pedestrian/people boxes this frame
                cand = [
                    o for o in scene.get(vid, {}).get(fidx, [])
                    if o.get("label") in ("pedestrian", "ped", "people")
                ]
                best, best_iou = None, 0.0
                for o in cand:
                    ov = iou(bboxes[j], o.get("bbox"))
                    if ov > best_iou:
                        best_iou, best = ov, o
                if best and best_iou >= IOU_THRESHOLD:
                    attrs_box = best.get("attrs", {})
                    ann_hit = {
                        "bbox": best.get("bbox", bboxes[j]),
                        "look": attrs_box.get("look"),
                        "action": attrs_box.get("action"),
                        "cross": attrs_box.get("cross"),
                    }
                    stats["pid_iou"] += 1
                    if DEBUG:
                        print(f"[IoU {best_iou:.2f}] {vid} pid={pid} frame={fidx}")
                else:
                    stats["pid_miss"] += 1
                    ann_hit = {"bbox": bboxes[j], "look": None, "action": None, "cross": None}

            cross_label = ann_hit.get("cross") or "unknown"
            is_cross_now = is_crossing_label(cross_label)

            v = veh_frames.get(fidx) or veh_frames.get(fidx - 1) or veh_frames.get(fidx + 1)
            t = traf_frames.get(fidx) or traf_frames.get(fidx - 1) or traf_frames.get(fidx + 1)
            if v is None:
                stats["veh_miss"] += 1
            if t is None:
                stats["traf_miss"] += 1

            clip_raw.append({
                "image_path": path,
                "frame": fidx,
                "bbox": ann_hit.get("bbox", bboxes[j]),
                "is_crossing_now": int(is_cross_now),
                "look": ann_hit.get("look") or "unknown",
                "action": ann_hit.get("action") or "unknown",
                "cross_label": cross_label,
                "vehicle_action": (v or {}).get("action", "unknown"),
                "traffic_light": (t or {}).get("traffic_light", "n/a"),
                "ped_crossing": (t or {}).get("ped_crossing", "0"),
                "road_type": road_type
            })

        if not clip_raw:
            continue

        # ---- FUTURE CROSS (relative to crossing onset) ----
        WINDOW_MIN = 30
        WINDOW_MAX = 60

        future_cross_flags = []
        for f_now in frame_indices:

            if crossing_onset is not None and f_now < crossing_onset:
                delta = crossing_onset - f_now

                # ✔️ crossing onset happens inside the 30–60 frame window
                if WINDOW_MIN <= delta <= WINDOW_MAX:
                    will_cross = 1
                else:
                    will_cross = 0
            else:
                will_cross = 0

            future_cross_flags.append(will_cross)


        if DEBUG and any(future_cross_flags):
            print(f"[GT-FUTURE-ACTION] {vid} pid={pid} has {sum(future_cross_flags)} positive frames")

        clip = []
        for idx, frame_row in enumerate(clip_raw):
            frame_row["future_cross"] = int(future_cross_flags[idx])
            clip.append(frame_row)

        gt_future_any = any(future_cross_flags)

        db.append({
            "video_id": vid,
            "ped_id": pid,
            "ground_truth_future_cross": int(gt_future_any),
            "ped_static": ped_static,
            "ped_description": ped_desc,
            "frames": clip
        })

    with open(save_path, "w") as f:
        json.dump(db, f, indent=2)

    print(f"✅ Saved {len(db)} entries → {save_path}")
    print("ℹ️ Stats:", stats)

if __name__ == "__main__":
    base = os.path.dirname(os.path.abspath(__file__))
    out = os.path.join(base, "intention_db.json")
    create_intention_db(base, out)
