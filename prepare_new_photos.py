"""Create a fresh reference for the two new photographs without modifying the originals."""
import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path
import shutil

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
# Approximate manual annotations on the 1056 x 1408 previews of this specific pair.
# They are not detector outputs and are not calibrated geometric measurements.
ANNOTATIONS = {
    "frontal": {"square": [150, 440, 910, 1200], "marks": {
        "outer_eye_left": [323, 647], "outer_eye_right": [714, 650],
        "nose_left": [458, 796], "nose_right": [582, 797],
        "mouth_left": [424, 918], "mouth_right": [617, 918], "chin": [531, 1076]}},
    "profile": {"square": [100, 350, 950, 1200], "facing": "left", "marks": {
        "bridge": [335, 635], "nose_tip": [234, 729],
        "upper_lip": [273, 825], "lower_lip": [282, 867], "chin": [275, 988]}}
}


def prepare(paths, detector=None):
    records = {}
    for role, path in paths.items():
        with Image.open(path) as src:
            fmt = src.format
            photo = ImageOps.exif_transpose(src).convert("RGB")
        w, h = photo.size
        if abs(w / h - 0.75) > 0.015:
            raise ValueError(f"{role}: expected the same 3:4 composition as the supplied image.")
        scale = np.array([w / 1056, h / 1408])
        spec = ANNOTATIONS[role]
        l, t, r, b = spec["square"]
        center = np.array([(l + r) / 2, (t + b) / 2]) * scale
        side = min(round((r - l) * scale[0]), w, h)
        x = max(0, min(w - side, round(center[0] - side / 2)))
        y = max(0, min(h - side, round(center[1] - side / 2)))
        rec = {"file": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
               "size": [w, h], "format": fmt, "manual_square": [x, y, x + side, y + side],
               "marks": {k: np.rint(np.array(v) * scale).astype(int).tolist() for k, v in spec["marks"].items()}}
        if "facing" in spec:
            rec["facing"] = spec["facing"]
        photo.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
        rec["working_size"] = list(photo.size)
        if detector is not None:
            try:
                pts = detector.get_landmarks(np.asarray(photo))
                if pts is None or len(pts) != 1:
                    raise ValueError(f"detected {0 if pts is None else len(pts)} faces")
                points = np.asarray(pts[0], dtype=float)
                if points.shape != (68, 2) or not np.isfinite(points).all():
                    raise ValueError("invalid landmark shape or non-finite landmarks")
                rec["landmarks_1024"] = points.tolist()
                rec["detection"] = "FAN returned 68 finite points for one face"
            except Exception as exc:
                rec["detection"] = f"FAN failed: {exc}; manual square fallback"
        else:
            rec["detection"] = "FAN unavailable; manual square fallback"
        records[role] = rec
        print(f"{role}: {path.name}, {w} x {h}, {rec['detection']}", flush=True)
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--frontal", type=Path, default=ROOT / "originals/frontal_new.webp")
    p.add_argument("--profile", type=Path, default=ROOT / "originals/profile_new.webp")
    args = p.parse_args()
    paths = {"frontal": args.frontal.resolve(), "profile": args.profile.resolve()}
    for role, path in paths.items():
        if path.parent != ROOT / "originals" or not path.is_file():
            raise SystemExit(f"Place the {role} photograph in the originals directory: {path}")
    if paths["frontal"] == paths["profile"]:
        raise SystemExit("The two photographs must be distinct.")
    detector = None
    try:
        import torch
        import face_alignment
        torch.set_num_threads(2)
        kind = getattr(face_alignment.LandmarksType, "TWO_D", None)
        if kind is None:
            kind = face_alignment.LandmarksType._2D
        detector = face_alignment.FaceAlignment(kind, device="cpu", flip_input=False)
    except Exception as exc:
        print(f"FAN initialization failed: {exc}. Using documented manual crops.", flush=True)
    records = prepare(paths, detector)
    reference = ROOT / "reference.json"
    if reference.is_file():
        backup = ROOT / "working" / "reference_backups"
        backup.mkdir(parents=True, exist_ok=True)
        shutil.copy2(reference, backup / (datetime.now().strftime("%Y%m%d-%H%M%S-%f") + ".json"))
    temp = reference.with_suffix(".json.tmp")
    temp.write_text(json.dumps(records, indent=2), encoding="utf-8")
    temp.replace(reference)
    print("New reference.json saved. Previous runs and model files were not changed.")


if __name__ == "__main__":
    main()
