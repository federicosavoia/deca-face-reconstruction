"""Reproduce the two assignment crops while keeping the uploaded originals byte-identical."""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from assets import digest


def make_working_image(original, role, record, directory, manual=False):
    if digest(original) != record["sha256"]:
        raise ValueError(f"{role}: the original does not match the photo used for the saved crop and annotations.")
    directory.mkdir(parents=True, exist_ok=True)
    with Image.open(original) as src:
        whole = ImageOps.exif_transpose(src).convert("RGB")
    if whole.size != tuple(record["size"]):
        raise ValueError(f"{role}: original dimensions changed.")
    target = directory / (role + ".png")
    if not manual and "landmarks_1024" in record:
        whole.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
        whole.save(target)
        pts = np.array(record["landmarks_1024"], dtype=float)
        np.savetxt(target.with_suffix(".txt"), pts, fmt="%.5f")
        factors = np.array(whole.size) / np.array(record["size"])
        original_to_work = np.array([[factors[0], 0, (factors[0] - 1) / 2],
                                     [0, factors[1], (factors[1] - 1) / 2], [0, 0, 1]])
        method = f"FAN 68 landmarks on a {whole.width} x {whole.height} RGB copy, followed by the official DECA square crop (1.25) to 224 x 224"
        automatic = True
    else:
        left, top, right, bottom = record["manual_square"]
        whole.crop((left, top, right, bottom)).save(target)
        original_to_work = np.array([[1., 0, -left], [0, 1., -top], [0, 0, 1.]])
        method = f"manual square [{left}, {top}, {right}, {bottom}] in original pixels. DECA resampled it to 224 × 224"
        automatic = False
    return target, automatic, method, original_to_work


def detect_again(originals, output):
    import face_alignment
    import torch

    torch.set_num_threads(2)
    detector = face_alignment.FaceAlignment(face_alignment.LandmarksType.TWO_D, device="cpu", flip_input=False)
    reference = json.loads((Path(__file__).parent / "reference.json").read_text())
    output.mkdir(parents=True, exist_ok=True)
    for role, record in reference.items():
        path = originals / record["file"]
        if digest(path) != record["sha256"]:
            raise ValueError(f"Different {role} input.")
        im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
        im.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
        result = detector.get_landmarks(np.asarray(im))
        if result is None or len(result) != 1:
            print(f"{role}: detector returned {0 if result is None else len(result)} faces")
            continue
        np.savetxt(output / f"{role}_fan.txt", result[0], fmt="%.5f")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--originals", type=Path, default=Path("originals"))
    parser.add_argument("--output", type=Path, default=Path("working/redetection"))
    args = parser.parse_args()
    detect_again(args.originals, args.output)
