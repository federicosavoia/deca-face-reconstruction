"""Reconstruct both photos independently, render their OBJ files and assemble the submission."""
import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
import zipfile

import numpy as np
from PIL import Image

from assets import ROOT
from preprocess import make_working_image
from report import write_readme, defence
from views import capture_error, frontal_comparison, mesh_info, profile_check, render_views, transform_xy, interactive_viewer

SOURCE_FILES = ("setup.sh", "setup_windows.ps1", "README_WINDOWS_SETUP.md", "requirements.txt", "assets.py", "preprocess.py", "cpu_renderer.py",
                "run_demo.py", "views.py", "report.py", "assignment.py", "prepare_new_photos.py", "reference.json", ".gitignore")
REVISION = "a11554ae2a2b0f3998cf1fa94dd4db03babb34a2"


def environment(host):
    names = ("torch", "torchvision", "numpy")
    details = {n: importlib.metadata.version(n) for n in names}
    details.update(host=host, python=platform.python_version(), cpu=platform.machine())
    proc = Path("/proc/cpuinfo")
    if proc.is_file():
        for line in proc.read_text().splitlines():
            if line.startswith("model name"):
                details["cpu"] = line.partition(":")[2].strip()
                break
    else:
        details["cpu"] = platform.processor() or platform.machine()
    details["operating_system"] = platform.platform()
    return details


def fit(role, original, record, work, evidence):
    attempts = []
    geometry = None
    original_to_work = None
    final_method = "No mesh was exported"
    modes = [("landmarks", False), ("manual", True)] if "landmarks_1024" in record else [("manual", True)]
    for name, manual in modes:
        log_name = f"{role}_{name}.log"
        log = evidence / log_name
        step = work / role / name
        step.mkdir(parents=True, exist_ok=True)
        output = step / "outputs"
        attempt = {"name": name, "log_name": log_name}
        attempts.append(attempt)
        try:
            image, auto, method, trans = make_working_image(original, role, record, step / "inputs", manual)
            command = [sys.executable, "-u", "run_demo.py", "--image", str(image.relative_to(ROOT)),
                       "--out", str(output.relative_to(ROOT)), "--crop", "landmarks" if auto else "manual"]
            with log.open("w", encoding="utf-8") as stream:
                stream.write(f"Input: {record['file']}\nSHA-256: {record['sha256']}\nCrop: {method}\n")
                stream.write("Command: " + subprocess.list2cmdline([sys.executable] + command[1:]) + "\n")
                stream.write("Official demo: cpu, standard rasterizer with CPU backend, saveObj=True, saveImages=True, saveKpt=True, render_orig=False, useTex=False\n")
                stream.flush()
                process = subprocess.run(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, env={**os.environ, "PYTHONIOENCODING": "utf-8"})
            if process.returncode:
                raise RuntimeError(f"DECA exited with status {process.returncode}")
            info = mesh_info(output / role, role)
            attempt["status"] = "mesh exported and re-opened"
            geometry, original_to_work, final_method = info, trans, method
            print(f"{role}: saved {role}_detail.obj", flush=True)
            break
        except Exception as exc:
            with log.open("a", encoding="utf-8") as out:
                out.write("\n" + str(exc) + "\n")
            lines = log.read_text(encoding="utf-8", errors="replace").strip().splitlines()
            why = next((line for line in reversed(lines) if "Error:" in line or "Exception:" in line), lines[-1])
            attempt.update(status="failed", error=why)
            print(f"{role} ({name}): {why}", flush=True)
    value = {"ok": geometry is not None, "method": final_method, "attempts": attempts}
    if geometry is not None:
        value["counts"] = geometry["counts"]
        if "landmarks_1024" in record:
            work_dim = np.array(record.get("working_size", [576, 1024]))
            factor = work_dim / np.array(record["size"])
            fan_original = (np.array(record["landmarks_1024"]) + 0.5) / factor - 0.5
            fan_crop = transform_xy(fan_original, geometry["meta"]["work_to_crop"] @ original_to_work)
            predicted = (geometry["meta"]["landmarks_crop"] + 1) * 112
            value["residual"] = float(np.median(np.linalg.norm(predicted - fan_crop, axis=1)))
    return value, geometry, original_to_work


def run(host):
    reference = json.loads((ROOT / "reference.json").read_text())
    revision = subprocess.check_output(["git", "-C", str(ROOT / "DECA"), "rev-parse", "HEAD"], text=True).strip()
    if revision != REVISION:
        raise ValueError("Unexpected upstream revision. Run setup.sh in a fresh directory.")
    for role, record in reference.items():
        path = ROOT / "originals" / record["file"]
        if not path.is_file():
            raise FileNotFoundError(f"Missing original {path.name}")
    folder = ROOT / "runs"
    folder.mkdir(exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%SZ")
    work = Path(tempfile.mkdtemp(prefix=run_id + "-", dir=folder))
    bundle = work / "DECA_submission"
    github, ortus, private = bundle / "GitHub", bundle / "ORTUS", bundle / "Private"
    evidence, figures = github / "evidence", github / "figures"
    for p in (evidence, figures, ortus, private):
        p.mkdir(parents=True, exist_ok=True)
    for name in SOURCE_FILES:
        shutil.copy2(ROOT / name, github / name)
    env = environment(host)
    freeze = subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
    (evidence / "environment.txt").write_text(json.dumps(env, indent=2) + "\n\n" + freeze)
    outcomes, geometries, transforms = {}, {}, {}
    for role, record in reference.items():
        original = ROOT / "originals" / record["file"]
        shutil.copy2(original, ortus / record["file"])
        result, info, affine = fit(role, original, record, work, evidence)
        outcomes[role] = result
        if info is not None:
            geometries[role] = info
            transforms[role] = affine
        else:
            capture_error(evidence / result["attempts"][-1]["log_name"], figures / f"{role}_input_error.png", role)
        shutil.copytree(work / role, private / role)
    fr, side_errors = {}, {}
    if geometries:
        viewer_dir = private / "Viewer"
        viewer_dir.mkdir()
        interactive_viewer(geometries, viewer_dir / "Visore_3D.html")
        scale = 800 * 0.81 / max(g["span"] for g in geometries.values())
        for role, info in geometries.items():
            raw_side = render_views(info, role, scale, figures, reference["profile"]["facing"])
            profile = ROOT / "originals" / reference["profile"]["file"]
            side_errors[role] = profile_check(info, raw_side, scale, reference["profile"], profile,
                                              private / f"{role}_mesh_vs_real_profile.png", role)
        if "frontal" in geometries:
            fr = frontal_comparison(geometries["frontal"], reference["frontal"], transforms["frontal"])
    for f in figures.glob("*.png"):
        shutil.copy2(f, ortus / f.name)
    write_readme(github / "README.md", revision, reference, env, outcomes, fr, side_errors)
    (private / "measurements.json").write_text(json.dumps({"outcomes": outcomes, "frontal_widths": fr,
                                                           "profile_offsets": side_errors},indent=2))
    (private / "Difesa_e_consegna.md").write_text(defence(outcomes, side_errors), encoding="utf-8")
    directions = ("Upload the two original photograph files and these labelled PNGs separately to ORTUS. "
                  "Create your own GitHub repository, upload the contents of the GitHub folder, give the lecturer access "
                  "and paste that repository link into ORTUS. Keep the Private folder and your personal notebook for yourself.\n")
    (bundle / "Submission.txt").write_text(directions)
    for role in reference:
        for ext in (["front_view.png", "side_view.png"] if outcomes[role]["ok"] else ["error.png"]):
            with Image.open(ortus / f"{role}_input_{ext}") as pic:
                pic.verify()
    finished = outcomes["frontal"]["ok"]
    archive = work / ("DECA_ORTUS_GitHub.zip" if finished else "DECA_diagnostic_incomplete.zip")
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=5) as z:
        for file in sorted(bundle.rglob("*")):
            if file.is_file():
                z.write(file, file.relative_to(bundle))
    with zipfile.ZipFile(archive) as z:
        if z.testzip() is not None:
            raise OSError("Unusable result archive")
    receipt = {"archive":str(archive), "bundle":str(bundle), "frontal_ok":finished, "profile_ok":outcomes["profile"]["ok"]}
    (ROOT / "last_run.json").write_text(json.dumps(receipt))
    print("Archive:", archive, flush=True)
    return finished


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--host-label", default="Linux CPU")
    a = p.parse_args()
    sys.exit(0 if run(a.host_label) else 2)
