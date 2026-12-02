"""Install the two official model files locally. The source archive is never redistributed."""
import argparse
import hashlib
from pathlib import Path
import shutil
import tempfile
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parent
WEIGHTS_SHA256 = "e714ed293054cba5eea9c96bd3b6b57880074cd84b3fd00d606cbaf0bee7c5c2"
FILE_ID = "1rp8kdyLPvErw2dTmqtjISRVvQLj6Yzje"
WEIGHTS_URL = f"https://drive.usercontent.google.com/download?export=download&confirm=t&id={FILE_ID}"


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def install_flame(source, target):
    source = Path(source)
    if source.resolve() == target.resolve():
        return
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as out:
        temporary = Path(out.name)
    try:
        if zipfile.is_zipfile(source):
            with zipfile.ZipFile(source) as bundle:
                matches = [f for f in bundle.infolist() if Path(f.filename).name == "generic_model.pkl"
                           and "__MACOSX" not in f.filename]
                if len(matches) != 1:
                    raise ValueError("Select the FLAME 2020 archive containing one generic_model.pkl.")
                with bundle.open(matches[0]) as src, temporary.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
        else:
            if source.suffix.lower() != ".pkl":
                raise ValueError("Use the official FLAME 2020 ZIP or generic_model.pkl.")
            shutil.copyfile(source, temporary)
        if temporary.stat().st_size < 1_000_000:
            raise ValueError("The supplied FLAME model is empty or incomplete.")
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def install_checkpoint(target, source=None):
    if target.is_file() and digest(target) == WEIGHTS_SHA256:
        return
    with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as dst:
        temporary = Path(dst.name)
    try:
        if source:
            shutil.copyfile(source, temporary)
        else:
            print("Downloading pretrained DECA weights from the authors' file...", flush=True)
            with urllib.request.urlopen(WEIGHTS_URL, timeout=100) as src, temporary.open("wb") as out:
                shutil.copyfileobj(src, out, length=1024 * 1024)
        if digest(temporary) != WEIGHTS_SHA256:
            raise ValueError("DECA checkpoint checksum mismatch. Use the original authors' checkpoint.")
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--flame", required=True, type=Path)
    ap.add_argument("--checkpoint", type=Path)
    args = ap.parse_args()
    data = ROOT / "DECA" / "data"
    if not (data / "head_template.obj").is_file():
        raise SystemExit("Run setup.sh first.")
    install_flame(args.flame, data / "generic_model.pkl")
    install_checkpoint(data / "deca_model.tar", args.checkpoint)
    print("Both private model files are in the DECA data folder. Checkpoint SHA-256 verified.")
