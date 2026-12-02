"""Call the official reconstruction demo with a CPU renderer and verified model loading."""
import argparse
from contextlib import ExitStack
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from assets import ROOT, WEIGHTS_SHA256, digest
from cpu_renderer import configure_standard_renderer


def run(image, output, automatic):
    repo = ROOT / "DECA"
    checkpoint = repo / "data/deca_model.tar"
    if not checkpoint.is_file() or digest(checkpoint) != WEIGHTS_SHA256:
        raise ValueError("Missing or different official DECA checkpoint. Run assets.py.")
    if not (repo / "data/generic_model.pkl").is_file():
        raise FileNotFoundError("Place your licensed FLAME 2020 generic_model.pkl in DECA/data.")
    sys.path.insert(0, str(repo))
    from demos import demo_reconstruct as demo
    from decalib import deca as deca_module
    from decalib.datasets import datasets, detectors
    from decalib.utils import util

    torch.set_num_threads(2)
    torch.manual_seed(0)
    torch_loader = torch.load
    original_visualizer = util.tensor_vis_landmarks
    metadata = {}

    def trusted_load(path, *args, **kwargs):
        if isinstance(path, (str, Path)) and Path(path).resolve() == checkpoint.resolve():
            kwargs.update(map_location="cpu", weights_only=False)
        return torch_loader(path, *args, **kwargs)

    def show_landmarks(images, landmarks, *args, **kwargs):
        # The upstream visualizer writes pixel coordinates through a NumPy view.
        # On CPU that view would also overwrite the normalized prediction.
        return original_visualizer(images, landmarks.clone(), *args, **kwargs)

    class SuppliedCrop:
        def run(self, _):
            raise ValueError("FAN sidecar file missing for an automatic crop.")

    class RecordedDataset(datasets.TestData):
        def __getitem__(self, index):
            item = super().__getitem__(index)
            metadata["work_to_crop"] = item["tform"].numpy().copy()
            return item

    class CheckedDECA(deca_module.DECA):
        def _create_model(self, config):
            with patch.object(torch, "load", trusted_load):
                super()._create_model(config)
            for name in ("E_flame", "E_detail", "D_detail"):
                stored = self.checkpoint[name]
                state = getattr(self, name).state_dict()
                for key, tensor in state.items():
                    if key.endswith("num_batches_tracked") and key not in stored:
                        continue
                    if key not in stored or not torch.equal(tensor, stored[key]):
                        raise ValueError(f"Unloaded pretrained parameter {name}.{key}")
                print(f"Verified pretrained tensors in {name}", flush=True)

        def decode(self, code, **kwargs):
            result, visuals = super().decode(code, **kwargs)
            metadata["pose"] = code["pose"][0].detach().numpy().copy()
            metadata["landmarks_world"] = result["landmarks3d_world"][0].detach().numpy().copy()
            metadata["landmarks_crop"] = result["landmarks2d"][0].detach().numpy().copy()
            return result, visuals

    args = SimpleNamespace(inputpath=str(image), savefolder=str(output), device="cpu",
                           detector="fan", iscrop=automatic, sample_step=10, rasterizer_type="standard",
                           render_orig=False, useTex=False, extractTex=True, saveVis=True,
                           saveKpt=True, saveDepth=False, saveObj=True, saveMat=False, saveImages=True)
    with ExitStack() as stack:
        stack.enter_context(patch.object(deca_module, "set_rasterizer", configure_standard_renderer))
        stack.enter_context(patch.object(detectors, "FAN", SuppliedCrop))
        stack.enter_context(patch.object(datasets, "TestData", RecordedDataset))
        stack.enter_context(patch.object(demo, "DECA", CheckedDECA))
        stack.enter_context(patch.object(util, "tensor_vis_landmarks", show_landmarks))
        demo.main(args)
    if not all(np.isfinite(v).all() for v in metadata.values()):
        raise ValueError("The decoder returned non-finite landmarks or pose.")
    np.savez_compressed(output / image.stem / "geometry_metadata.npz", **metadata)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--image", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--crop", choices=["landmarks", "manual"], required=True)
    a = p.parse_args()
    run(a.image, a.out, a.crop == "landmarks")
