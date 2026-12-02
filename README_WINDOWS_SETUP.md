# DECA project — Windows CPU setup

This folder contains the project files and the two original photographs extracted from the personal DECA notebook.

## Host configuration

- Windows 11
- Python 3.10.11 (official python.org installer)
- Existing virtual environment: `.venv`
- CPU-only PyTorch 2.5.1 and torchvision 0.20.1
- No CUDA or GPU acceleration

## 1. Prerequisites

Open PowerShell in the project root. Check:

```powershell
py -3.10 --version
uv --version
git --version
.\\.venv\\Scripts\\python.exe --version
```

If Git is missing, install Git for Windows, restart VS Code and check `git --version` again.

## 2. Install DECA and Python dependencies

Run:

```powershell
.\\setup_windows.ps1
```

The script checks out the official DECA repository at commit `a11554ae2a2b0f3998cf1fa94dd4db03babb34a2`, installs CPU-only PyTorch from the official PyTorch CPU wheel index, installs the remaining pinned dependencies, and verifies that `torch.version.cuda` is `None` and `torch.cuda.is_available()` is `False`.

## 3. Obtain the model assets

The FLAME 2020 model is subject to its own licence. Obtain `FLAME2020.zip` or `generic_model.pkl` from the official FLAME portal after accepting the applicable terms:

https://flame.is.tue.mpg.de/download.php

Then install the licensed FLAME file and the official DECA checkpoint:

```powershell
.\\.venv\\Scripts\\python.exe assets.py --flame "C:\\path\\to\\FLAME2020.zip"
```

The script verifies the DECA checkpoint SHA-256 before accepting it. Model weights and licensed FLAME files are excluded from Git.

## 4. Run both photographs independently

```powershell
.\\.venv\\Scripts\\python.exe assignment.py --host-label "Windows 11 CPU"
```

The frontal and profile photographs are processed as separate single-image inputs. A failed profile run must remain documented as a failure; it must not be presented as a successful profile reconstruction.

## 5. Outputs

The run creates a timestamped folder under `runs/` containing:
- `DECA_submission/GitHub/` — source code, README, logs and labelled screenshots for the GitHub repository
- `DECA_submission/ORTUS/` — original photographs and labelled result images for ORTUS
- `DECA_submission/Private/` — OBJ meshes, metadata and the interactive viewer

Do not publish the original photographs, FLAME model or checkpoint in a public repository unless you have the relevant rights and permission.
