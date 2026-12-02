$ErrorActionPreference = "Stop"
Set-Location -LiteralPath $PSScriptRoot

$revision = "a11554ae2a2b0f3998cf1fa94dd4db03babb34a2"
$repo = Join-Path $PSScriptRoot "DECA"
$python = Join-Path $PSScriptRoot ".venv\\Scripts\\python.exe"

if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    throw "Git is not installed or is not on PATH. Install Git for Windows, restart VS Code, then rerun this script."
}
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    throw "uv is not available in this terminal. Restart VS Code and run uv --version."
}
if (-not (Test-Path -LiteralPath $python)) {
    throw "The project virtual environment is missing. Create it with: py -3.10 -m venv .venv"
}

$pythonVersion = (& $python --version 2>&1).ToString()
Write-Host "Using $pythonVersion at $python"

if (-not (Test-Path -LiteralPath (Join-Path $repo ".git"))) {
    Write-Host "Cloning official DECA repository..."
    & git clone --quiet https://github.com/yfeng95/DECA.git $repo
    if ($LASTEXITCODE -ne 0) { throw "git clone failed with exit code $LASTEXITCODE" }
}

Write-Host "Checking out pinned official revision..."
& git -C $repo checkout --quiet --detach $revision
if ($LASTEXITCODE -ne 0) { throw "git checkout failed with exit code $LASTEXITCODE" }

$actualRevision = (& git -C $repo rev-parse HEAD).Trim()
if ($LASTEXITCODE -ne 0 -or $actualRevision -ne $revision) {
    throw "The DECA repository revision does not match the expected commit."
}
Write-Host "Official DECA revision verified: $actualRevision"

Write-Host "Installing packaging tools and pinned NumPy..."
& uv pip install --python $python pip==24.3.1 setuptools==75.3.2 wheel==0.45.1 numpy==1.23.5
if ($LASTEXITCODE -ne 0) { throw "Installing packaging tools or NumPy failed." }

Write-Host "Installing PyTorch CPU wheels..."
& uv pip install --python $python `
    --index-url https://pypi.org/simple `
    --extra-index-url https://download.pytorch.org/whl/cpu `
    --index-strategy unsafe-best-match `
    torch==2.5.1+cpu torchvision==0.20.1+cpu
if ($LASTEXITCODE -ne 0) { throw "Installing CPU-only PyTorch failed." }

Write-Host "Installing remaining DECA dependencies. This may take several minutes..."
& uv pip install --python $python `
    --index-url https://pypi.org/simple `
    --no-build-isolation-package chumpy `
    -r (Join-Path $PSScriptRoot "requirements.txt")
if ($LASTEXITCODE -ne 0) { throw "Installing the remaining DECA dependencies failed." }

Write-Host "Verifying CPU-only PyTorch and core dependencies..."
$verifyCode = @'
import sys
import torch
import torchvision
import numpy
import scipy
import numba

print("Python:", sys.version.split()[0])
print("PyTorch:", torch.__version__)
print("Torchvision:", torchvision.__version__)
print("NumPy:", numpy.__version__)
print("SciPy:", scipy.__version__)
print("Numba:", numba.__version__)
print("CUDA build:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())
assert torch.__version__ == "2.5.1+cpu"
assert torchvision.__version__ == "0.20.1+cpu"
assert torch.version.cuda is None
assert not torch.cuda.is_available()
'@
$verifyFile = Join-Path $env:TEMP ("deca_verify_" + [guid]::NewGuid().ToString() + ".py")
Set-Content -LiteralPath $verifyFile -Value $verifyCode -Encoding UTF8
& $python $verifyFile
$verifyExit = $LASTEXITCODE
Remove-Item -LiteralPath $verifyFile -ErrorAction SilentlyContinue
if ($verifyExit -ne 0) { throw "The Python dependency verification failed." }

Write-Host "`nDECA source and CPU environment are ready."
