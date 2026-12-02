#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
revision=a11554ae2a2b0f3998cf1fa94dd4db03babb34a2
if [[ ! -d DECA ]]; then
    git clone --quiet https://github.com/yfeng95/DECA.git DECA
    git -C DECA checkout --quiet --detach "$revision"
fi
if [[ "$(git -C DECA rev-parse HEAD)" != "$revision" ]]; then
    echo "The existing DECA checkout has a different revision. Use a fresh project directory." >&2
    exit 1
fi
if ! command -v uv >/dev/null 2>&1; then
    python3 -m pip install --quiet --target .bootstrap uv==0.8.13
    export PATH="$PWD/.bootstrap/bin:$PATH"
fi
if [[ ! -x .venv/bin/python ]]; then
    uv venv --python 3.10.18 .venv
fi
uv pip install --python .venv/bin/python pip==24.3.1 setuptools==75.3.2 wheel==0.45.1
uv pip install --python .venv/bin/python --index-url https://pypi.org/simple \
  --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match \
  --no-build-isolation-package chumpy -r requirements.txt
