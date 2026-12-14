#!/usr/bin/env bash
set -euo pipefail
PYTHON_BIN="${TRAIN20B_PYTHON:-python3}"
"$PYTHON_BIN" - <<'PY'
import sys
if sys.version_info[:2] != (3,12):
    raise SystemExit('Load a Python 3.12 module, set it in cluster.local.json, and retry (NumPy 2.5 requires Python >=3.12).')
PY
"$PYTHON_BIN" -m venv .venv-ice
.venv-ice/bin/python -m pip install --upgrade pip
.venv-ice/bin/python -m pip install 'torch==2.14.1' --index-url https://download.pytorch.org/whl/cu126
.venv-ice/bin/python -m pip install -r training20b/requirements-ice.txt
.venv-ice/bin/python -m pip check
.venv-ice/bin/python -m nltk.downloader -d assets/nltk_data punkt_tab
.venv-ice/bin/python -m unittest discover -s training20b/tests -v
mkdir -p environment
.venv-ice/bin/python -m pip freeze > environment/installed.txt
.venv-ice/bin/python - <<'PY'
import json,platform,torch
from pathlib import Path
Path('environment/setup.json').write_text(json.dumps({'python':platform.python_version(),'torch':torch.__version__,'cuda_runtime':torch.version.cuda},indent=2))
print('Environment installed and CPU tests passed. GPU qualification is still required.')
PY
