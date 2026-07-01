"""Config package init. Sets USE_TF=0 before anything imports transformers or langchain.
The Anaconda TensorFlow on this machine crashes on import, so the libraries are told to
use PyTorch only. See src/__init__.py for the longer note.

It also loads a .env file at the project root (if present) so secrets like HF_TOKEN do
not have to be exported every session and never live inside a source file."""
import os
from pathlib import Path

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")

# load simple KEY=VALUE lines from .env (no extra dependency needed).
# .env is authoritative: it OVERRIDES any value already in the shell, so editing the
# file always takes effect even if you exported an old/stale token earlier.
_envfile = Path(__file__).resolve().parent.parent / ".env"
if _envfile.exists():
    for _line in _envfile.read_text(encoding="utf-8").splitlines():
        _line = _line.strip()
        if _line and not _line.startswith("#") and "=" in _line:
            _k, _v = _line.split("=", 1)
            os.environ[_k.strip()] = _v.strip().strip('"').strip("'")
