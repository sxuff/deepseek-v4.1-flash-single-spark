"""Auto-loads tokenizers 1.x compatibility shim for ExLlamaV3 1.7.4 / tabbyAPI when on PYTHONPATH."""

import sys
from pathlib import Path

_scripts_dir = str(Path(__file__).resolve().parent.parent)
if _scripts_dir not in sys.path:
    sys.path.insert(0, _scripts_dir)

try:
    from tokenizers_compat import install_tokenizers_compat

    install_tokenizers_compat()
except Exception:
    pass
