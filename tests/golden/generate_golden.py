"""Write the golden reference ``v0_3_0.json`` from whichever ``factor_table`` is importable.

Run it against the original single-file library of version 0.3.0 (see ``cases.py``), never against the
current package: the file is the record of what the code did before the refactor.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import factor_table as ft

sys.path.insert(0, str(Path(__file__).parent))
from cases import run_all  # noqa: E402

if __name__ == "__main__":
    target = Path(__file__).with_name("v0_3_0.json")
    target.write_text(json.dumps({"version": ft.__version__, "outputs": run_all(ft)}, indent=1, sort_keys=True) + "\n")
    print(f"wrote {target} from factor_table {ft.__version__} at {ft.__file__}")
