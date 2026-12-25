import ast
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
NOTEBOOK_DIR = Path(os.environ.get("GDA_NOTEBOOK_DIR", "/mnt/user-data/uploads"))


def synthetic_panel(n_books=5, per_book=64, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    idx = 0
    for b in range(n_books):
        probs = rng.dirichlet([1, 1, 2, 4, 5])
        for r in range(per_book):
            rows.append({"canonical_row_idx": idx, "item_key": f"genre::work:{1000 + b}",
                         "review_id": f"{rng.integers(0, 2**63):016x}{r:04d}",
                         "rating": int(rng.choice(5, p=probs)) + 1})
            idx += 1
    return pd.DataFrame(rows)


def notebook_functions(notebook_name: str, cell_marker: str, names: list[str], extra_globals: dict) -> dict:
    """Exec selected top-level functions from one cell of an uploaded notebook."""
    path = NOTEBOOK_DIR / notebook_name
    if not path.is_file():
        return {}
    nb = json.loads(path.read_text())
    src = next("".join(c["source"]) for c in nb["cells"] if cell_marker in "".join(c["source"]))
    tree = ast.parse(src)
    wanted = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    module = ast.Module(body=wanted, type_ignores=[])
    namespace = dict(extra_globals)
    exec(compile(module, f"<{notebook_name}>", "exec"), namespace)
    return {name: namespace[name] for name in names if name in namespace}
