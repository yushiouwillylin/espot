"""Run the CPU test suite without pytest:  PYTHONPATH=. python tests/run_tests.py

Set GDA_EVAL_NOTEBOOK=/path/to/03_goodreads_variant_run_evaluation.ipynb to include the
notebook-parity test (it executes the notebook's own helper functions).
"""

import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("GDA_EVAL_TABLE_FALLBACK", "pickle")

from tests import test_features_logic, test_parity_notebook, test_pipeline_cpu  # noqa: E402


def main():
    test_parity_notebook.run()
    test_features_logic.run()
    tmp, _ = test_pipeline_cpu.run()
    shutil.rmtree(tmp, ignore_errors=True)
    print("all tests passed")


if __name__ == "__main__":
    main()
