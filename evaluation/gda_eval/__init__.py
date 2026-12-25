"""Per-run evaluation for the Goodreads RLDA replicate study.

Ported from notebook 03 (variant-run evaluation). Each training run is scored on its
own against a frozen evaluation panel; nothing about one run's scores depends on
which other runs exist. Group comparisons read the stored per-run tables.
"""

__version__ = "1.1.0"
METRIC_CODE_VERSION = "gda_eval_metrics_v1"
