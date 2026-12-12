# Rule extraction

This package contains the project's RuleCOSI extraction and inference code.

| Module | Purpose |
| --- | --- |
| `rulecosi_pipeline.py` | Select extraction methods, manage caches, and export results. |
| `rulecosi_gating.py` | Adapt fitted tree ensembles, predict ordered-rule gates, and export physical conditions. |
| `sequence_consistent_rulecosi.py` | Deterministic ordering and sequence-consistent simplification. |
| `utility_aware_rulecosi.py` | Gain-weighted rule selection. |
| `performance_constrained_rulecosi.py` | Validation-performance-constrained simplification and diagnostics. |

The notebook entry points import the pipeline with:

```python
from rule_extraction.rulecosi_pipeline import run_rulecosi_pipeline
```

The package uses the shared root-level `trainer.py`, `utils.py`, and
`temperature_inputs.py`, and the installed `rulecosi` library. Run notebooks
and batch commands from the project root as before. Model training, dataset
loading, experiment parameters, and output paths retain their existing roles.

Rule matrix rendering remains in `rule_visualization/`. The root-level
`rulecosi_exact_graph.py`, `rulecosi_space_style.py`, and
`cross_backbone_semantics.py` provide post-extraction visualization or analysis.

`_compat.py` lazily maps former top-level module paths to this package for
existing joblib/pickle caches. The project entry points initialize it through
their package imports. In a standalone cache-loading script, import
`rule_extraction` before calling `joblib.load` on an older rule cache.
