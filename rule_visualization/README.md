# Rule Visualization Guide

Use `rule_visualization` to plot the rules from a saved temperature-selection experiment. The tool checks which samples match each rule using the original data, then renders the figures without retraining the models.

## Generate the figures

Follow the [experiment setup](../README.md#run-experiments) with `use_rulecosi=True`. Keep the original dataset and the complete experiment directory under `results/classifier/`, including the rule cache and reproducibility record.

Run the following command from the **repository root** for the Guangzhou example with MLP, XGBoost, and seed 1. Check the seed in your saved results before running the command.

```bash
python -m rule_visualization \
  --results-root ./results/classifier \
  --dataset-group GuangDong_data_reformed \
  --dataset-name guangzhou \
  --discriminator xgboost \
  --backbone mlp \
  --seed 1 \
  --ruleset-tag rulecosi_sc_pc_v1_a0.5b0.01c0.25_selsupp_eq1_strict_complexity \
  --output-dir ./rule_visualization/output/guangzhou_mlp_seed1_sc_pc \
  --dpi 450
```

The output directory contains `rule_matrix_full.png` and `rule_matrix_publication.png`. Both use the same rule display settings, so they may look identical.

## Read the rule matrix

Read the rules in order. A sample follows the first rule whose conditions it satisfies. If none match, the final default rule applies.

- **Use Temp** selects the temperature-aware (TA) forecast. **No Temp** selects the temperature-agnostic (TAg) forecast.
- **Coverage** shows the share of validation or test samples assigned to each rule. A sample counts only toward its first matching rule.
- **Forecast improvement** shows how the selection performs on those samples. Compare validation and test results to see whether the benefit persists on unseen data.

## Adapt the example

| Task | What to change |
| --- | --- |
| Plot another dataset | Set `--dataset-group` to the group in the saved results path and `--dataset-name` to the filename without its extension, e.g., `guangzhou` for `guangzhou.xlsx`. |
| Select another run | Match `--backbone`, `--discriminator`, and `--seed` to the saved run. Copy the full `rulecosi_*` directory name into `--ruleset-tag`. Choose a separate `--output-dir` for each run. |
| Expand specific rules | Append `--show-rules 1 3` using IDs from `rules.csv`. By default, rules 1–4 and the final default rule appear individually. The remaining rules are grouped. |
| Locate moved data | Append `--data-dir /path/to/data/GuangDong_data_reformed --data-file guangzhou.xlsx` to point to the original dataset. |

If the assignment check fails, verify that the data, temperature inputs, load history, and sample weights match the saved experiment. Run `python -m rule_visualization --help` for all options.
