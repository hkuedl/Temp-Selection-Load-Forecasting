# Rethinking the Role of Temperature in Load Forecasting Through Interpretable Sample-Level Selection

For each sample, the framework chooses between two load forecasts, one with temperature inputs and one without. The code extracts if–then rules from the classifier to explain these choices.

<p align="center">
  <img src="./framework.webp" alt="Overview of sample-level temperature selection through gain-guided rule learning and complexity-aware rule extraction" width="80%">
</p>

## Setup

Run from the repository root.

```bash
pip install -r requirements.txt
```

The datasets are not included. Provide hourly CSV or Excel files with columns named `Data_Hour`, `Load`, and `Temperature`. Set the file paths and date ranges in `DATASETS` in [run_experiments.py](run_experiments.py).

## Run experiments

This example runs one experiment on the Guangzhou dataset with an MLP forecaster and an XGBoost classifier. For rule extraction, set `use_rulecosi` to `True` in `FIXED_ARGS`.

```bash
python run_experiments.py \
  --datasets guangzhou --models mlp --discriminators xgboost \
  --rulecosi-method sequence_consistent+pc --max-runs 1
```

Remove `--max-runs 1` to run all configured seeds. Use `python run_experiments.py --help` for other options.

For an interactive run, open [main.ipynb](main.ipynb), set the data paths and dates in **Arguments and model setup**, and replace the default baseline with `mlp`, `lstm`, `cnn`, `transformer`, or `nbeatsx`. Set `--use_rulecosi` to `True` to extract rules, then run all cells.

## Results

- Selection results and extracted rules are saved in `results/classifier/`. Baseline results are saved in `results/benchmark/`.
- Use [results_summary.ipynb](results_summary.ipynb) to average classifier metrics across seeds.
- See the [rule visualization guide](rule_visualization/README.md) to generate figures from saved rules. Keep the original data and experiment outputs available.
