# Rethinking the Role of Temperature in Load Forecasting Through Interpretable Sample-Level Selection

Research code for studying the role of temperature in load forecasting, with a focus on selecting when to use temperature forecasts and explaining that selection with interpretable rules.

The main workflow trains two forecasting models: a restricted model (R) without future temperature and an unrestricted model (U) with future temperature. An XGBoost or Random Forest discriminator learns to select between their predictions. RuleCOSI then extracts an ordered decision list to explain the selection behavior. The repository also includes independent forecasting baselines.

There are three main entry points:

| Entry point | Purpose |
| --- | --- |
| [`main.ipynb`](main.ipynb) | Run and inspect one experiment, check a configuration, and debug the workflow interactively. |
| [`run_experiments.py`](run_experiments.py) | Run large-scale experiments across datasets, models, discriminators, and random seeds. |
| [`rule_visualization/__main__.py`](rule_visualization/__main__.py) | Visualize previously extracted rules as PNG figures. Run it with `python -m rule_visualization`. |

## Repository Structure

```text
.
├── main.ipynb                    # Single-experiment notebook
├── run_experiments.py            # Batch experiment runner
├── results_summary.ipynb         # Collect classifier results and average across seeds
├── requirements.txt             # Project dependencies
├── dataset.py                   # Data loading, chronological splits, and input windows
├── temperature_inputs.py        # Observed and synthetic forecast temperature inputs
├── trainer.py                   # Forecasting and discriminator training/inference
├── forecast_pipeline.py         # Train or load restricted/unrestricted models
├── discriminator_pipeline.py    # Train or load the temperature-selection discriminator
├── model_registry.py            # Model selection and configuration
├── upstream_cache_identity.py   # Reproducibility settings and cache identities
├── utils.py                     # Metrics, plotting, and shared utilities
├── model/                       # MLP, LSTM, CNN, Transformer, N-BEATSx, and discriminators
├── benchmark/                   # Independent forecasting baselines
│   ├── vanilla/
│   ├── recency_l48/
│   ├── hdd_cdd_bpnn/
│   ├── dflnet/
│   ├── fnn_spline/
│   └── tft/
├── rule_extraction/             # RuleCOSI extraction, simplification, and inference
└── rule_visualization/
    ├── __main__.py              # Visualization command-line entry point
    ├── core.py                  # Load saved rules and validate their sample assignments
    └── plotting.py              # Render rule matrices as PNG images
```

Experiment outputs are created under `results/`, batch logs under `run_large_scale_logs/`, and rule figures under the selected visualization output directory.

## Requirements

Required libraries are listed in `requirements.txt`. Run `pip install -r requirements.txt` to install the dependencies.

## Getting Started

### 1. Prepare the data

Provide the hourly load and temperature tables locally. The source data are not included in this directory. Update the original `/home/user/data/...` paths to match your machine.

The shared data loader accepts CSV and Excel files with these columns:

| Field | Accepted column names |
| --- | --- |
| Timestamp | `Data_Hour`, `Date_Hour`, or `Date` |
| Load | `Load` or `load` |
| Temperature | `Temperature` or `temp` |

Example table layout (shown in CSV notation):

```csv
Data_Hour,Load,Temperature
2021-05-12 00:00:00,1200.0,5.2
2021-05-12 01:00:00,1160.0,4.8
```

The examples below use a file named `guangzhou.xlsx` under a directory named `GuangDong_data_reformed`. Replace `/path/to/data/GuangDong_data_reformed` with its actual location.

Configure the dataset paths and date ranges in the **Arguments and model setup** cell of `main.ipynb` for manual runs, and in the `DATASETS` list of `run_experiments.py` for batch runs. The notebook retains commented dataset configurations for convenient switching.

### 2. Run one experiment with `main.ipynb`

Use the notebook to test a single configuration and inspect its intermediate results before launching a larger experiment grid.

1. Open `main.ipynb` from the repository root and select the Python environment where the dependencies are installed.
2. In **Arguments and model setup**, edit the existing argument defaults to match the example below. Replace the existing definitions rather than adding duplicate arguments.
3. Set the random seed. The first code cell reads the `SEED` environment variable, with a fallback of `42`. For this example, use `SEED=1` when starting the kernel, or change that fallback to `1`.
4. Restart the kernel and run all cells from top to bottom. The first cell configures reproducibility before importing NumPy or PyTorch.

Example: **Guangzhou + MLP + XGBoost + SC-PC rules**.

| Argument | Example value |
| --- | --- |
| `--data_dir` | `/path/to/data/GuangDong_data_reformed` |
| `--sub_data_file` | `guangzhou.xlsx` |
| `--start_date` / `--end_date` | `2021-05-12` / `2024-05-12` |
| `--test_start` / `--test_end` | `2023-05-12` / `2024-05-12` |
| `--model` | `mlp` |
| `--discriminator_model` | `xgboost` |
| `--use_rulecosi` | `True` |
| `--rulecosi_method` | `sequence_consistent+pc` |
| `--save_dir` | `./results` |

Keep the other defaults for this example: seven daily load-history samples, a 24-hour forecast horizon, one predicted time step, no historical-temperature inputs, synthetic forecast temperature with noise variance `1.0`, and unweighted discriminator samples. The pre-test observations are divided into training and validation segments using `--tv_r_train` and `--tv_r_val` (both `0.5` by default). The test temperature input is always synthetic forecast temperature in this workflow.

Select `mlp`, `lstm`, `cnn`, `transformer`, or `nbeatsx` to run the complete R/U → discriminator → rule extraction workflow. The notebook's current model default is `hdd_cdd_bpnn`, an independent baseline, so change it to `mlp` for the example above. Independent baselines skip discriminator training and rule extraction.

The notebook prints the result directory and reports RMSE, MAE, MAPE, and MASE. Selection experiments save results under `results/classifier/`; independent baselines save under `results/benchmark/`. With rule extraction enabled, the matching `rulecosi_*` directory contains the metrics, rule tables, and validation/test rule assignments.

The notebook also accepts argument overrides through the `HPARAMS` environment variable. These overrides take precedence over the edited defaults; clear stale overrides when switching back to manual configuration. The batch runner uses this mechanism to execute the same notebook with different settings.

### 3. Run large-scale experiments with `run_experiments.py`

The batch runner executes `main.ipynb` sequentially for each selected combination of **dataset × forecasting model × discriminator × seed**. Configure the grid in `run_experiments.py`:

| Setting | Controls |
| --- | --- |
| `DATASETS` | Dataset names, local file paths, and date ranges |
| `MODELS` | Forecasting models included in the default grid |
| `DISCRIMINATORS` | XGBoost and/or Random Forest |
| `SEEDS` | Random seeds; currently `[1, 2, 3, 4, 42]` |
| `FIXED_ARGS` | Shared training, temperature, and rule-extraction settings |

After updating the Guangzhou path in `DATASETS`, preview a single run without training:

```bash
python run_experiments.py \
  --datasets guangzhou \
  --models mlp \
  --discriminators xgboost \
  --dry-run --max-runs 1
```

Run one unfinished configuration to check the complete workflow:

```bash
python run_experiments.py \
  --datasets guangzhou \
  --models mlp \
  --discriminators xgboost \
  --max-runs 1
```

Run a larger grid with all configured seeds:

```bash
python run_experiments.py \
  --datasets guangzhou,GEFCom2014-E \
  --models mlp,lstm,cnn,transformer,nbeatsx \
  --discriminators xgboost,random_forest \
  --rulecosi-method sequence_consistent+pc
```

Run independent forecasting baselines:

```bash
python run_experiments.py \
  --datasets guangzhou \
  --models vanilla,recency_l48,hdd_cdd_bpnn,dflnet,fnn_spline,tft
```

Independent baselines run once per dataset/model/seed, without repeating for each discriminator. Their model-specific data and training protocols are implemented under `benchmark/`.

With no command-line filters, `python run_experiments.py` uses the grid defined in the file; the current `MODELS` default contains only `vanilla`. Edit `SEEDS` to choose a different seed list. Use `--help` for all available batch options.

Completed experiments with matching reproducibility records are skipped. Add `--no-skip` to force a complete rerun. Logs are written to `run_large_scale_logs/`. Use `results_summary.ipynb` afterward to collect classifier metrics and average them across seeds.

### 4. Visualize extracted rules

The visualization entry point is `rule_visualization/__main__.py`. Invoke it as a module from the repository root:

```bash
python -m rule_visualization --help
```

First complete a selection experiment with `--use_rulecosi=True`. Keep the generated experiment directory, its rule cache and reproducibility record, and the corresponding raw dataset available. The renderer checks saved rule assignments against reconstructed inputs before drawing the figures.

For the **Guangzhou / MLP / XGBoost / seed 1** example above:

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

Use `--dataset-name` for the data file's stem, such as `guangzhou`, and `--dataset-group` for the group used in the saved result directory. For this dataset, the file stem and batch dataset alias are both `guangzhou`.

The command writes **only two PNG files**:

```text
rule_visualization/output/guangzhou_mlp_seed1_sc_pc/
├── rule_matrix_full.png
└── rule_matrix_publication.png
```

The figure shows the ordered rules, their feature conditions, temperature-use decisions, validation/test coverage, and prediction improvements. Visualization reads existing results; it does not train models or extract rules again.

By default, rule IDs `1 2 3 4` and the final default rule are displayed individually, while other rules are folded. Use `--show-rules` with IDs present in your `rules.csv`, for example `--show-rules 1 3`, to choose which rules to expand. This filter applies to both PNGs, so the two views may be identical with the default settings.

If the raw data have moved, add `--data-dir /path/to/data/GuangDong_data_reformed --data-file guangzhou.xlsx`. To visualize another experiment, match its discriminator, backbone, seed, rule-method tag, and other saved settings. The example assumes the default temperature, history, and sample-weight settings. See [`rule_visualization/README.md`](rule_visualization/README.md) for additional options.
