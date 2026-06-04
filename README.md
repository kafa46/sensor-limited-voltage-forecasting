# Sensor-Limited Critical-Bus Voltage Forecasting Benchmark

This repository contains the reproducibility package for the IEEE Access manuscript:

**Sensor-Limited Critical-Bus Voltage Forecasting for Virtual Metering in DER-Rich Distribution Networks**

The package is intended to support code-level reproducibility for the benchmark workflow described in the paper. It includes preprocessing utilities, baseline model definitions, training and inference scripts, metric computation, plotting utilities, and a compact sparse sample dataset.

## Included Components

- `experiments/ieee_access_baselines/`: baseline dataset loader, models, training, inference, and metrics code
- `scripts/`: preprocessing and plotting scripts used for the benchmark workflow
- `figures/`: selected result figures from the manuscript
- `sample_data/`: compact 30-day sparse sample tensors

## Observation Cases

The public sample release follows the observation-case definitions used in the manuscript. The target buses are fixed as 49, 64, and 66 for every case; target-bus voltages are excluded from the input tensors and are used only as supervised targets and evaluation references.

| Case | Sensor nodes | Number of sensors | Role |
|---|---|---:|---|
| `reg_1` | `150r` | 1 | Extreme low-observability ablation |
| `reg_3` | `150r`, `9r`, `25r` | 3 | Regulator-only sparse baseline |
| `pv_3` | `18`, `47`, `54` | 3 | DER-relevant observation-point ablation |
| `reg_pv_6` | `150r`, `9r`, `25r`, `18`, `47`, `54` | 6 | Expanded sparse case with regulator and DER-relevant observations |

The `dense_oracle` case is excluded from the public sample data because it uses all non-target phase-A voltage nodes and is not a practical deployment case. It is treated in the manuscript only as an upper-bound reference for interpreting the sparse cases.

## Sample Dataset Policy

The public sample dataset contains 30 days of phase-A voltage data for the sparse observation cases. Files are provided as uncompressed NumPy arrays for direct loading.

Each sample case directory should contain:

```text
X_train.npy
y_train.npy
X_val.npy
y_val.npy
X_test.npy
y_test.npy
config.yaml
```

The compact sample dataset is intended to let readers verify the tensor format, data loader, training loop, checkpoint generation, and inference workflow at a smaller scale. It is not intended to reproduce the full numerical results, tables, or figures reported in the paper.

## Full Dataset Availability

The full experimental dataset is not distributed directly through GitHub because of storage size and data-sharing constraints. Access to the full dataset may be requested from the corresponding author. Requests will be reviewed for research purpose, data-use scope, and institutional approval before any full-data transfer is made.

## Figure and Analysis Scripts

The plotting and analysis scripts are included for transparency, but the compact sample release does not reproduce the full paper figures by itself. Paper-level figures require the corresponding trained run directories under `runs/`, generated from the full experimental dataset and model configurations.

The plot scripts use release-local paths by default and can be redirected with command-line arguments. For example:

```bash
python scripts/plot_fig4_overall_seed42.py \
  --runs-dir runs \
  --fig-dir figures

python scripts/plot_horizon_wise_mae.py \
  --runs-dir runs \
  --data-dir sample_data \
  --fig-dir figures \
  --summary-dir analysis

python scripts/plot_runtime_accuracy.py \
  --runs-dir runs \
  --fig-dir figures
```

Use these scripts after generating the required run and inference directories. The sample workflow below is intended only to verify data loading, model training, checkpointing, and inference on compact tensors.

## Basic Workflow

The typical workflow is:

```bash
# Train a baseline model on a sample case
python -m experiments.ieee_access_baselines.train \
  --case-dir sample_data/reg_1 \
  --run-dir runs/reg_1_cnn1d_seed42 \
  --model cnn1d \
  --epochs 1 \
  --batch-size 128 \
  --seed 42 \
  --device auto \
  --no-tqdm

# Run inference
python -m experiments.ieee_access_baselines.inference \
  --case-dir sample_data/reg_1 \
  --ckpt runs/reg_1_cnn1d_seed42/best.pt \
  --out-dir runs/reg_1_cnn1d_seed42_infer \
  --model cnn1d \
  --device auto
```

The commands above were smoke-tested on this package. Users can run them from a clean checkout to verify the sample workflow.

Expected training output includes checkpoint and metric files similar to:

```text
saved: runs/reg_1_cnn1d_seed42/best.pt
saved: runs/reg_1_cnn1d_seed42/last.pt
saved: runs/reg_1_cnn1d_seed42/metrics.json
saved: runs/reg_1_cnn1d_seed42/summary.json
```

Expected inference output includes prediction and summary files similar to:

```text
saved: runs/reg_1_cnn1d_seed42_infer/inference_summary.json
saved: runs/reg_1_cnn1d_seed42_infer/pred_test.npy
saved: runs/reg_1_cnn1d_seed42_infer/true_test.npy
```


## Notes

- The manuscript uses a 576-step lookback window, corresponding to 144 h or 6 days.
- The forecast horizon is 96 steps, corresponding to 24 h or 1 day.
- The target buses are 49, 64, and 66.
- The first-stage benchmark uses phase-A voltage magnitude only as the model input.
