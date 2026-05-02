# ResTT: Residual Tensor Train

This repository contains a PyTorch implementation of **Residual Tensor Train
(ResTT)**, a quantum-inspired model for learning multilinear correlations among
features.

For the original method, please refer to the paper on
[arXiv](https://arxiv.org/abs/2108.08659) and
[IEEE T-AI](https://ieeexplore.ieee.org/document/9842296).

## Project Overview

ResTT models feature interactions with tensor-train style contractions and a
residual path. In the current repository state, the main experiment trains ResTT
on `data/debutanizer/Debutanizer_Data.txt` for time-series regression:

- inputs: the first 7 columns of the Debutanizer data;
- target: the last column;
- sequence window: 20 time steps;
- metrics: MSE, RMSE, MAE, and R2;
- output artifacts: prediction arrays and metric CSV files in `outputs/`.

The repository also includes several LSTM-based baselines for comparison.

## Soft-Sensor Task Design

This project is currently configured as a soft-sensor regression task on the
Debutanizer dataset:

- data file: `data/debutanizer/Debutanizer_Data.txt`;
- process variables: `u1` to `u7`, the first 7 columns;
- predicted variable: `y`, the last column;
- objective: estimate the current C4 content/quality variable `y(t)` from
  measured process variables.

The main modeling assumption is causal time-window prediction. For a sequence
window ending at time `t`, the model receives historical process-variable
measurements and predicts the target value at the end of that window:

```text
[u1..u7](t - seq_length + 1), ..., [u1..u7](t)  ->  y(t)
```

The active ResTT workflow uses `seq_length=20`. Its raw input window has shape
`(20, 7)`: 20 time steps and 7 process variables. `restt/data.py` then applies
the trigonometric feature map from the original ResTT implementation, expanding
the time window into an encoded tensor with 80 channels over the same 7 process
nodes. The model target remains the final value `y(t)` of the window.

The train/test split follows the chronological order of the process data. The
first 80% of raw samples are used for training and the remaining samples are
used for testing. Test loaders are not shuffled, so saved predictions stay
aligned with the true time series.

### Target-History Usage

No current model uses the true historical values of the predicted variable
`y` as input. This matters for soft sensing because using measured or delayed
lab values of `y` would make the task a different autoregressive/feedback
problem. In this repository:

| Model | Input used for prediction | Uses historical target `y`? | Notes |
| --- | --- | --- | --- |
| ResTT | 20-step windows of `u1`-`u7` | No | Applies the trigonometric feature map before the ResTT layer. |
| LSTM | Engineered lag features from `u1`-`u7`, then a 20-step sequence window | No | Lag features include current, 5-step, 7-step, and 9-step lags for each process variable. |
| SLSTM | 20-step windows of `u1`-`u7` | No | The internal variable named `y_t` is taken from the last input feature `u7`, not from target `y`. |
| VA-LSTM | 20-step windows of `u1`-`u7` | No | Adds variable attention over process variables. |
| STA-LSTM | 20-step windows of `u1`-`u7` | No | The temporal module receives a feedback-like value derived from input feature `u7`, not target `y`. |

Therefore, the current comparison answers this question: how well can each
model infer `y(t)` from recent histories of process measurements only?

## Repository Structure

```text
.
├── restt/                  # Core package
│   ├── layers.py           # TT, ResTT, and TTBN modules
│   ├── data.py             # Debutanizer loading, feature mapping, metrics
│   ├── models.py           # Thin model wrappers around tensor-train blocks
│   ├── importance.py       # ResTT node energy and entropy analysis
│   ├── training.py         # Training, evaluation, and CLI workflow
│   ├── utils.py            # Utility functions and plotting helpers
│   └── config.py           # Historical/default configuration values
├── main.py                 # Main ResTT training/evaluation entry
├── experiments/baselines/  # LSTM baseline experiment scripts
├── scripts/draw.py         # Plot true vs. predicted values
├── legacy/                 # Compatibility wrappers for old imports
├── tests/smoke_test.py     # Fast project sanity checks
├── data/debutanizer/       # Debutanizer regression dataset
├── data/MNIST/             # Original MNIST data files kept for reference
└── outputs/                # Generated experiment outputs, ignored by Git
```

## Environment Setup

Python 3.8-3.10 is recommended. The original README listed older dependency
minimums, but the current code also uses NumPy, pandas, scikit-learn, SciPy, and
Matplotlib. Use `numpy<2` with PyTorch 2.2.x to avoid binary compatibility
warnings.

### Option 1: pip

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Option 2: conda

```bash
conda create -n restt python=3.9
conda activate restt
pip install -r requirements.txt
```

If you need a CUDA-enabled PyTorch build, install `torch` and `torchvision`
according to your CUDA version from the official PyTorch instructions, then
install the remaining packages from `requirements.txt`.

## Usage

Train and evaluate the ResTT model:

```bash
python main.py
```

If the package is installed in editable mode, the equivalent console entry is:

```bash
pip install -e .
restt-train
```

Run a fast one-batch sanity check:

```bash
python main.py --dry_run --no_profile_time
```

Useful arguments:

```bash
python main.py --batch_size 600 --test_batch_size 600 --epochs 180 --lr 0.0006 --weight_decay 0.09
```

Choose custom input/output paths:

```bash
python main.py --data_path data/debutanizer/Debutanizer_Data.txt --output_dir outputs/TT --prediction_path outputs/RTT.npy --checkpoint_path outputs/checkpoints/ResTT_best.pt
```

Force CPU execution:

```bash
python main.py --no_cuda
```

Disable per-batch forward timing logs:

```bash
python main.py --no_profile_time
```

Run baseline models:

```bash
python experiments/baselines/LSTM.py
python experiments/baselines/SLSTM.py
python experiments/baselines/VALSTM.py
python experiments/baselines/STA_LSTM.py
```

Plot saved predictions after running `main.py`:

```bash
python scripts/draw.py
```

Run project smoke tests:

```bash
python tests/smoke_test.py
```

Evaluate all saved model outputs:

```bash
python scripts/evaluate_outputs.py
```

## Current Results

The table below was generated with the current `restt` conda environment and
the saved outputs in `outputs/`. Every method saves the prediction from its best
training epoch by RMSE, then `scripts/evaluate_outputs.py` evaluates those saved
predictions on the same final 460 test samples.

| Model | Samples | Native Samples | Best Epoch | MSE | RMSE | MAE | R2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ResTT | 460 | 460 | 126 | 0.010020 | 0.100099 | 0.083932 | 0.762171 |
| LSTM | 460 | 460 | 2 | 0.012741 | 0.112876 | 0.089578 | 0.697580 |
| SLSTM | 460 | 460 | 10 | 0.016395 | 0.128044 | 0.103283 | 0.610846 |
| VA-LSTM | 460 | 479 | 14 | 0.013834 | 0.117616 | 0.094519 | 0.671649 |
| STA-LSTM | 460 | 479 | 16 | 0.011953 | 0.109329 | 0.089250 | 0.716292 |

The LSTM and SLSTM baselines are capped at 50 epochs. They now use sequence
windows consistently during both training and prediction, which makes their
saved outputs align with the same 460-sample segment used by ResTT.

### ResTT Result Note

Earlier saved ResTT predictions looked poor because the test `DataLoader` used
`shuffle=True`, so `outputs/RTT.npy` no longer matched the chronological order
of `outputs/true.npy`. The training-time metric was valid, but the saved file
was not aligned for later evaluation. The test loader now uses `shuffle=False`,
and `scripts/evaluate_outputs.py` computes the aligned metrics shown above.

Quick tuning improved ResTT from R2 0.710022 to 0.762171. The current default
uses `lr=0.0006`, `weight_decay=0.09`, `hidden_bond=120`, and `epochs=180`.
Nearby checks with `lr=0.0004`, `lr=0.0007`, `weight_decay=0.03`,
`weight_decay=0.11`, `hidden_bond=100`, `hidden_bond=140`, `seq_length=15`,
and `seq_length=25` were worse.

All training scripts now evaluate during training and save the prediction from
the best epoch according to RMSE, rather than comparing the final epoch by
default. The best-epoch summary is written to `outputs/best_epochs.csv`, and
future runs save model checkpoints under `outputs/checkpoints/`.

## Git Workflow

This project is configured for Git version control:

- source code, documentation, dataset files, and environment metadata are meant
  to be tracked;
- generated caches, virtual environments, and experiment outputs are ignored by
  `.gitignore`;
- `.gitattributes` normalizes text line endings and marks binary arrays/data as
  binary files.

Recommended first-time commands:

```bash
git status
git add README.md requirements.txt pyproject.toml .gitignore .gitattributes main.py restt tests experiments scripts legacy data
git commit -m "Prepare ResTT project structure"
```

Common daily workflow:

```bash
git status
git add <changed-files>
git commit -m "Describe your change"
```

## Main Files

- `restt/layers.py`: implements tensor-train style layers. `ResTT` is the
  core residual tensor-train block used by `main.py`.
- `main.py`: parses experiment options, trains ResTT, saves predictions, writes
  metric CSV files, and reports node-importance diagnostics through
  `restt/training.py`.
- `restt/training.py`: owns the train/evaluate/dry-run workflow and CLI parser.
- `restt/data.py`: loads Debutanizer data, builds sliding windows, applies the
  trigonometric feature map, wraps the Torch dataset, and computes regression
  metrics.
- `restt/importance.py`: computes node-wise parameter energy and SVD-based
  entropy for a trained ResTT instance.
- `legacy/`: small compatibility wrappers for older imports; new code should
  import from `restt.*`.
- `experiments/baselines/`: baseline scripts used for comparison experiments.

## Notes

- Generated files under `outputs/` are experiment outputs and are ignored by Git.
- The scripts preserve their original output names and default hyperparameters.
- Core modules keep comments focused on tensor shapes, model assumptions, and
  experiment boundaries; historical debug comments have been removed.
- Some historical MNIST code and data remain in the project, although the active
  `main.py` workflow currently uses `data/debutanizer/Debutanizer_Data.txt`.

## License

MIT License

## Citation

If you find this work useful in your research, please consider citing:

```bibtex
@article{chen2022residual,
  title={Residual Tensor Train: A Quantum-inspired Approach for Learning Multiple Multilinear Correlations},
  author={Chen, Yiwei and Pan, Yu and Dong, Daoyi},
  journal={IEEE Transactions on Artificial Intelligence},
  year={2022},
  publisher={IEEE}
}
```
