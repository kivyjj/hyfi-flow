# HyFi-Flow

Research code for generating hybrid financial records that combine a static tabular profile (numerical and categorical fields) with a per-entity time series. A joint encoder maps both modalities into a latent vector, a continuous flow-matching model is trained in that space, and a decoder reconstructs tabular features and sequences from unconditional latent draws.

This README describes the repository as it currently exists. It does not report experimental results or attach a paper citation or license, because those are not provided in the tree.

## Repository layout

```
.
├── main.py                          # main training / evaluation entry
├── config.py                        # dataset schema, paths, and hyperparameters
├── run_scenario_contrast.py         # profile-state contrast evaluation (no weights)
├── hyfi-flow.yml                    # conda environment file
├── hyfi_flow/
│   ├── flow_matching_system.py      # encoder + decoder + flow-matching losses
│   ├── trainer.py                   # training loop, generation, and metric logging
│   ├── utils.py                     # system construction and optional loss-curve plot
│   ├── dependency_behavior_evaluator.py
│   ├── scenario_contrast_evaluator.py
│   ├── data_preprocess/
│   │   ├── hybriddata_preprocessor.py
│   │   └── hybrid_dataset.py
│   └── modules/
│       ├── hybrid_data_encoder.py
│       ├── hybrid_data_decoder.py
│       └── vector_field.py
├── baseline/
│   ├── run_baselines.py             # CTGAN, TVAE, TabDDPM, TimeGAN, FourierFlows, TimeVAE
│   ├── baseline_utils.py
│   ├── evaluate_synthetic_data.py   # fidelity / privacy-style metrics
│   └── evaluate_tstr.py             # TSTR / TRTR utility
├── dataset/input/                   # expected location of tabular + sequence CSVs
├── dataset/output/                  # default save_dir (checkpoints, generated samples)
├── output/                          # default dump path used by baseline_utils
├── baseline/output/                 # default synth directory for scenario contrast
└── results/                         # default destination for some evaluation artifacts
```

Generated CSVs, NumPy arrays, checkpoints, `results/`, and W&B run directories are listed in `.gitignore`. Their presence in a local checkout is not evidence that they are part of a public release.

## Method (as implemented)

1. **Preprocessing.** Tabular numerical columns are standardized (`StandardScaler`, missing values filled with 0). Categorical columns are filled with `"Unknown"`, cast to string, and encoded with `LabelEncoder`. Sequences are grouped by the entity ID, sorted by the time column, standardized per feature, and padded to the maximum length among IDs that appear in both the table and the sequence file. Only those common IDs are kept.
2. **Encoder.** Each numerical feature is projected separately; categorical values are embedded. Sequence steps are linearly projected and given positional encodings. Bidirectional multi-head attention mixes table and sequence tokens, a gate combines the two views, and the result is projected to a latent vector of size `latent_dim`.
3. **Decoder.** The latent vector is decoded to reconstructed numerical features, per-column categorical logits, and a sequence tensor.
4. **Flow matching.** During training, a noise sample `z0` is interpolated toward the encoded latent `z1`. A time-conditioned vector field (`ContinuousVectorField`, residual blocks with AdaLN) is trained with MSE to match `z1 - z0`. A distribution regularizer encourages latent coordinates to have mean 0, standard deviation 1, and weak off-diagonal correlation. The total loss is `1.0 * flow + 5.0 * recon + 0.5 * dist`.
5. **Generation.** Unconditional sampling draws `z ~ N(0, I)` and integrates the learned vector field with a fixed Euler scheme (50 steps in the current generation code), then decodes and inverse-transforms features back to the original scale.

## Requirements

The checked-in environment file is `hyfi-flow.yml`. It specifies Python 3.10, PyTorch (from the `pytorch` and `nvidia` channels), and the following pip packages:

`pandas`, `scikit-learn`, `scipy`, `icecream`, `xlrd`, `tomli-w`, `tomli==2.0.1`, `category_encoders`, `imbalanced-learn`, `kaggle`, `transformers`, `datasets`, `peft==0.9.0`, `ml_collections`, `sdmetrics`, `prdc`, `rdt`, `openpyxl`, `xgboost`, `wandb==0.17.3`, `kaleido`, `torch`, `umap`, `seaborn`

There is no `requirements.txt`. Some modules import packages that are **not** declared in `hyfi-flow.yml`:

- `tqdm` — used by `hyfi_flow/trainer.py`
- `sdv` — used by `baseline/evaluate_synthetic_data.py` and `baseline/run_baselines.py` (the trainer imports the former, so a full training evaluation also needs it)
- `synthcity` — used only by the baseline runners (`run_baselines.py`, `baseline_utils.py`)

Training and `Trainer` construction log to [Weights & Biases](https://wandb.ai) (`wandb.init` in `Trainer.__init__`, project name `HyFi-Flow-Gate-Synthesis_FM`). A CUDA device is used when `torch.cuda.is_available()` is true; otherwise the code falls back to CPU.

`hyfi_flow/utils.py` sets the Matplotlib backend to `TkAgg` at import time. `main.py` imports that module, so a display-capable Matplotlib backend may be required even when you are not plotting.

## Installation

From the repository root:

```bash
conda env create -f hyfi-flow.yml
conda activate hyfi-flow
```

Install any of the undeclared packages above only if you run the code paths that import them. This README does not add a dependency file.

## Data

The code expects a pair of CSV files that share an entity ID column: one static table and one long-format sequence file. `main.py` drops rows with any NA values before preprocessing.

Dataset choice is **not** a command-line flag for training. Edit `config.py` so that the active (uncommented) schema, `dataname`, `data_path_table`, and `data_path_seq` all refer to the same dataset. The file currently has Fannie Mae active; Home Credit and a local private dataset are present as commented blocks.

### Paths used by the current config and evaluation scripts

| `dataname`    | Tabular path                            | Sequence path                            |
| ------------- | --------------------------------------- | ---------------------------------------- |
| `fannie_mae`  | `dataset/input/fannie_mae_tabular.csv`  | `dataset/input/fannie_mae_sequence.csv`  |
| `home_credit` | `dataset/input/home_credit_tabular.csv` | `dataset/input/home_credit_sequence.csv` |
| `private`     | `dataset/input/static.csv`              | `dataset/input/tempo.csv`                |

For Home Credit, `run_scenario_contrast.py` will prefer the 50k subsets `dataset/input/home_credit_tabular_50000.csv` and `dataset/input/home_credit_sequence_50000.csv` when both files exist.

This README does not assert that any of these files may be redistributed. The `private` option points at a local dataset; do not treat those files as public or share them with the code.

### Fannie Mae schema (active default)

Configured in `config.py` and confirmed against the current CSV headers:

- ID: `Loan_Identifier`
- Numerical: `Orig_Interest_Rate`, `Orig_UPB`, `Orig_Loan_Term`, `Orig_LTV`, `Num_Borrowers`, `DTI`, `Borrower_Credit_Score_Orig`
- Categorical: `Channel`, `Servicer_Name`, `First_Time_Home_Buyer_Ind`, `Loan_Purpose`, `Property_Type`, `Property_State`, `Amortization_Type`, `Curr_Loan_Delinq_Status`
- Sequence time column: `Monthly_Rpt_Prd`
- Sequence feature: `Total_Principal_Curr`

`HybridDataPreprocessor` also contains helpers (`preprocess_fmdata`, `preprocess_fmdata_split`) for reading a pipe-delimited Fannie Mae extract and splitting it into tabular and sequence CSVs, optionally subsampling `FANNIE_MAE_SAMPLE_SIZE` loans (default `50000`). The `__main__` block currently calls `preprocess_fmdata_split()`. That function reads `config.FANNIE_MAE_INPUT`, `config.FANNIE_MAE_TABULAR_OUT`, and `config.FANNIE_MAE_SEQUENCE_OUT`, which are **not** defined in the current `config.py`. The script also imports `config` from the repository root, so a shell invocation needs the root on `PYTHONPATH` (for example `PYTHONPATH=. python hyfi_flow/data_preprocess/hybriddata_preprocessor.py`).

### Home Credit schema (commented block in `config.py`)

- ID: `SK_ID_CURR`
- Numerical: `EXT_SOURCE_1`, `EXT_SOURCE_2`, `EXT_SOURCE_3`, `AMT_INCOME_TOTAL`, `AMT_CREDIT`, `AMT_ANNUITY`, `DAYS_BIRTH`, `DAYS_EMPLOYED`, `DAYS_ID_PUBLISH`
- Categorical: `CODE_GENDER`, `FLAG_OWN_CAR`, `FLAG_OWN_REALTY`, `NAME_INCOME_TYPE`, `NAME_EDUCATION_TYPE`, `NAME_FAMILY_STATUS`
- Sequence time column: `MONTHS_BALANCE`
- Sequence features: `AMT_BALANCE`, `AMT_CREDIT_LIMIT_ACTUAL`, `AMT_DRAWINGS_ATM_CURRENT`, `AMT_DRAWINGS_CURRENT`, `AMT_PAYMENT_TOTAL_CURRENT`, `CNT_DRAWINGS_CURRENT`, `SK_DPD`

## Configuration

All model and training hyperparameters live in the `Config` dataclass in `config.py`. Current defaults include:

| Setting         | Default            |
| --------------- | ------------------ |
| `latent_dim`    | 256                |
| `d_model`       | 256                |
| `hidden_dim`    | 512                |
| `num_heads`     | 8                  |
| `num_blocks`    | 8                  |
| `dropout`       | 0.1                |
| `batch_size`    | 64                 |
| `learning_rate` | 1e-3               |
| `weight_decay`  | 1e-5               |
| `epochs`        | 60                 |
| `num_samples`   | 1000               |
| `save_dir`      | `dataset/output`   |

The training loop in `Trainer.train` iterates `range(config.epochs + 1)` (epochs 0 through `epochs` inclusive). The optimizer is AdamW with a cosine annealing scheduler and gradient clipping at norm 1.0. The train/validation split in `main.py` is 80/20, with `set_seed(42)`.

**Training caveat.** `FlowMatchingSystem.forward` reads `config.DATASET_LOSS_WEIGHTS` to weight numerical, categorical, and sequence reconstruction terms. That attribute is not defined on the current `Config` class, so a training forward pass will raise `AttributeError` until the attribute exists or the call site is changed. This README does not modify the code.

## Training and generation

Run commands from the repository root unless noted otherwise.

```bash
python main.py
```

As checked in, `main.py` currently:

1. Loads the table and sequence CSVs from `config.py`, drops NA rows, and builds the system.
2. Constructs a `Trainer` (this calls `wandb.init`).
3. Leaves `trainer.train(...)` commented out, so it does **not** train.
4. If `dataset/output/checkpoints/best_model_fm.pt` exists, loads it.
5. Runs `trainer.validate_dependency_behavior(...)`.

To train, uncomment the following line in `main.py`:

```python
trainer.train(train_loader, val_loader, all_dataloader)
```

When training finishes, the trainer reloads the best validation checkpoint if present, writes generated samples, analyzes the latent space, and runs the synthesis / TSTR evaluation. New best checkpoints are written to:

```
dataset/output/checkpoints/best_model.pt
```

Generated samples from `Trainer.generate_and_save` are written to:

```
dataset/output/generated_data/tabular_epoch{epoch}_{timestamp}.csv
dataset/output/generated_data/sequence_epoch{epoch}_{timestamp}.npy
```

Note the name mismatch: the saver uses `best_model.pt`, while `main.py` loads `best_model_fm.pt`. If you rely on the checked-in load path, the file must exist under that name.

## Evaluation

### Synthesis and TSTR (after training)

`Trainer.evaluate` / `evaluate_generation` compare real and generated tables and sequences using `baseline/evaluate_synthetic_data.py` and `baseline/evaluate_tstr.py`. Reported quantities include:

- Categorical total variation distance (TVD)
- SDMetrics column-shape and pair-trend scores (tabular only)
- Sequence autocorrelation MAE
- Cross-modal correlation difference (logged as BDHD)
- Joint diversity ratio
- Distance-to-closest-record (DCR) and nearest-neighbor distance ratio (NNDR)
- TSTR vs TRTR with XGBoost: macro F1 when `is_categorical_target` is true, otherwise R²; utility retention is TSTR / TRTR

The default Fannie Mae config sets `is_categorical_target = False` and `target_col_idx = 1` (the second numerical column, `Orig_UPB`).

### Dependency-behavior validation (needs model weights)

`DependencyBehaviorEvaluator` perturbs each numerical profile feature over a sigma grid, decodes the resulting sequences, and writes:

- `results/dependency_validation_summary.csv`
- `results/what_if_sensitivity_1x2.pdf`

This is the path currently invoked by `python main.py`.

### Profile-state contrast (no model weights)

This protocol compares matched-group outcome gaps on real data with the same protocol on unconditionally generated samples. The implementation states that it does not claim individual longitudinal evolution or causal effects.

```bash
python run_scenario_contrast.py --dataname fannie_mae
python run_scenario_contrast.py --dataname home_credit --max_real_n 30000
python run_scenario_contrast.py --dataname private
```

If `--dataname` is omitted, the script uses `config.dataname` when it can be imported, otherwise `fannie_mae`.

Other flags:

| Flag               | Default                         | Meaning |
| ------------------ | ------------------------------- | ------- |
| `--max_real_n`     | unset                           | subsample the merged real frame |
| `--skip_noise`     | false                           | skip the noise-floor check |
| `--skip_null`      | false                           | skip the null / shuffled-profile check |
| `--n_noise_splits` | 5                               | number of noise-floor splits |
| `--save_dir`       | `results/scenario_contrast`     | output directory |
| `--baseline_dir`   | `baseline/output`               | look for `{model}_{numerical,categorical,sequential}` triples |
| `--output_dir`     | `output`                        | look for `synthetic_{numerical,categorical,sequential}` |
| `--generated_dir`  | `dataset/output/generated_data` | look for `tabular_epoch*.csv` + `sequence_epoch*.npy` |

Scenarios are pre-registered per dataset in `hyfi_flow/scenario_contrast_evaluator.py` and skipped when a required column is missing. Outputs include `scenario_contrast_{dataname}.csv`, optional dose and noise-floor CSVs, and `scenario_delta_bars_{dataname}.png`.

## Baselines

```bash
python baseline/run_baselines.py
```

The script uses the same `config.py` data paths, then trains and evaluates, in order: CTGAN, TVAE, TabDDPM (3,000 iterations), TimeGAN, FourierFlows, and TimeVAE (Synthcity time-series plugins, 200 iterations). SDV table models use `config.epochs`. Results are logged to W&B.

`save_mixed_data_to_csv` writes `{prefix}_numerical.csv`, `{prefix}_categorical.csv`, and `{prefix}_sequential.npy` to `./output` **relative to the current working directory**. `run_scenario_contrast.py` looks in `baseline/output` by default. If you need those dumps to be picked up automatically, run the baseline script so that files land in `baseline/output`, or pass `--baseline_dir` / `--output_dir` accordingly.

## Optional training-curve figure

The `__main__` block of `hyfi_flow/utils.py` reads exported W&B CSVs from `config.wandb_csv_path` (`./dataset/input/wandb/` by default) and writes `training_dynamics_3x4.pdf`. The expected filenames are `hc_*`, `fm_*`, and `pv_*` loss CSVs. Because the script imports `config` from the repository root, run it with the root on `PYTHONPATH`, for example `PYTHONPATH=. python hyfi_flow/utils.py`.

## Citation and license

No license file and no citation / bibliography file are present in this repository. Do not assume a license or a paper reference that is not checked in.
