# LLF-former for wastewater effluent forecasting

Reproduction materials for **LLF-former: A Multi-Output Framework for 24-h Wastewater Effluent Forecasting with Pollutant-Specific Temporal Routing**.

## Contents

| Path | Contents |
| --- | --- |
| `data/main/` | Dalate Banner WWTP hourly observations, quality-control labels, causal input fills, fixed chronological partitions, forecast origins, and training scalers |
| `data/east_china/` | Tian et al. published data, hourly extracts, seven-variable mapping, and independent plant partitions |
| `configs/` | Fixed model configurations, seeds, and sensitivity grid |
| `train.py` | Training, ablations, Persistence, and per-horizon evaluation |
| `WWTP_V2_72_8_20_Causal/` | Original model and experiment code |
| `analysis/original/` | Original analysis and figure scripts, including attribution, lag perturbation, load stratification, and paired tests |

See [data/README.md](data/README.md) for the data dictionary and source details. The archive contains the original analysis code and expects the corresponding predictions or intermediate artifacts to be regenerated. Some original scripts use paths from the original workstation. The portable training entry point uses repository-relative paths.

## Run experiments

The original environment used Python 3.12.3, PyTorch 2.6.0, and CUDA 12.4. Install PyTorch first and then the other dependencies.

```sh
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

A CUDA GPU is recommended for full training. Use `--device cpu` for CPU execution.

```sh
python train.py --check --model all
python train.py --plant east_china --check --model all
python train.py --model LLF-former --seed 42
python train.py --model all
python train.py --plant east_china --model all
```

When a seed is omitted, full runs use seeds 2, 12, 22, 32, and 42. Persistence is deterministic and is evaluated once per plant. The independent test partition is evaluated after selecting the checkpoint by validation masked MSE. The output directory defaults to `outputs/` and is ignored by Git.

For component ablations, pass `--model wo_Lag`, `--model wo_FreDF`, `--model wo_Linear`, or `--model Shared_Lag_Routing`. For the primary-plant sensitivity grid, run LLF-former with `--frequency`, `--linear-weight-decay`, and `--lags`, and specify a distinct `--output` directory for each combination. Report per-target scores at each horizon, average across the selected horizons within each seed, and then calculate the mean and sample standard deviation across seeds. nRMSE is normalized by the training-set standard deviation of the corresponding target.

Third-party baseline code retains its upstream attribution and license files. The external plant data can be cited as Tian et al. (2023), *Water*, 15(10), 1960, [doi:10.3390/w15101960](https://doi.org/10.3390/w15101960).

