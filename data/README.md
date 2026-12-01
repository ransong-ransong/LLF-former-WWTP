# Dataset documentation

## Dalate Banner WWTP

- Coverage: 2022-01-01 00:00 through 2024-12-31 23:00, local plant time. `split.json` defines the chronological partitions by their original hourly positions.
- Targets, in array order: effluent COD, total nitrogen, total phosphorus, and ammonia nitrogen. Concentrations use mg/L.
- Inputs: influent flow, COD, and ammonia nitrogen, effluent flow, minimum/mean/maximum effluent pH, and the four effluent targets. Flow uses m³/h, and pH is dimensionless. See the input array order in `split.json`.
- `14变量原始数据副本.csv` is the extracted source record used by the data preparation stage. `异常标签表.csv`, `人工复核追加标签.csv`, and `清洗规则配置.json` record the screening inputs and review additions.
- `hourly_original_numeric.parquet` contains hourly numeric records before application of the quality flags. `hourly_before.parquet` contains screened observations, with missing or rejected target readings flagged by missing values. `hourly_after_v2.parquet` contains the causally filled input series. `original_observation_mask.parquet` and `fill_method_v2.parquet` distinguish observed and filled values.
- `origins/` records zero-based forecast-origin offsets. Training origins depend on input history length, and validation and test origins are shared. The forecast begins one hour after its origin. `scalers/` contains the fitted input and target normalization settings from training.

## Eastern China A²/O WWTP

- `data.csv` is the [published processed dataset](https://github.com/DantEzio/Koopman_AAO_Dynamic/blob/main/data.csv) accompanying [Tian et al. (2023)](https://doi.org/10.3390/w15101960). It has 50,001 records on a five-minute grid.
- The hourly extracts select records at exact clock hours. The seven-variable extract uses shared influent flow, COD, and ammonia nitrogen, and effluent COD, TN, TP, and ammonia nitrogen. Influent flow is converted to m³/h. `split.json` contains the variable correspondence, row positions, and cohort sizes.
- The second-plant training code fits its scalers on that plant's training records. Measurement availability in the published file reflects the preprocessing applied by the original data authors.

