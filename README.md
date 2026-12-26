# Project Weather: Multi-City Weather Forecasting, Cross-City Domain Generalization, and Conformal Uncertainty Quantification

This repository contains two independent experimental tracks sharing a common data-processing pipeline across Phoenix, Houston, and Chicago. Both tracks investigate hourly temperature forecasting (`Temperature_C`) at 1-hour, 6-hour, and 24-hour prediction horizons.

## Project Overview

### Project A: Within-City Multi-Horizon Forecasting

**Run ID:** `fe358abb`

Project A investigates multi-horizon temperature forecasting within individual cities.

Key components:
- Forecasting models: Ridge Regression, MLP, Persistence, and Seasonal Naive.
- Prediction horizons: 1 hour, 6 hours, and 24 hours.
- Statistical analysis: Augmented Dickey–Fuller (ADF) tests, Diebold–Mariano (DM) tests, and Ljung–Box tests.
- Uncertainty quantification: 90% Split Conformal Prediction.

### Project B: Cross-City Domain Generalization and Few-Shot Adaptation

**Run ID:** `c4034c2a`

Project B investigates whether forecasting models trained on source cities can generalize to an unseen target city.

Key components:
- Leave-One-City-Out (LOCO) domain generalization.
- Source-only and target-only training strategies.
- Few-shot target adaptation using 5%, 10%, and 20% of the target training period.
- Feature distribution shift analysis.
- Paired 24-hour block bootstrap inference.
- Uncertainty quantification: 90% Conformal Prediction intervals, with calibration strategies matched to each experimental setting. Target-only uses target-domain April residuals; Source-only uses source-domain April residuals; Few-shot uses target-domain April residuals.


## Dataset and Preprocessing

### Dataset

The experiments use hourly weather observations from three U.S. cities:

- Phoenix
- Houston
- Chicago

The dataset covers January 1, 2024, through May 18, 2024, at 19:00.

The variables include:

- `Temperature_C`
- `Humidity_pct`
- `Precipitation_mm`
- `Wind_Speed_kmh`

After timestamp deduplication, hourly resampling, and forward filling with a maximum limit of three consecutive missing values, each city contains 3,332 raw hourly records.

### Chronological Data Splits

The data are divided chronologically to avoid future information leakage.

| Split | Period | Raw Hourly Records (per city) |
|---|---|---:|
| Training | Jan 1 – Mar 31, 2024 | 2,184 |
| Validation / Calibration | Apr 1 – Apr 30, 2024 | 720 |
| Testing | May 1 – May 18, 2024 | 428 |
| **Total raw records** | | **3,332** |

The raw hourly partitions sum to 3,332 records per city; effective modeling sample counts vary by forecast horizon after feature construction and horizon alignment (e.g., 427, 422, and 404 test samples at 1 h, 6 h, and 24 h in Project B).

### Feature Engineering and Scaling

The preprocessing pipeline includes:

- Physical-range checks and data cleaning.
- Training-only 3×IQR outlier thresholds, with precipitation excluded from IQR clipping.
- Lagged features and first differences.
- Rolling statistical features.
- Cyclical time encodings.
- Feature standardization using training data only.

For few-shot adaptation, the scaler is fitted using the source-city training data together with the available target-city training prefix.

## Key Experimental Findings

### Project A: Within-City Forecasting

- Ridge Regression achieved the lowest validation RMSE across all nine city-horizon combinations.
- Ridge significantly outperformed Persistence and Seasonal Naive in all 18 DM comparisons, with p-values below 0.001.
- Ljung–Box tests did not detect statistically significant residual autocorrelation at lags 6 and 24 across the nine Ridge forecasting configurations.
- The 90% Split Conformal Prediction intervals achieved empirical test coverage between 0.8837 and 0.9035.
- The MLP showed weaker generalization performance than Ridge Regression under the current dataset and feature configuration.

### Project B: Cross-City Domain Generalization

#### Source-Only Transfer Performance

Source-only training achieved lower macro-averaged RMSE than target-only training across all three forecasting horizons.

| Horizon | Target-Only RMSE (°C) | Source-Only RMSE (°C) | Difference (Source − Target) (°C) |
|---|---:|---:|---:|
| 1 hour | 2.6932 | 2.6865 | -0.0067 |
| 6 hours | 2.7344 | 2.6962 | -0.0382 |
| 24 hours | 2.8049 | 2.7027 | -0.1022 |

However, statistically significant improvements were observed only for Phoenix at the 6-hour and 24-hour horizons, based on paired 24-hour block bootstrap inference.

#### Feature Distribution Shift

Phoenix exhibited substantially larger feature distribution differences between source and target training data than Houston and Chicago.

The observed shift was consistent with temporal variation in Phoenix's weather conditions during the study period. However, the analysis does not establish a causal relationship between distribution shift and transfer performance.

#### Few-Shot Adaptation

Few-shot adaptation was evaluated using 5%, 10%, and 20% target-city training prefixes.

The results did not demonstrate consistent improvements over source-only transfer. For the 20% adaptation setting, paired bootstrap confidence intervals included zero across all nine city-horizon comparisons.

#### Conformal Coverage

Empirical conformal coverage varied across target cities, prediction horizons, and calibration strategies. These results highlight the importance of calibration-domain selection in cross-city forecasting.

## Key Limitations

- The experiments cover only three cities and approximately four and a half months of observations.
- All 427 one-hour-ahead test samples per city had precipitation greater than 0.1 mm. Therefore, this test set represents rainy conditions only and does not support a dry-versus-rainy performance comparison.
- Project A test-set R² values were close to zero or negative in several configurations. RMSE, MAE, and statistical comparisons should therefore be considered alongside R².
- The MLP was not subjected to extensive hyperparameter optimization.
- Source-only and target-only comparisons are affected by differences in training sample size and domain composition.
- Bootstrap inference is limited to the observed test period and the selected 24-hour block resampling scheme.
- Conformal coverage results are empirical rather than guaranteed finite-sample coverage. Model selection and calibration share the same validation period in Target-only and Source-only settings. Source-only calibration also involves a source-to-target domain shift, while temporal dependence and distribution changes between April and May may affect coverage.
- The interpretation of Phoenix's temporal weather variation is observational rather than causal.

## Repository Structure and Experimental Artifacts

```text
project-weather/
├── README.md
├── Technical_Report.md
├── Weather_A.txt
├── Weather_B.txt
├── code/
│   ├── Weather_A.py
│   └── Weather_B.py
├── Project A/
│   ├── figures/
│   └── results/
└── Project B/
    ├── figures/
    └── results/
```

### Documentation and Logs

- `README.md` — Repository overview, key results, limitations, and reproducibility notes.
- `Technical_Report.md` — Integrated technical report covering both experimental tracks, methodology, statistical analysis, results, and limitations.
- `Weather_A.txt` — Recorded test/run log for Project A.
- `Weather_B.txt` — Recorded test/run log for Project B.

### Code

- `code/Weather_A.py` — Experiment script for Project A.
- `code/Weather_B.py` — Experiment script for Project B.

### Project A Figures (`Project A/figures/`)

- `Project A/figures/*_time_series.png`
- `Project A/figures/multistep_rmse_comparison.png`
- `Project A/figures/*_h1_prediction_residual.png`

### Project B Figures (`Project B/figures/`)

- `Project B/figures/loco_generalization_comparison.png`
- `Project B/figures/shift_vs_degradation.png`
- `Project B/figures/fewshot_learning_curve.png`
- `Project B/figures/Chicago_h{1,6,24}_transfer_prediction_residual.png`

### Project A Results (`Project A/results/`)

- `Project A/results/eda_summary.csv`
- `Project A/results/adf_results.csv`
- `Project A/results/validation_model_selection.csv`
- `Project A/results/metrics_main.csv`
- `Project A/results/dm_tests.csv`
- `Project A/results/ljung_box_results.csv`
- `Project A/results/stratified_metrics.csv`

### Project B Results (`Project B/results/`)

- `Project B/results/loco_metrics.csv`
- `Project B/results/transfer_comparison.csv`
- `Project B/results/loco_macro_summary.csv`
- `Project B/results/fewshot_curve.csv`
- `Project B/results/distribution_shift.csv`
- `Project B/results/transfer_bootstrap.csv`

## Experimental Reproducibility

Each experimental track has a separate run identifier:

- Project A: `fe358abb`
- Project B: `c4034c2a`

The quantitative results in this README are based on the corresponding experimental outputs and are cross-checked against the recorded results in `Weather_A.txt` and `Weather_B.txt`.

Metrics that were not computed for a particular baseline or experimental configuration are intentionally left unreported rather than estimated or imputed.

For the complete methodology, detailed quantitative results, statistical tests, figures, and discussion, please refer to **`Technical_Report.md`**.

To reproduce the experiments, run `code/Weather_A.py` for Project A and `code/Weather_B.py` for Project B from the repository root directory (`project-weather/`).

> **Raw Data Access:** The raw dataset (`weather_data.csv`) is excluded from this repository due to its size. To obtain the source file, download **`weather_data.csv`** from Kaggle: https://www.kaggle.com/datasets/prasad22/weather-data
