# Project Weather: Multi-City Weather Forecasting, Cross-City Domain Generalization, and Conformal Uncertainty Quantification

**Technical Analysis Report**

| Metadata | Description |
|---|---|
| Project A Run ID | `fe358abb` |
| Project B Run ID | `c4034c2a` |
| Research Topics | Within-City Multi-Horizon Temperature Forecasting, Cross-City Domain Generalization, Few-Shot Target-Domain Adaptation, and Conformal Prediction |
| Cities | Phoenix, Houston, and Chicago |
| Prediction Target | `Temperature_C` |
| Forecast Horizons | 1 h, 6 h, and 24 h |

---

## Abstract

Weather time-series forecasting requires models to capture temporal dependencies within individual cities while accounting for distributional differences across geographical domains. To investigate these challenges, this study develops two independent experimental tracks that share a common data-processing pipeline.

**Project A** focuses on within-city multi-horizon temperature forecasting. It compares Ridge Regression and a Multi-Layer Perceptron (MLP) against Persistence and Seasonal Naive baselines across 1 h, 6 h, and 24 h forecasting tasks. Predictive performance and uncertainty are evaluated using the Augmented Dickey–Fuller (ADF) test, the Diebold–Mariano (DM) test, Ljung–Box residual diagnostics, stratified error analysis, and 90% Split Conformal Prediction.

**Project B** adopts a Leave-One-City-Out (LOCO) framework to investigate cross-city domain generalization. It compares three training strategies: Target-only training, Source-only training, and Few-shot target-domain adaptation using 5%, 10%, and 20% of the target-domain training samples. Feature distribution shift is quantified using distributional distance metrics, while paired 24-hour block Bootstrap analysis is employed to assess the statistical significance of differences in forecasting performance.

The experiments use hourly meteorological observations from Phoenix, Houston, and Chicago, covering temperature, relative humidity, precipitation, and wind speed from January 1, 2024, to May 18, 2024, at 19:00. Following timestamp deduplication, hourly resampling, and limited forward filling, each city contains 3,332 hourly observations. The data are partitioned chronologically into a training set (January–March), a validation/calibration set (April), and a test set (May).

### Key Findings

1. **Within-city forecasting and model comparison.** In Project A, Ridge achieves the lowest validation RMSE in all nine city–horizon combinations and consistently outperforms Persistence and Seasonal Naive baselines on the test set. The DM tests indicate statistically significant error reductions relative to both baselines ($p < 0.001$). Ridge residuals do not exhibit statistically significant autocorrelation at the tested Ljung–Box lags of 6 and 24. The empirical coverage rates (PICP) of the nominal 90% conformal prediction intervals in Project A remain close to the target level, ranging approximately from 0.884 to 0.903. Project B exhibits a wider variation in stratified empirical coverage across cities and training strategies (see Table 17). Under the current data scale and feature configuration, the MLP exhibits substantially poorer generalization performance.

2. **Cross-city domain generalization.** In Project B, Source-only training achieves slightly lower macro-averaged RMSE than Target-only training at all three forecast horizons, with differences of $-0.0067$, $-0.0382$, and $-0.1022$ °C, respectively. However, transfer performance varies considerably across target cities. Statistically significant improvements are observed only for Phoenix at the 6 h ($-0.088$ °C) and 24 h ($-0.283$ °C) horizons under paired block Bootstrap analysis. The improvements for Chicago are not statistically significant, while Houston exhibits slightly higher errors under Source-only training.

3. **Distribution shift and temporal heterogeneity.** Distribution shift analysis identifies substantially larger feature-distribution discrepancies for Phoenix than for the other two cities (Mean L2 distance approximately 10.66–10.77 and Wasserstein distance approximately 1.29, compared with Mean L2 of approximately 1.71–1.78 and Wasserstein distance of approximately 0.27–0.28 for Houston and Chicago). Nevertheless, the larger measured distribution shift does not correspond to monotonically worse transfer performance. Combined with the temporal analysis in Project A, this pattern is consistent with a pronounced shift in Phoenix temperature and precipitation distributions around March 1, 2024. The January–March training period therefore contains observations from both earlier and later regimes. The later Phoenix temperature regime may be closer in level to the overall temperature distributions of Houston and Chicago, although this potential alignment is not directly quantified for the May test period.

4. **Few-shot adaptation and uncertainty quantification.** Few-shot adaptation using 5%, 10%, and 20% of target-domain training samples produces only small changes in test RMSE relative to Source-only training. For the 20% adaptation budget, paired block Bootstrap confidence intervals include zero in all nine city–horizon combinations, indicating no statistically significant improvement. Few-shot configurations using target-domain April calibration exhibit higher empirical coverage than Source-only configurations in selected settings, although the observed differences reflect changes in both training and calibration domains.

**Keywords:** Weather Time Series; Multi-Horizon Forecasting; Ridge Regression; Cross-City Domain Generalization; Leave-One-City-Out Evaluation; Few-Shot Adaptation; Conformal Prediction; Bootstrap Inference

---

## Key Experimental Considerations and Data Characteristics

- **Near-zero or negative $R^2$ values:** Test-set $R^2$ values are generally close to zero or slightly negative, with Phoenix reaching $-0.2574$ at the 24 h horizon. Nevertheless, Ridge achieves lower RMSE and MAE than the benchmark models, with statistically significant differences in the DM tests. Model performance is therefore evaluated through its relative predictive accuracy and statistical comparisons, alongside the explanatory power reflected by $R^2$.

- **Precipitation distribution and temporal regime changes:** All 427 one-hour-ahead test samples per city have precipitation values greater than 0.1 mm and are consequently classified as `Rainy`. No dry-weather comparison group is available. Phoenix also exhibits non-stationary temperature and precipitation series during the training period, with ADF $p$-values of 0.2323 and 0.6550, respectively. Its large input-distribution distances (Mean L2 approximately 10.66–10.77) are therefore accompanied by a transfer-performance pattern that differs from what a simple monotonic relationship between distribution shift and prediction error would suggest.

- **Training and calibration domain differences:** Source-only models are trained on data from two source cities and calibrated using source-domain April observations. Few-shot models incorporate target-domain training prefixes and use target-domain April observations for conformal calibration. Consequently, interval comparisons reflect differences in both model training and calibration domains.

- **Interpretation of conformal coverage:** PICP and MPIW are empirical test-set metrics. Temporal dependence, reuse of validation data for model selection and calibration, and cross-domain distribution differences should be considered when interpreting these results. Empirical coverage is not equivalent to an unconditional 90% theoretical guarantee.

---

# 1. Research Background and Objectives

Within-city forecasting primarily relies on historical observations from the target city to estimate temporal relationships. Cross-city forecasting, in contrast, requires a model to transfer patterns learned from source cities to a target city that has not participated in model training. Differences in meteorological distributions, temporal regimes, and the availability of target-domain observations can all influence predictive performance.

This study investigates these issues through two complementary but experimentally independent research tracks.

## 1.1 Project A: Within-City Multi-Horizon Temperature Forecasting

The objectives of Project A are to:

1. Establish a multi-horizon forecasting pipeline that strictly respects chronological information constraints.
2. Compare Ridge Regression, MLP, Persistence, and Seasonal Naive models.
3. Examine the stationarity properties and temporal characteristics of meteorological variables using the ADF test.
4. Evaluate predictive performance and residual structure using the DM test and Ljung–Box test.
5. Construct 90% prediction intervals using Split Conformal Prediction and evaluate empirical coverage (PICP), mean interval width (MPIW), and Pinball Loss.
6. Investigate error patterns through day–night and precipitation-based stratified analyses.

## 1.2 Project B: Cross-City Domain Generalization and Few-Shot Adaptation

The objectives of Project B are to:

1. Evaluate zero-shot generalization from source cities to previously unseen target cities.
2. Compare Source-only and Target-only training strategies.
3. Investigate Few-shot adaptation using chronologically selected target-domain prefixes corresponding to 5%, 10%, and 20% of the available training samples.
4. Quantify feature-distribution discrepancies using Mean L2 distance, Std L2 distance, and one-dimensional Wasserstein distance under a common source-domain scaling scheme.
5. Assess the statistical significance of differences between training strategies using paired 24-hour block Bootstrap analysis.
6. Compare conformal prediction intervals obtained under different training and calibration-domain configurations.

---

# 2. Dataset and Preprocessing

## 2.1 Dataset Overview

The dataset contains hourly meteorological observations from Phoenix, Houston, and Chicago. The variables include temperature (`Temperature_C`), relative humidity (`Humidity_pct`), precipitation (`Precipitation_mm`), and wind speed (`Wind_Speed_kmh`).

After timestamp deduplication, hourly resampling using `resample("1h").mean()`, and causal forward filling with `ffill(limit=3)`, each city contains 3,332 hourly observations.

**Table 1. Descriptive Statistics of Meteorological Variables Across the Three Cities**

| City | Mean Temp. (°C) | Temp. Std. (°C) | Mean Humidity (%) | Mean Precip. (mm) | Mean Wind (km/h) |
|---|---:|---:|---:|---:|---:|
| Phoenix | 11.6923 | 3.6109 | 60.0033 | 6.6427 | 15.0072 |
| Houston | 14.9424 | 2.6589 | 59.9902 | 4.9969 | 15.0009 |
| Chicago | 15.0032 | 2.6903 | 60.0914 | 5.0087 | 15.0040 |

*Note: Descriptive statistics (means, standard deviations, minima, and maxima) are calculated using the January–March training period. The reported 3,332 hourly observations per city refer to the full resampled series.*

**Data characteristics:** Phoenix exhibits a substantially lower mean temperature and higher temperature variability than Houston and Chicago. Its mean precipitation is also higher. In contrast, Houston and Chicago have highly similar descriptive statistics. Furthermore, the minimum precipitation values across all three cities are approximately 3.0 mm, all exceeding the 0.1 mm threshold used in the precipitation-based stratification.

**Figure 1. Hourly Meteorological Time Series and Temporal Regime Characteristics**

<p>
  <i>Time Series-Phoenix</i>
</p>
<p>
  <img src="Project A/figures/Phoenix_time_series.png" width="500">
</p>

<p>
  <i>Time Series-Houston</i>
</p>
<p>
  <img src="Project A/figures/Houston_time_series.png" width="500">
</p>

<p>
  <i>Time Series-Chicago</i>
</p>
<p>
  <img src="Project A/figures/Chicago_time_series.png" width="500">
</p>



## 2.2 Chronological Data Partitioning

The dataset is partitioned chronologically to preserve temporal ordering and prevent future observations from entering model training.

**Table 2. Chronological Data Splits and Roles**

| Subset | Time Range | Raw Hourly Records (per city) | Purpose |
|---|---|---:|---|
| Training | January 1 – March 31, 2024 | 2,184 | Model fitting and estimation of training-period IQR thresholds |
| Validation / Calibration | April 1 – April 30, 2024 | 720 | Model selection and conformal calibration |
| Test | May 1 – May 18, 2024 | 428 | Final performance evaluation |

*Note: The raw chronological partitions contain 2,184, 720, and 428 hourly records, respectively, totaling 3,332 records per city. After feature construction and horizon alignment, effective modeling sample counts vary by forecast horizon; the test-set counts are 427, 422, and 404 for h=1, h=6, and h=24, respectively.*

The forecasting task is defined as predicting the future temperature $T_{t+h}$ using information available up to and including time $t$, where:

$$
h \in \{1,6,24\}.
$$

The May test set is excluded from model training, model selection, standardization fitting, and conformal calibration.

## 2.3 Feature Engineering and Leakage Prevention

Features are constructed independently for each city. Historical observations are not combined across cities, and no city-identity encoding is introduced.

The feature set consists of:

1. **Lag features:** Temperature and related historical features at lags 1, 2, 3, 6, and 24.
2. **Differencing features:** First-order temperature difference (`Temperature_diff_1`).
3. **Rolling statistics:** Six-hour and 24-hour rolling means and standard deviations; 24-hour rolling mean of humidity; six-hour rolling mean of wind speed; and six-hour rolling precipitation sum.
4. **Cyclical temporal encoding:** Sine and cosine transformations of `Hour` and `DayOfYear`, using periods of 24 and 365.25, respectively.

Physical range constraints are applied to humidity $[0,100]$, while precipitation and wind speed are constrained to non-negative values. Three-times-IQR clipping thresholds are estimated exclusively from the training period; precipitation is excluded from IQR clipping.

Feature standardization is fitted only on the corresponding training data.

For Few-shot experiments, the scaler is fitted using the combined source-domain training data and the selected target-domain prefix. The validation/calibration sets and test sets are excluded from scaler fitting, preventing information from these evaluation periods from entering the preprocessing stage.

---

# 3. Project A: Within-City Multi-Horizon Temperature Forecasting

## 3.1 Validation-Based Model Selection

**Table 3. Validation RMSE Comparison for Project A (°C)**

| City | Forecast Horizon | Ridge Val RMSE | MLP Val RMSE | Persistence Val RMSE | Selected Model |
|---|---:|---:|---:|---:|---|
| Phoenix | 1 h | 2.7974 | 5.5743 | 3.8023 | Ridge |
| Phoenix | 6 h | 2.8030 | 4.5506 | 3.8828 | Ridge |
| Phoenix | 24 h | 2.8989 | 4.4104 | 3.9788 | Ridge |
| Houston | 1 h | 2.7474 | 5.1090 | 3.9518 | Ridge |
| Houston | 6 h | 2.7331 | 4.7248 | 3.8702 | Ridge |
| Houston | 24 h | 2.7524 | 4.9967 | 3.9769 | Ridge |
| Chicago | 1 h | 2.5600 | 4.9004 | 3.5216 | Ridge |
| Chicago | 6 h | 2.5530 | 4.8611 | 3.5552 | Ridge |
| Chicago | 24 h | 2.5696 | 4.7027 | 3.5961 | Ridge |

*Note: Seasonal Naive is excluded from validation model selection in Table 3 and enters benchmark comparisons via the test-set DM tests (Table 5).*

Ridge achieves the lowest validation RMSE in all nine city–horizon combinations. Its validation RMSE is approximately 20%–28% lower than that of Persistence. The MLP validation errors are approximately 1.6–2.0 times those of Ridge.

These results indicate that, under the current dataset size and feature configuration, the MLP's additional nonlinear capacity does not translate into improved generalization. Instead, its prediction errors suggest sensitivity to high-frequency noise and possible overfitting.

## 3.2 Test-Set Forecasting Performance

**Table 4. Test-Set Forecasting Performance of Ridge in Project A**

| City | Forecast Horizon | MAE (°C) | RMSE (°C) | $R^2$ |
|---|---:|---:|---:|---:|
| Phoenix | 1 h | 2.2119 | 2.7627 | -0.0401 |
| Phoenix | 6 h | 2.2836 | 2.8322 | -0.0843 |
| Phoenix | 24 h | 2.4954 | 3.0422 | -0.2574 |
| Houston | 1 h | 2.1495 | 2.6717 | 0.0026 |
| Houston | 6 h | 2.1533 | 2.6796 | -0.0003 |
| Houston | 24 h | 2.1757 | 2.7065 | -0.0125 |
| Chicago | 1 h | 2.1227 | 2.6453 | -0.0297 |
| Chicago | 6 h | 2.1486 | 2.6915 | -0.0659 |
| Chicago | 24 h | 2.1297 | 2.6661 | -0.0732 |

**Interpretation:** Test-set $R^2$ values are close to zero or slightly negative, indicating that the model explains only a limited proportion of the variance in the test-period temperature observations. This pattern occurs alongside substantial short-term fluctuations in the observed temperature series, approximately spanning 8–22 °C.

Ridge produces RMSE values between approximately 2.65 and 3.04 °C, and DM test results (Table 5) consistently support lower forecasting losses for Ridge relative to both Persistence and Seasonal Naive across all nine city–horizon combinations. The model therefore achieves lower absolute forecasting errors despite its limited explanatory power as measured by $R^2$.

The largest degradation with increasing forecast horizon occurs in Phoenix, where the 24 h RMSE reaches 3.0422 °C. This pattern is consistent with the temporal distribution changes identified in its training data.

**Figure 2. Multi-Horizon RMSE Comparison and Representative Prediction–Residual Plots**

<p>
  <i>Multi-Horizon RMSE Comparison</i>
</p>
<p>
  <img src="Project A/figures/multistep_rmse_comparison.png" width="500">
</p>

<p>
  <i>Phoenix 1 h Temperature Forecast, Conformal Interval, and Residuals</i>
</p>
<p>
  <img src="Project A/figures/Phoenix_h1_prediction_residual.png" width="500">
</p>

<p>
  <i>Houston 1 h Temperature Forecast, Conformal Interval, and Residuals</i>
</p>
<p>
  <img src="Project A/figures/Houston_h1_prediction_residual.png" width="500">
</p>

<p>
  <i>Chicago 1 h Temperature Forecast, Conformal Interval, and Residuals</i>
</p>
<p>
  <img src="Project A/figures/Chicago_h1_prediction_residual.png" width="500">
</p>



## 3.3 DM Tests, Residual Diagnostics, and ADF Stationarity Analysis

**Table 5. Summary of Diebold–Mariano Tests in Project A**

| Model | Benchmark | Comparisons | DM Statistic Range | Statistical Result |
|---|---|---:|---|---|
| Ridge | Persistence | 9 (3 cities × 3 horizons) | All negative (-6.72 to -9.07) | 9/9 with $p < 0.001$ |
| Ridge | Seasonal Naive | 9 (3 cities × 3 horizons) | All negative (-7.37 to -10.08) | 9/9 with $p < 0.001$ |
| MLP | Persistence | 9 (3 cities × 3 horizons) | All positive (+6.42 to +13.33) | 9/9 with $p < 0.001$ |
| MLP | Seasonal Naive | 9 (3 cities × 3 horizons) | All positive (+6.39 to +13.33) | 9/9 with $p < 0.001$ |

The `dm_tests.csv` file contains 36 comparisons: 18 for Ridge (nine city–horizon combinations against two baselines) and 18 for MLP. All reported comparisons are statistically significant at the 5% level, with the direction of the DM statistics consistent with the observed RMSE differences.

### Ljung–Box Residual Diagnostics

For Ridge, all nine city–horizon combinations have Ljung–Box $p$-values greater than 0.05 at both lag 6 and lag 24. The corresponding `Residual_WhiteNoise_At_5pct` indicator is `True` in all cases. For example, the Chicago 1 h model yields $p_6=0.501$ and $p_{24}=0.578$.

These results indicate that the Ljung–Box tests do not detect statistically significant residual autocorrelation at the specified lag orders. Persistence and MLP exhibit statistically significant residual autocorrelation in most evaluated settings.

### ADF Stationarity Analysis

- **Phoenix:** The original temperature series has an ADF $p$-value of 0.2323, while the original precipitation series has an ADF $p$-value of 0.6550. Both tests fail to reject the unit-root null hypothesis at the 5% significance level. After first-order differencing, the corresponding $p$-values decrease to approximately $4.93 \times 10^{-28}$ and $1.83 \times 10^{-29}$, respectively.

- **Houston and Chicago:** All four original meteorological variables reject the unit-root null hypothesis at the 5% significance level, with reported $p$-values close to zero.

The Phoenix time-series plots show a pronounced change in the observed temperature and precipitation levels around March 1, 2024. The mean temperature increases from approximately 10 °C to approximately 15 °C, while mean precipitation decreases from approximately 7.5 mm to approximately 5.0 mm. This temporal pattern is consistent with the ADF results and provides important context for the higher long-horizon forecasting errors observed in Phoenix.

**Figure 3. Ridge Prediction, Conformal Prediction Intervals, and Residual Diagnostics**

<p>
  <i>Refer to the Phoenix, Houston, and Chicago h1 prediction–residual figures above, focusing on the residual subplots below each forecast curve.</i>
</p>

## 3.4 Stratified Error Analysis and Precipitation Constraints

**Table 6. Day–Night Stratified MAE of Project A Ridge on the Test Set ($h=1$, °C)**

| City | Daytime MAE (06:00–17:00) | Nighttime MAE (18:00–05:00) | Overall MAE |
|---|---:|---:|---:|
| Phoenix | 2.2115 | 2.2124 | 2.2119 |
| Houston | 2.0761 | 2.2246 | 2.1495 |
| Chicago | 2.1692 | 2.0751 | 2.1227 |

Daytime and nighttime errors are generally similar, with differences remaining relatively small and exhibiting no consistent direction across the three cities.

The precipitation-based stratification is constrained by the test-set distribution. All 427 one-hour-ahead test samples per city have precipitation values greater than 0.1 mm, resulting in a single `Rainy` group. Consequently, no `Non-Rainy` comparison group is available for evaluating dry-versus-rainy forecasting performance.

---

# 4. Project A: Conformal Prediction and Uncertainty Quantification

## 4.1 Conformal Prediction Results for Ridge

**Table 7. Test-Set Results of 90% Split Conformal Prediction in Project A**

| City | Forecast Horizon | PICP_90 | MPIW_90 (°C) | Pinball_90 |
|---|---:|---:|---:|---:|
| Phoenix | 1 h | 0.8946 | 9.1163 | 0.2805 |
| Phoenix | 6 h | 0.8934 | 9.1874 | 0.2873 |
| Phoenix | 24 h | 0.8837 | 9.1700 | 0.3066 |
| Houston | 1 h | 0.8899 | 8.8735 | 0.2630 |
| Houston | 6 h | 0.8934 | 8.9077 | 0.2656 |
| Houston | 24 h | 0.9035 | 8.9624 | 0.2681 |
| Chicago | 1 h | 0.8899 | 8.7117 | 0.2758 |
| Chicago | 6 h | 0.8886 | 8.6532 | 0.2836 |
| Chicago | 24 h | 0.8861 | 8.4850 | 0.2789 |

The empirical coverage rates range from 0.8837 to 0.9035, remaining broadly close to the nominal 90% level. The mean prediction interval widths range from approximately 8.49 to 9.19 °C. Phoenix exhibits its lowest coverage at the 24 h horizon (0.8837), consistent with the increase in long-horizon point prediction error observed in Project A.

**Figure 4. Example Conformal Prediction Intervals for Project A**

<p>
  <i>Refer to the Phoenix, Houston, and Chicago h1 prediction–residual figures under Figure 2, focusing on the shaded 90% split conformal prediction interval bands.</i>
</p>

**Methodological consideration:** The April validation period is used for both model selection and conformal calibration in Project A. In addition, temporal dependence may affect the exchangeability assumptions underlying standard Split Conformal Prediction. Accordingly, PICP and MPIW are reported as empirical test-set measures under the implemented experimental protocol.

---

# 5. Project B: Cross-City Domain Generalization

## 5.1 LOCO Experimental Framework and Training Strategies

Project B adopts a Leave-One-City-Out (LOCO) evaluation framework. In each fold, two cities are used as source domains, while the remaining city serves as the target domain.

**Table 8. LOCO Fold Assignments**

| Fold | Source Cities | Target City |
|---|---|---|
| 1 | Phoenix + Houston | Chicago |
| 2 | Houston + Chicago | Phoenix |
| 3 | Phoenix + Chicago | Houston |

**Table 9. Training, Selection, and Calibration Configurations in Project B**

| Strategy | Training Data | Model Selection Data | Conformal Calibration Data |
|---|---|---|---|
| Target-only | Target city, January–March | Target city, April | Target city, April |
| Source-only | Two source cities, January–March | Source cities, April | Source cities, April |
| Few-shot | Two source cities, January–March, plus chronological 5%/10%/20% prefix of target-city January–March | Source cities, April | Target city, April |

All three LOCO folds select Ridge for all three forecast horizons.

## 5.2 Macro-Averaged Performance and Target-City Heterogeneity

**Table 10. Macro-Averaged RMSE Across the Three Target Cities in Project B (°C)**

| Forecast Horizon | Target-only | Source-only | Few-shot 20% | Source-only − Target-only |
|---|---:|---:|---:|---:|
| 1 h | 2.6932 | 2.6865 | 2.6924 | -0.0067 |
| 6 h | 2.7344 | 2.6962 | 2.7075 | -0.0382 |
| 24 h | 2.8049 | 2.7027 | 2.7109 | -0.1022 |

**Table 11. Target-City RMSE Comparison Between Source-only and Target-only Training (°C)**

| Target City | Forecast Horizon | Target-only RMSE | Source-only RMSE | Difference (Source − Target) |
|---|---:|---:|---:|---:|
| Chicago | 1 h | 2.6453 | 2.6424 | -0.0029 |
| Chicago | 6 h | 2.6915 | 2.6379 | -0.0537 |
| Chicago | 24 h | 2.6661 | 2.6256 | -0.0405 |
| Phoenix | 1 h | 2.7627 | 2.7382 | -0.0245 |
| Phoenix | 6 h | 2.8322 | 2.7439 | -0.0884 |
| Phoenix | 24 h | 3.0422 | 2.7592 | **-0.2830** |
| Houston | 1 h | 2.6717 | 2.6790 | +0.0073 |
| Houston | 6 h | 2.6796 | 2.7070 | +0.0274 |
| Houston | 24 h | 2.7065 | 2.7234 | +0.0169 |

**Table 12. Paired 24-Hour Block Bootstrap 95% CIs for Source-only − Target-only RMSE Differences**

| Target City | Forecast Horizon | RMSE Difference | 95% CI | Includes Zero |
|---|---:|---:|---:|---|
| Chicago | 1 h | -0.0029 | [-0.0691, +0.0392] | Yes |
| Chicago | 6 h | -0.0537 | [-0.1237, +0.0089] | Yes |
| Chicago | 24 h | -0.0405 | [-0.1199, +0.0572] | Yes |
| Phoenix | 1 h | -0.0245 | [-0.0648, +0.0151] | Yes |
| **Phoenix** | **6 h** | **-0.0884** | **[-0.1292, -0.0462]** | **No** |
| **Phoenix** | **24 h** | **-0.2830** | **[-0.3974, -0.1750]** | **No** |
| Houston | 1 h | +0.0073 | [-0.0199, +0.0343] | Yes |
| Houston | 6 h | +0.0274 | [-0.0195, +0.0825] | Yes |
| Houston | 24 h | +0.0169 | [-0.0280, +0.0768] | Yes |

The paired block Bootstrap results indicate statistically significant Source-only improvements only for Phoenix at the 6 h and 24 h horizons. Chicago exhibits slightly lower point estimates under Source-only training, but all corresponding confidence intervals include zero. Houston shows slightly higher Source-only RMSE, with no statistically significant differences.

**Figure 5. LOCO Cross-City Generalization Performance and Conformal Coverage Comparison**

<p>
  <i>Leave-One-City-Out (LOCO) Generalization Comparison</i>
</p>
<p>
  <img src="Project B/figures/loco_generalization_comparison.png" width="500">
</p>

## 5.3 Feature Distribution Shift and Cross-City Transfer Performance

**Table 13. Cross-City Feature Distribution Shift Metrics Under Source-Domain Training-Set Scaling**

| Target City | Forecast Horizon | Mean L2 | Std L2 | Wasserstein Mean | RMSE Difference |
|---|---:|---:|---:|---:|---:|
| Chicago | 1 h | 1.7714 | 1.5162 | 0.2818 | -0.0029 |
| Chicago | 6 h | 1.7736 | 1.5168 | 0.2821 | -0.0537 |
| Chicago | 24 h | 1.7785 | 1.5188 | 0.2827 | -0.0405 |
| **Phoenix** | **1 h** | **10.6565** | **5.8649** | **1.2865** | -0.0245 |
| **Phoenix** | **6 h** | **10.6819** | **5.8570** | **1.2896** | **-0.0884** |
| **Phoenix** | **24 h** | **10.7715** | **5.8221** | **1.3012** | **-0.2830** |
| Houston | 1 h | 1.7080 | 1.5245 | 0.2705 | +0.0073 |
| Houston | 6 h | 1.7119 | 1.5254 | 0.2715 | +0.0274 |
| Houston | 24 h | 1.7313 | 1.5280 | 0.2755 | +0.0169 |

The distribution shift metrics reveal a substantial discrepancy between the Phoenix target domain and its corresponding source domains. Phoenix has a Mean L2 distance of approximately 10.66–10.77 and a mean Wasserstein distance of approximately 1.29, considerably higher than the corresponding values for Chicago and Houston.

An important aspect of this result is that the magnitude of the measured distribution shift does not translate directly into worse transfer performance. The temporal analysis in Project A provides a plausible explanation:

1. **Temporal regime variation in Phoenix:** Around March 1, 2024, temperature shifts from approximately 10 °C to 15 °C, while precipitation shifts from approximately 7.5 mm to 5.0 mm.

2. **Contribution to the measured distribution shift:** `distribution_shift.csv` compares source-domain and target-domain training-period distributions, where Phoenix mixes earlier and later regimes.

3. **Potential source-domain alignment with the Phoenix test period:** The temperature level observed in Phoenix during the later part of the study period appears closer to the overall temperature levels of Houston and Chicago. This provides a possible explanation for the Source-only transfer results, although the current distribution-shift analysis does not directly quantify cross-city alignment specifically during the May test period.

4. **Interpretation:** Aggregate training-period shift metrics do not fully characterize cross-city transferability relative to a specific test window.

**Figure 6. Relationship Between Feature Distribution Shift and Cross-City RMSE Differences**

<p>
  <i>Distribution Shift vs. Performance Degradation</i>
</p>
<p>
  <img src="Project B/figures/shift_vs_degradation.png" width="500">
</p>

<p>
  <i>Markers correspond to the three target-city evaluations summarized in Table 13.</i>
</p>


## 5.4 Training Sample Size and Transfer Comparability

Source-only training uses data from two source cities, whereas Target-only training uses data from a single target city. Separating the contribution of cross-city information from increased training volume requires controlled experiments with equalized training sample sizes.

---

# 6. Project B: Few-Shot Adaptation and Cross-Domain Uncertainty Quantification

## 6.1 Point Forecasting Performance Under Different Few-Shot Budgets

**Table 14. Test RMSE Under Different Few-Shot Adaptation Budgets (°C)**

| Target City | Forecast Horizon | 5% | 10% | 20% |
|---|---:|---:|---:|---:|
| Chicago | 1 h | 2.6434 | 2.6420 | 2.6411 |
| Chicago | 6 h | 2.6372 | 2.6362 | 2.6376 |
| Chicago | 24 h | 2.6242 | 2.6242 | 2.6248 |
| Phoenix | 1 h | 2.7619 | 2.7659 | 2.7594 |
| Phoenix | 6 h | 2.7640 | 2.7728 | 2.7799 |
| Phoenix | 24 h | 2.7711 | 2.7761 | 2.7775 |
| Houston | 1 h | 2.6797 | 2.6770 | 2.6766 |
| Houston | 6 h | 2.7120 | 2.7054 | 2.7052 |
| Houston | 24 h | 2.7329 | 2.7261 | 2.7305 |

**Table 15. Bootstrap 95% CIs for Few-shot 20% − Source-only RMSE Differences**

| Target City | Forecast Horizon | RMSE Difference | 95% CI | Includes Zero |
|---|---:|---:|---:|---|
| Chicago | 1 h | -0.0013 | [-0.0047, +0.0036] | Yes |
| Chicago | 6 h | -0.0003 | [-0.0070, +0.0071] | Yes |
| Chicago | 24 h | -0.0008 | [-0.0110, +0.0087] | Yes |
| Phoenix | 1 h | +0.0212 | [-0.0104, +0.0528] | Yes |
| Phoenix | 6 h | +0.0360 | [-0.0010, +0.0657] | Yes |
| Phoenix | 24 h | +0.0183 | [-0.0366, +0.0758] | Yes |
| Houston | 1 h | -0.0024 | [-0.0083, +0.0040] | Yes |
| Houston | 6 h | -0.0018 | [-0.0081, +0.0047] | Yes |
| Houston | 24 h | +0.0071 | [-0.0009, +0.0167] | Yes |

For the 20% Few-shot adaptation budget, the paired block Bootstrap results show no statistically significant RMSE improvement over Source-only training in any of the nine city–horizon combinations. Chronological prefixes from the early training period may not adequately represent the later temporal regime relevant to the May test set in Phoenix.

**Figure 7. Few-Shot Adaptation Learning Curves**

<p>
  <i>Few-Shot Learning Curve</i>
</p>
<p>
  <img src="Project B/figures/fewshot_learning_curve.png" width="500">
</p>

## 6.2 Cross-Domain Conformal Prediction and Uncertainty Quantification

**Table 16. Macro-Averaged 90% Empirical Coverage (PICP) Across the Three Target Cities**

| Forecast Horizon | Target-only PICP | Source-only PICP | Few-shot 20% PICP |
|---|---:|---:|---:|
| 1 h | 0.8915 | 0.8899 | 0.8977 |
| 6 h | 0.8918 | 0.8863 | 0.8949 |
| 24 h | 0.8911 | 0.8952 | 0.8903 |

**Table 17. Target-City-Specific 90% Empirical Coverage (PICP_90)**

| Target City | Forecast Horizon | Target-only PICP | Source-only PICP | Few-shot 20% PICP |
|---|---:|---:|---:|---:|
| Chicago | 1 h | 0.8899 | 0.9016 | 0.8735 |
| Chicago | 6 h | 0.8886 | 0.9005 | 0.8815 |
| Chicago | 24 h | 0.8861 | 0.9183 | 0.8911 |
| Phoenix | 1 h | 0.8946 | 0.8735 | 0.9040 |
| Phoenix | 6 h | 0.8934 | 0.8720 | 0.9028 |
| Phoenix | 24 h | 0.8837 | 0.8812 | 0.8738 |
| Houston | 1 h | 0.8899 | 0.8946 | 0.9157 |
| Houston | 6 h | 0.8934 | 0.8863 | 0.9005 |
| Houston | 24 h | 0.9035 | 0.8861 | 0.9059 |

For Phoenix, Source-only calibration produces empirical coverage rates of approximately 0.872–0.874 at 1 h and 6 h, whereas Few-shot calibration on target-city April data yields approximately 0.903–0.904 (and 0.8738 at 24 h). Coverage should be interpreted jointly with MPIW and Pinball Loss.

**Figure 8. Cross-City Forecasting Results and 90% Conformal Prediction Intervals for Chicago**

<p>
  <i>Chicago 1 h Transfer Forecast, Conformal Interval, and Residuals</i>
</p>
<p>
  <img src="Project B/figures/Chicago_h1_transfer_prediction_residual.png" width="500">
</p>

<p>
  <i>Chicago 6 h Transfer Forecast, Conformal Interval, and Residuals</i>
</p>
<p>
  <img src="Project B/figures/Chicago_h6_transfer_prediction_residual.png" width="500">
</p>

<p>
  <i>Chicago 24 h Transfer Forecast, Conformal Interval, and Residuals</i>
</p>
<p>
  <img src="Project B/figures/Chicago_h24_transfer_prediction_residual.png" width="500">
</p>

---

# 7. Integrated Discussion

## 7.1 Model Stability, Temporal Heterogeneity, and $R^2$ Interpretation

Ridge remains stable across all city–horizon settings in Project A, outperforming MLP and naive baselines. Phoenix exhibits the strongest horizon-dependent error rise (24 h RMSE 3.0422 °C), consistent with its larger temperature dispersion and early-March regime shift. Near-zero or negative $R^2$ reflects high-frequency test-period fluctuations and must be interpreted alongside RMSE, MAE, DM tests, and Ljung–Box diagnostics.

## 7.2 Cross-City Transfer, Shift Non-Monotonicity, and Few-Shot Responses

Cross-city transfer effectiveness is target-domain dependent: Phoenix benefits significantly at 6 h and 24 h, Chicago shows non-significant point-estimate gains, and Houston is slightly higher under Source-only. Aggregate training-period shift metrics do not monotonically govern transfer error. For the 20% adaptation budget, no statistically significant RMSE improvement over Source-only training is observed. The 5% and 10% budgets show only small point-estimate changes, without corresponding Bootstrap significance tests.

---

# 8. Limitations and Scope of Applicability

1. Limited geographical coverage (three cities) and temporal coverage (approximately 4.5 months).
2. Precipitation minimum near 3 mm, with all 427 one-hour-ahead test samples per city above 0.1 mm (Rainy only; no dry-weather contrast).
3. Limited model configurations (untuned MLP).
4. Confounding between training sample size and domain composition in Source-only vs. Target-only.
5. Statistical inference scope limited to the current test window and block Bootstrap design.
6. Exchangeability and calibration-reuse caveats for Split Conformal Prediction.
7. Observational nature of the Phoenix regime-shift interpretation pending controlled ablation studies.
8. Absence of non-rainy stratified comparison.

---

# 9. Conclusion

Project A demonstrates that Ridge provides reliable within-city multi-horizon forecasts, statistically significant DM reductions ($p < 0.001$ across all 18 Ridge comparisons), no significant residual autocorrelation at Ljung–Box lags 6 and 24, and empirical 90% PICP between 0.8837 and 0.9035.

Project B shows that Source-only improves macro-averaged RMSE slightly at all horizons, with statistically significant gains confined to Phoenix at 6 h and 24 h. For the 20% Few-shot adaptation budget, no statistically significant RMSE improvements are observed. Empirical coverage varies across different training and calibration-domain configurations.

---

# Appendix A. Experiment Identifiers, Result Files, and Figure Mapping

## A.1 Experiment Run Identifiers

**Table A1. Run Identifiers**

| Experimental Track | Run ID | Primary Task |
|---|---|---|
| Project A | `fe358abb` | Within-city multi-horizon temperature forecasting and conformal interval evaluation |
| Project B | `c4034c2a` | LOCO cross-city domain generalization, Few-shot adaptation, and uncertainty evaluation |

## A.2 Figure Mapping and Output Artifacts

A total of **13 image files** were generated (7 for Project A, 6 for Project B) across 8 report figure-placement slots (Figures 1–8, with Figures 3 and 4 reusing the same prediction–residual set).

**Table A2. Figure Placement Slots and Output Artifacts**

| Figure | Content | Corresponding Output Files | Section |
|---|---|---|---|
| Figure 1 | Time series and Phoenix shift | `Project A/figures/*_time_series.png` (3 files) | 2.1 / 3.3 |
| Figure 2 | Multi-horizon RMSE comparison | `Project A/figures/multistep_rmse_comparison.png` + `Project A/figures/*_h1_prediction_residual.png` (4 files total) | 3.2 |
| Figures 3 / 4 | Ridge $h=1$ predictions, 90% PI, residuals | Reuses `Project A/figures/*_h1_prediction_residual.png` (from Figure 2, 3 files) | 3.3 / 4.1 |
| Figure 5 | LOCO transfer and coverage | `Project B/figures/loco_generalization_comparison.png` | 5.2 |
| Figure 6 | Shift vs. RMSE difference | `Project B/figures/shift_vs_degradation.png` | 5.3 |
| Figure 7 | Few-shot learning curves | `Project B/figures/fewshot_learning_curve.png` | 6.1 |
| Figure 8 | Chicago transfer predictions | `Project B/figures/Chicago_h{1,6,24}_transfer_prediction_residual.png` (3 files) | 6.2 |


**Note:** The figure numbering above follows the actual placement order in this Markdown version. The original LaTeX draft used a different numbering sequence and reused certain images. The underlying output artifacts remain unchanged.

## A.3 Main Experimental Result Files and Provenance

- **Project A (`results/`):**
  - `eda_summary.csv`
  - `adf_results.csv`
  - `validation_model_selection.csv`
  - `metrics_main.csv`
  - `dm_tests.csv`
  - `ljung_box_results.csv`
  - `stratified_metrics.csv`

- **Project B (`results/`):**
  - `loco_metrics.csv`
  - `transfer_comparison.csv`
  - `loco_macro_summary.csv`
  - `fewshot_curve.csv`
  - `distribution_shift.csv`
  - `transfer_bootstrap.csv`

Quantitative results are cross-checked against `Weather_A.txt` (`fe358abb`) and `Weather_B.txt` (`c4034c2a`). Uncomputed baseline conformal metrics remain missing rather than imputed.

**Reproducibility:** The experiment scripts are provided in the `code/` directory. Run `code/Weather_A.py` to reproduce Project A and `code/Weather_B.py` to reproduce Project B from the repository root directory (`project-weather/`).

> **Raw Data Access:** The raw dataset (`weather_data.csv`) is excluded from this repository due to its size. To obtain the source file, download **`weather_data.csv`** from [Kaggle](https://www.kaggle.com/datasets/prasad22/weather-data).