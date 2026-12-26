import os
import glob
import uuid
import warnings
import time
from collections import Counter
import joblib

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.stats import norm
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.tsa.stattools import adfuller
from statsmodels.stats.diagnostic import acorr_ljungbox

warnings.filterwarnings("default")


# 1. Global Configuration

RANDOM_STATE = 42
CITIES = ["Phoenix", "Houston", "Chicago"]
BASE_COLS = ["Temperature_C", "Humidity_pct", "Precipitation_mm", "Wind_Speed_kmh"]
TARGET = "Temperature_C"
HORIZONS = [1, 6, 24]
MODEL_NAMES = ["Persistence", "SeasonalNaive", "Ridge", "MLP"]
TRAINABLE_MODELS = ["Ridge", "MLP"]
BASELINES = ["Persistence", "SeasonalNaive"]

# Temporal split:
# Training: before 2024-04-01
# Validation / Calibration: 2024-04-01 to 2024-04-30
# Testing: from 2024-05-01 onward
TRAIN_END = pd.Timestamp("2024-04-01")
VAL_END = pd.Timestamp("2024-05-01")

FFILL_LIMIT = 3
IQR_MULTIPLIER = 3.0

CONFORMAL_ALPHA = 0.10  # 90% nominal prediction interval

MIN_IQR_SAMPLES = 10
MIN_TRAIN_SAMPLES = 30
MIN_VAL_SAMPLES = 9
MIN_TEST_SAMPLES = 5

np.random.seed(RANDOM_STATE)


# 2. Input and Output Paths

def find_input_csv():
    candidates = glob.glob("/kaggle/input/**/weather_data.csv", recursive=True)
    if not candidates:
        candidates = glob.glob("/kaggle/input/**/*.csv", recursive=True)
    if not candidates:
        candidates = glob.glob("data/*.csv") + glob.glob("*.csv")
    if not candidates:
        raise FileNotFoundError("No input CSV found.")
    print("Using input file:", candidates[0])
    return candidates[0]


OUTPUT_DIR = (
    "/kaggle/working/project_weather"
    if os.path.exists("/kaggle/working")
    else "project_weather"
)
FIGURE_DIR = os.path.join(OUTPUT_DIR, "figures")
RESULT_DIR = os.path.join(OUTPUT_DIR, "results")
MODEL_DIR = os.path.join(OUTPUT_DIR, "models")
DATA_DIR = os.path.join(OUTPUT_DIR, "data_processed")


def create_output_dirs():
    for d in [OUTPUT_DIR, FIGURE_DIR, RESULT_DIR, MODEL_DIR, DATA_DIR]:
        os.makedirs(d, exist_ok=True)


def clear_owned_outputs():
    """Remove only files owned by Project A runs to prevent stale artifacts
    from masking failures, without deleting the project directory itself."""
    owned_results = [
        "eda_summary.csv",
        "adf_results.csv",
        "metrics_main.csv",
        "dm_tests.csv",
        "ljung_box_results.csv",
        "stratified_metrics.csv",
        "validation_model_selection.csv",
    ]
    for fname in owned_results:
        fpath = os.path.join(RESULT_DIR, fname)
        if os.path.exists(fpath):
            os.remove(fpath)

    for city in CITIES:
        hourly_path = os.path.join(DATA_DIR, f"{city}_hourly.csv")
        if os.path.exists(hourly_path):
            os.remove(hourly_path)
        corr_path = os.path.join(RESULT_DIR, f"{city}_correlation.csv")
        if os.path.exists(corr_path):
            os.remove(corr_path)
        pred_path = os.path.join(RESULT_DIR, f"{city}_h1_predictions.csv")
        if os.path.exists(pred_path):
            os.remove(pred_path)
        ts_fig = os.path.join(FIGURE_DIR, f"{city}_time_series.png")
        if os.path.exists(ts_fig):
            os.remove(ts_fig)

        for horizon in HORIZONS:
            model_path = os.path.join(MODEL_DIR, f"{city}_best_h{horizon}.joblib")
            if os.path.exists(model_path):
                os.remove(model_path)
            res_fig = os.path.join(FIGURE_DIR, f"{city}_h{horizon}_prediction_residual.png")
            if os.path.exists(res_fig):
                os.remove(res_fig)

    multi_fig = os.path.join(FIGURE_DIR, "multistep_rmse_comparison.png")
    if os.path.exists(multi_fig):
        os.remove(multi_fig)


# 3. Data Loading

def load_data(csv_path):
    df = pd.read_csv(csv_path)

    if "Location" in df.columns and "City" not in df.columns:
        df = df.rename(columns={"Location": "City"})

    required_cols = ["Date_Time", "City"] + BASE_COLS
    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required columns: {missing_cols}")

    df["Date_Time"] = pd.to_datetime(df["Date_Time"], errors="coerce")
    df = df.dropna(subset=["Date_Time", "City"])

    for col in BASE_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


# 4. Data Cleaning and Hourly Resampling

def clean_and_resample(df_city, train_end=TRAIN_END):
    df_city = df_city.copy()
    df_city = df_city.dropna(subset=["Date_Time"]).sort_values("Date_Time")

    df_city = (
        df_city.groupby("Date_Time")[BASE_COLS]
        .mean()
        .sort_index()
    )

    hourly = df_city.resample("1h").mean()
    hourly = hourly.ffill(limit=FFILL_LIMIT)

    if hourly[BASE_COLS].dropna(how="all").empty:
        raise ValueError("No valid observations remain after preprocessing.")

    hourly["Humidity_pct"] = hourly["Humidity_pct"].clip(0, 100)
    hourly["Precipitation_mm"] = hourly["Precipitation_mm"].clip(lower=0)
    hourly["Wind_Speed_kmh"] = hourly["Wind_Speed_kmh"].clip(lower=0)

    train_part = hourly.loc[hourly.index < train_end]
    if train_part.empty:
        raise ValueError("No training-period observations available for IQR estimation.")

    for col in ["Temperature_C", "Humidity_pct", "Wind_Speed_kmh"]:
        train_values = train_part[col].dropna()
        if len(train_values) < MIN_IQR_SAMPLES:
            continue

        q1, q3 = train_values.quantile(0.25), train_values.quantile(0.75)
        iqr = q3 - q1
        if iqr <= 0:
            continue

        lo = q1 - IQR_MULTIPLIER * iqr
        hi = q3 + IQR_MULTIPLIER * iqr
        hourly[col] = hourly[col].clip(lo, hi)

    return hourly


# 5. Exploratory Data Analysis

def generate_eda(hourly, city):
    train_h = hourly.loc[hourly.index < TRAIN_END]
    complete_rows = int(hourly[BASE_COLS].notna().all(axis=1).sum())

    summary = {
        "City": city,
        "Start_Time": hourly.index.min(),
        "End_Time": hourly.index.max(),
        "Total_Hourly_Rows": len(hourly),
        "Complete_Hourly_Rows": complete_rows,
    }

    for col in BASE_COLS:
        summary[f"{col}_Mean"] = train_h[col].mean()
        summary[f"{col}_Std"] = train_h[col].std()
        summary[f"{col}_Min"] = train_h[col].min()
        summary[f"{col}_Max"] = train_h[col].max()

    train_h[BASE_COLS].corr().to_csv(
        os.path.join(RESULT_DIR, f"{city}_correlation.csv")
    )

    fig, axes = plt.subplots(len(BASE_COLS), 1, figsize=(14, 10), sharex=True)
    for ax, col in zip(axes, BASE_COLS):
        ax.plot(hourly.index, hourly[col], linewidth=0.7)
        ax.set_title(f"{city} - {col}")
        ax.set_ylabel(col)
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(FIGURE_DIR, f"{city}_time_series.png"), dpi=200)
    plt.close()

    return summary


# 6. Stationarity Testing

def run_adf_test(hourly, city):
    train_h = hourly.loc[hourly.index < TRAIN_END]
    results = []

    for col in BASE_COLS:
        series = train_h[col].interpolate(method="time").dropna()
        if len(series) < 20:
            continue

        try:
            stat, p, *_ = adfuller(series, autolag="AIC")
            results.append({
                "City": city,
                "Variable": col,
                "Series_Type": "Original",
                "ADF_Statistic": stat,
                "P_Value": p,
                "Stationary_At_5pct": p < 0.05,
            })
        except Exception as exc:
            print(f"ADF test failed for {city} {col}: {exc}")

        diff_series = series.diff().dropna()
        if len(diff_series) < 20:
            continue

        try:
            stat, p, *_ = adfuller(diff_series, autolag="AIC")
            results.append({
                "City": city,
                "Variable": col,
                "Series_Type": "First_Difference",
                "ADF_Statistic": stat,
                "P_Value": p,
                "Stationary_At_5pct": p < 0.05,
            })
        except Exception as exc:
            print(f"ADF test on differenced series failed for {city} {col}: {exc}")

    return results


# 7. Feature Engineering

def build_features(hourly):
    df = hourly.copy()

    df["Hour"] = df.index.hour
    df["DayOfYear"] = df.index.dayofyear

    df["Hour_sin"] = np.sin(2 * np.pi * df["Hour"] / 24)
    df["Hour_cos"] = np.cos(2 * np.pi * df["Hour"] / 24)
    df["DayOfYear_sin"] = np.sin(2 * np.pi * df["DayOfYear"] / 365.25)
    df["DayOfYear_cos"] = np.cos(2 * np.pi * df["DayOfYear"] / 365.25)

    for lag in [1, 2, 3, 6, 24]:
        df[f"Temperature_lag_{lag}"] = df[TARGET].shift(lag)

    df["Temperature_diff_1"] = df[TARGET].diff()

    df["Temperature_roll_mean_6"] = df[TARGET].rolling(6).mean()
    df["Temperature_roll_std_6"] = df[TARGET].rolling(6).std()
    df["Temperature_roll_mean_24"] = df[TARGET].rolling(24).mean()
    df["Temperature_roll_std_24"] = df[TARGET].rolling(24).std()
    df["Humidity_roll_mean_24"] = df["Humidity_pct"].rolling(24).mean()
    df["Wind_roll_mean_6"] = df["Wind_Speed_kmh"].rolling(6).mean()
    df["Precipitation_roll_sum_6"] = df["Precipitation_mm"].rolling(6).sum()

    feature_cols = [
        "Temperature_C", "Humidity_pct", "Precipitation_mm", "Wind_Speed_kmh",
        "Hour_sin", "Hour_cos", "DayOfYear_sin", "DayOfYear_cos",
        "Temperature_lag_1", "Temperature_lag_2", "Temperature_lag_3",
        "Temperature_lag_6", "Temperature_lag_24", "Temperature_diff_1",
        "Temperature_roll_mean_6", "Temperature_roll_std_6",
        "Temperature_roll_mean_24", "Temperature_roll_std_24",
        "Humidity_roll_mean_24", "Wind_roll_mean_6", "Precipitation_roll_sum_6",
    ]

    return df, feature_cols


# 8. Models, Metrics, Conformal Prediction, and Statistical Tests

def make_model(model_name):
    if model_name == "Ridge":
        return Ridge(alpha=1.0)
    if model_name == "MLP":
        return MLPRegressor(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            solver="adam",
            alpha=1e-4,
            batch_size=64,
            learning_rate_init=1e-3,
            max_iter=500,
            tol=1e-4,
            early_stopping=False,
            random_state=RANDOM_STATE,
        )
    raise ValueError(f"Unknown model name: {model_name}")


def calculate_metrics(y_true, y_pred):
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R2": float(r2_score(y_true, y_pred)) if len(y_true) >= 2 else np.nan,
    }


def compute_conformal_interval(y_val, val_pred, y_test, test_pred, alpha=CONFORMAL_ALPHA):
    residuals = np.abs(np.asarray(y_val, dtype=float) - np.asarray(val_pred, dtype=float))
    residuals = residuals[np.isfinite(residuals)]
    n = len(residuals)

    # Finite-sample split conformal requires (n + 1) * (1 - alpha) <= n
    # (for alpha=0.10, n >= 9). Never clamp to max residual when unestimable.
    if n < 2 or (n + 1) * (1.0 - alpha) > n:
        return np.nan, np.nan, np.nan, np.nan, np.nan, (None, None)

    q_level = float(np.ceil((n + 1) * (1.0 - alpha)) / n)
    q = float(np.quantile(residuals, q_level, method="higher"))
    if not np.isfinite(q) or q < 0.0:
        return np.nan, np.nan, np.nan, np.nan, np.nan, (None, None)

    test_pred_arr = np.asarray(test_pred, dtype=float)
    y_test_arr = np.asarray(y_test, dtype=float)

    lower = test_pred_arr - q
    upper = test_pred_arr + q

    picp = float(np.mean((y_test_arr >= lower) & (y_test_arr <= upper)))
    mpiw = float(np.mean(upper - lower))

    tau_low = alpha / 2.0
    tau_high = 1.0 - alpha / 2.0
    low_loss = np.where(
        y_test_arr >= lower,
        tau_low * (y_test_arr - lower),
        (1.0 - tau_low) * (lower - y_test_arr),
    )
    high_loss = np.where(
        y_test_arr >= upper,
        tau_high * (y_test_arr - upper),
        (1.0 - tau_high) * (upper - y_test_arr),
    )
    pinball = float(0.5 * (np.mean(low_loss) + np.mean(high_loss)))

    return q, q_level, picp, mpiw, pinball, (lower, upper)


def diebold_mariano_test(y_true, pred1, pred2):
    e1 = np.asarray(y_true) - np.asarray(pred1)
    e2 = np.asarray(y_true) - np.asarray(pred2)
    d = e1 ** 2 - e2 ** 2
    T = len(d)
    if T < 10:
        return np.nan, np.nan

    d_mean = float(np.mean(d))
    max_lag = int(np.floor(4.0 * (T / 100.0) ** (2.0 / 9.0)))
    gamma0 = float(np.var(d, ddof=0))
    var_nw = gamma0

    for lag in range(1, max_lag + 1):
        if lag >= T:
            break
        cov = float(np.mean((d[lag:] - d_mean) * (d[:-lag] - d_mean)))
        weight = 1.0 - lag / (max_lag + 1.0)
        var_nw += 2.0 * weight * cov

    if var_nw <= 1e-12:
        return np.nan, np.nan

    dm_stat = d_mean / np.sqrt(var_nw / T)
    p_val = float(2.0 * (1.0 - norm.cdf(abs(dm_stat))))
    return float(dm_stat), p_val


def run_ljung_box(residuals, lags=(6, 24)):
    r = pd.Series(residuals).dropna()
    if len(r) <= max(lags):
        return np.nan, np.nan, np.nan, np.nan

    try:
        lb = acorr_ljungbox(r, lags=list(lags), return_df=True)
        stat_6 = float(lb.loc[6, "lb_stat"]) if 6 in lb.index else np.nan
        p_6 = float(lb.loc[6, "lb_pvalue"]) if 6 in lb.index else np.nan
        stat_24 = float(lb.loc[24, "lb_stat"]) if 24 in lb.index else np.nan
        p_24 = float(lb.loc[24, "lb_pvalue"]) if 24 in lb.index else np.nan
        return stat_6, p_6, stat_24, p_24
    except Exception:
        return np.nan, np.nan, np.nan, np.nan


# 9. Temporal Dataset Construction

def prepare_horizon_data(feature_df, feature_cols, horizon):
    data = feature_df.copy()
    data["Target"] = data[TARGET].shift(-horizon)
    data["Target_Time"] = data.index + pd.Timedelta(hours=horizon)
    data["SeasonalNaive"] = data[TARGET].shift(24 - horizon)

    data = data.dropna(subset=feature_cols + ["Target"])

    feature_time = data.index
    target_time = data["Target_Time"]

    train_mask = (feature_time < TRAIN_END) & (target_time < TRAIN_END)
    val_mask = (feature_time >= TRAIN_END) & (feature_time < VAL_END) & (target_time < VAL_END)
    test_mask = feature_time >= VAL_END

    train_df = data.loc[train_mask].copy()
    val_df = data.loc[val_mask].copy()
    test_df = data.loc[test_mask].copy()

    if len(train_df) < MIN_TRAIN_SAMPLES:
        raise ValueError(f"Horizon {horizon}h: insufficient training samples ({len(train_df)})")
    if len(val_df) < MIN_VAL_SAMPLES:
        raise ValueError(f"Horizon {horizon}h: insufficient validation samples ({len(val_df)})")
    if len(test_df) < MIN_TEST_SAMPLES:
        raise ValueError(f"Horizon {horizon}h: insufficient test samples ({len(test_df)})")

    return train_df, val_df, test_df


# 10. Model Training, Selection, Evaluation, and Diagnostics

def train_evaluate_horizon(feature_df, feature_cols, city, horizon, run_id):
    print(f"\nTraining {city}, horizon = {horizon}h")

    train_df, val_df, test_df = prepare_horizon_data(feature_df, feature_cols, horizon)
    print(
        f"  Samples -> Train: {len(train_df)}, "
        f"Val: {len(val_df)}, Test: {len(test_df)}"
    )

    X_train, y_train = train_df[feature_cols], train_df["Target"]
    X_val, y_val = val_df[feature_cols], val_df["Target"]
    X_test, y_test = test_df[feature_cols], test_df["Target"]

    if not (
        np.isfinite(y_train.to_numpy(dtype=float)).all()
        and np.isfinite(y_val.to_numpy(dtype=float)).all()
        and np.isfinite(y_test.to_numpy(dtype=float)).all()
    ):
        raise ValueError(f"{city} h={horizon}h: non-finite target values")

    if not np.isfinite(X_train.to_numpy(dtype=float)).all():
        raise ValueError(f"{city} h={horizon}h: non-finite values in X_train")
    if not np.isfinite(X_val.to_numpy(dtype=float)).all():
        raise ValueError(f"{city} h={horizon}h: non-finite values in X_val")
    if not np.isfinite(X_test.to_numpy(dtype=float)).all():
        raise ValueError(f"{city} h={horizon}h: non-finite values in X_test")

    persist_val_pred = X_val[TARGET].values
    persist_test_pred = X_test[TARGET].values
    seasonal_val_pred = val_df["SeasonalNaive"].values
    seasonal_test_pred = test_df["SeasonalNaive"].values

    val_preds = {
        "Persistence": persist_val_pred,
        "SeasonalNaive": seasonal_val_pred,
    }
    test_preds = {
        "Persistence": persist_test_pred,
        "SeasonalNaive": seasonal_test_pred,
    }

    # Unified model: fit scaler and candidate models on training period (Jan-Mar) only,
    # select the best model on validation period (Apr), and reuse the SAME fitted
    # scaler/model for conformal calibration and test evaluation (May).
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)

    if not (
        np.isfinite(X_train_s).all()
        and np.isfinite(X_val_s).all()
        and np.isfinite(X_test_s).all()
    ):
        raise ValueError(f"{city} h={horizon}h: non-finite values after StandardScaler")

    validation_scores = {}
    fitted_models = {}

    for model_name in TRAINABLE_MODELS:
        model = make_model(model_name)
        start = time.time()
        model.fit(X_train_s, y_train)
        val_pred = model.predict(X_val_s)
        test_pred = model.predict(X_test_s)

        if not (np.isfinite(val_pred).all() and np.isfinite(test_pred).all()):
            raise ValueError(f"{city} h={horizon}h: non-finite predictions from {model_name}")

        val_metrics = calculate_metrics(y_val, val_pred)
        validation_scores[model_name] = val_metrics["RMSE"]
        val_preds[model_name] = val_pred
        test_preds[model_name] = test_pred
        fitted_models[model_name] = model
        print(
            f"  {model_name} validation RMSE = {val_metrics['RMSE']:.4f} "
            f"({time.time() - start:.2f}s)"
        )

    best_model_name = min(validation_scores, key=validation_scores.get)
    best_model = fitted_models[best_model_name]
    test_pred = test_preds[best_model_name]
    test_metrics = calculate_metrics(y_test, test_pred)
    print(f"  Selected model: {best_model_name}")

    print(
        f"  {best_model_name} test RMSE = {test_metrics['RMSE']:.4f} | "
        f"Persistence test RMSE = {calculate_metrics(y_test, persist_test_pred)['RMSE']:.4f}"
    )

    metric_rows = []
    conformal_bounds = {}
    q_levels = {}

    for model_name in MODEL_NAMES:
        base_metrics = calculate_metrics(y_test, test_preds[model_name])
        q, q_level, picp, mpiw, pinball, bounds = compute_conformal_interval(
            y_val, val_preds[model_name], y_test, test_preds[model_name]
        )
        conformal_bounds[model_name] = bounds
        q_levels[model_name] = q_level

        metric_rows.append({
            "Run_ID": run_id,
            "City": city,
            "Horizon": horizon,
            "Model": model_name,
            **base_metrics,
            "Conformal_Q": q,
            "PICP_90": picp,
            "MPIW_90": mpiw,
            "Pinball_90": pinball,
        })

    dm_rows = []
    for model_name in TRAINABLE_MODELS:
        for baseline_name in BASELINES:
            dm_stat, dm_p = diebold_mariano_test(
                y_test,
                test_preds[model_name],
                test_preds[baseline_name],
            )
            dm_rows.append({
                "Run_ID": run_id,
                "City": city,
                "Horizon": horizon,
                "Model": model_name,
                "Baseline": baseline_name,
                "DM_Stat": dm_stat,
                "P_Value": dm_p,
                "Significant_At_5pct": bool(dm_p < 0.05) if not np.isnan(dm_p) else np.nan,
                "Model_Error_Lower": bool(dm_stat < 0) if not np.isnan(dm_stat) else np.nan,
            })

    lb_rows = []
    for model_name in MODEL_NAMES:
        residuals = np.asarray(y_test) - np.asarray(test_preds[model_name])
        stat_6, p_6, stat_24, p_24 = run_ljung_box(residuals)
        lb_rows.append({
            "Run_ID": run_id,
            "City": city,
            "Horizon": horizon,
            "Model": model_name,
            "LB_Lag6_Stat": stat_6,
            "LB_Lag6_PValue": p_6,
            "LB_Lag24_Stat": stat_24,
            "LB_Lag24_PValue": p_24,
            "Residual_WhiteNoise_At_5pct": (
                bool((p_6 > 0.05) and (p_24 > 0.05))
                if not (np.isnan(p_6) or np.isnan(p_24))
                else np.nan
            ),
        })

    prediction_df = pd.DataFrame({
        "Run_ID": run_id,
        "Feature_Time": X_test.index,
        "Target_Time": test_df["Target_Time"].values,
        "Horizon": horizon,
        "Actual": y_test.values,
        "Persistence": persist_test_pred,
        "SeasonalNaive": seasonal_test_pred,
        "Predicted": test_pred,
    })

    if conformal_bounds.get(best_model_name) is not None:
        lower, upper = conformal_bounds[best_model_name]
        if lower is not None and upper is not None:
            prediction_df["Lower"] = lower
            prediction_df["Upper"] = upper

    prediction_df["Residual"] = prediction_df["Actual"] - prediction_df["Predicted"]

    best_metric_row = next(
        row for row in metric_rows if row["Model"] == best_model_name
    )
    q_best = best_metric_row["Conformal_Q"]

    artifact = {
        "run_id": run_id,
        "city": city,
        "horizon": horizon,
        "target": TARGET,
        "model_name": best_model_name,
        "model": best_model,
        "scaler": scaler,
        "feature_cols": feature_cols,
        "training_basis": "train_only_unified_with_calibration",
        "selection_basis": "validation_rmse",
        "calibration_basis": "validation_residuals_same_model_shared_with_selection",
        "validation_scores": validation_scores,
        "val_rmse": validation_scores[best_model_name],
        "conformal_alpha": CONFORMAL_ALPHA,
        "conformal_q_level": q_levels[best_model_name],
        "conformal_q": q_best,
        "input_time_boundary": (
            "Features use observations available up to and including time t "
            "to predict temperature at time t+h."
        ),
        "train_range": (str(train_df.index.min()), str(train_df.index.max())),
        "validation_range": (str(val_df.index.min()), str(val_df.index.max())),
        "test_range": (str(test_df.index.min()), str(test_df.index.max())),
    }

    return (
        metric_rows,
        dm_rows,
        lb_rows,
        prediction_df,
        artifact,
        validation_scores,
        calculate_metrics(y_val, persist_val_pred),
    )


# 11. Visualization

def plot_prediction_results(prediction_df, city, model_name, horizon):
    fig, axes = plt.subplots(2, 1, figsize=(15, 9), sharex=True)

    axes[0].plot(
        prediction_df["Target_Time"],
        prediction_df["Actual"],
        label="Actual",
        linewidth=1,
    )
    axes[0].plot(
        prediction_df["Target_Time"],
        prediction_df["Predicted"],
        label=model_name,
        linewidth=1,
    )

    if "Lower" in prediction_df.columns and "Upper" in prediction_df.columns:
        axes[0].fill_between(
            prediction_df["Target_Time"],
            prediction_df["Lower"],
            prediction_df["Upper"],
            alpha=0.2,
            label="90% Conformal PI",
        )

    axes[0].set_title(f"{city} - {model_name} Prediction (h={horizon}h, Test Hold-out)")
    axes[0].set_ylabel("Temperature (°C)")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(
        prediction_df["Target_Time"],
        prediction_df["Residual"],
        linewidth=0.8,
    )
    axes[1].axhline(0, linestyle="--", linewidth=1)
    axes[1].set_title("Residuals")
    axes[1].set_ylabel("Residual (°C)")
    axes[1].set_xlabel("Target Time")
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(
        os.path.join(FIGURE_DIR, f"{city}_h{horizon}_prediction_residual.png"),
        dpi=200,
    )
    plt.close()


def plot_multistep_rmse(metrics_df):
    if metrics_df.empty:
        return

    models = MODEL_NAMES
    horizons = sorted(metrics_df["Horizon"].unique())

    fig, axes = plt.subplots(
        len(CITIES),
        1,
        figsize=(12, 4 * len(CITIES)),
        sharex=True,
    )
    if len(CITIES) == 1:
        axes = [axes]

    for ax, city in zip(axes, CITIES):
        city_df = metrics_df[metrics_df["City"] == city]
        x = np.arange(len(horizons))
        width = 0.20

        for i, model_name in enumerate(models):
            values = []
            for h in horizons:
                row = city_df[
                    (city_df["Horizon"] == h) & (city_df["Model"] == model_name)
                ]
                values.append(row["RMSE"].iloc[0] if not row.empty else np.nan)
            ax.bar(x + (i - 1.5) * width, values, width, label=model_name)

        ax.set_xticks(x)
        ax.set_xticklabels([f"{h}h" for h in horizons])
        ax.set_ylabel("Test RMSE (°C)")
        ax.set_title(f"{city}: Multi-step Forecasting RMSE")
        ax.legend()
        ax.grid(axis="y", alpha=0.3)

    axes[-1].set_xlabel("Forecast Horizon")
    plt.tight_layout()
    plt.savefig(
        os.path.join(FIGURE_DIR, "multistep_rmse_comparison.png"),
        dpi=200,
    )
    plt.close()


# 12. Stratified Error Analysis

def calculate_stratified_metrics(prediction_df, city, model_name):
    df = prediction_df.copy()
    df["Target_Time"] = pd.to_datetime(df["Target_Time"])

    hour = df["Target_Time"].dt.hour
    df["Period"] = np.where((hour >= 6) & (hour < 18), "Day", "Night")

    if "Precipitation_mm" in df.columns:
        df["Weather"] = np.select(
            [
                df["Precipitation_mm"].isna(),
                df["Precipitation_mm"] > 0.1,
            ],
            [
                "Unknown",
                "Rainy",
            ],
            default="Non-Rainy",
        )
    else:
        df["Weather"] = "All"

    results = []

    for group_col in ["Period", "Weather"]:
        for group_name, g in df.groupby(group_col):
            if len(g) < 2:
                continue
            results.append({
                "City": city,
                "Model": model_name,
                "Group_Type": group_col,
                "Group": group_name,
                "Samples": len(g),
                **calculate_metrics(g["Actual"], g["Predicted"]),
            })

    return results


# 13. Combination-level Integrity Checks

def check_combination_integrity(df, key_cols, label, run_id):
    if df.empty:
        print(f"FAIL: {label} is empty (run_id={run_id}).")
        return False

    run_df = df[df["Run_ID"] == run_id] if "Run_ID" in df.columns else df

    if key_cols == ["City", "Horizon"]:
        expected_keys = {(city, h) for city in CITIES for h in HORIZONS}
    elif key_cols == ["City", "Horizon", "Model"]:
        expected_keys = {
            (city, h, m) for city in CITIES for h in HORIZONS for m in MODEL_NAMES
        }
    elif key_cols == ["City", "Horizon", "Model", "Baseline"]:
        expected_keys = {
            (city, h, m, b)
            for city in CITIES
            for h in HORIZONS
            for m in TRAINABLE_MODELS
            for b in BASELINES
        }
    else:
        raise ValueError(f"Unsupported key_cols: {key_cols}")

    observed_tuples = [tuple(row) for row in run_df[key_cols].itertuples(index=False, name=None)]
    counts = Counter(observed_tuples)
    observed_set = set(counts.keys())

    missing = sorted(expected_keys - observed_set)
    duplicates = sorted(k for k, cnt in counts.items() if cnt > 1)

    ok = True
    if missing:
        ok = False
        print(f"FAIL: {label} missing {len(missing)} combinations: {missing[:6]}")
    if duplicates:
        ok = False
        print(f"FAIL: {label} has {len(duplicates)} duplicate combinations: {duplicates[:6]}")
    if ok:
        print(f"OK: {label} complete & unique ({len(observed_tuples)}/{len(expected_keys)}).")
    return ok


def check_h1_prediction_csvs(run_id):
    ok = True
    for city in CITIES:
        pred_path = os.path.join(RESULT_DIR, f"{city}_h1_predictions.csv")
        if not os.path.exists(pred_path):
            ok = False
            print(f"FAIL: Missing {city}_h1_predictions.csv")
            continue
        df = pd.read_csv(pred_path)
        if "Run_ID" not in df.columns or df.empty:
            ok = False
            print(f"FAIL: Invalid or empty {city}_h1_predictions.csv")
            continue
        bad_runs = sorted(set(df["Run_ID"].astype(str)) - {run_id})
        if bad_runs:
            ok = False
            print(f"FAIL: {city}_h1_predictions.csv Run_ID mismatch: {bad_runs}")
    if ok:
        print(f"OK: All {len(CITIES)} h1_predictions.csv match run_id={run_id}.")
    return ok


# 14. Main Pipeline

def main():
    run_id = uuid.uuid4().hex[:8]
    create_output_dirs()
    clear_owned_outputs()
    input_path = find_input_csv()

    print(f"Starting Project A run_id={run_id}")
    print("\nLoading dataset...")
    raw_df = load_data(input_path)

    all_eda = []
    all_adf = []
    all_metrics = []
    all_dm = []
    all_lb = []
    all_strat = []
    all_val = []
    failures = []
    saved_run_artifacts = {}

    for city in CITIES:
        print("\n" + "-" * 60)
        print(f"Processing city: {city}")
        print("-" * 60)

        df_city = raw_df[
            raw_df["City"].astype(str).str.strip().str.lower() == city.lower()
        ].copy()

        if df_city.empty:
            msg = "No data found for city"
            print(f"Warning: {msg}: {city}. Skipping.")
            failures.append((city, "ALL", msg))
            continue

        try:
            hourly = clean_and_resample(df_city, TRAIN_END)
            hourly.to_csv(
                os.path.join(DATA_DIR, f"{city}_hourly.csv"),
                index_label="Date_Time",
            )
            complete_rows = int(hourly[BASE_COLS].notna().all(axis=1).sum())
            print(
                f"{city}: {len(hourly)} hourly rows, "
                f"{complete_rows} complete rows"
            )

            all_eda.append(generate_eda(hourly, city))
            all_adf.extend(run_adf_test(hourly, city))

            feature_df, feature_cols = build_features(hourly)

            for horizon in HORIZONS:
                try:
                    (
                        metric_rows,
                        dm_rows,
                        lb_rows,
                        prediction_df,
                        artifact,
                        val_scores,
                        persist_val,
                    ) = train_evaluate_horizon(
                        feature_df,
                        feature_cols,
                        city,
                        horizon,
                        run_id,
                    )

                    all_metrics.extend(metric_rows)
                    all_dm.extend(dm_rows)
                    all_lb.extend(lb_rows)

                    target_index = pd.DatetimeIndex(prediction_df["Target_Time"])
                    prediction_df["Precipitation_mm"] = feature_df[
                        "Precipitation_mm"
                    ].reindex(target_index).values

                    best_model_name = artifact["model_name"]

                    model_path = os.path.join(
                        MODEL_DIR, f"{city}_best_h{horizon}.joblib"
                    )
                    joblib.dump(artifact, model_path)
                    saved_run_artifacts[(city, horizon)] = model_path
                    print(f"Saved model artifact: {model_path}")

                    if horizon == 1:
                        prediction_df.to_csv(
                            os.path.join(RESULT_DIR, f"{city}_h1_predictions.csv"),
                            index=False,
                        )

                        plot_prediction_results(
                            prediction_df,
                            city,
                            best_model_name,
                            horizon,
                        )

                        all_strat.extend(
                            calculate_stratified_metrics(
                                prediction_df,
                                city,
                                best_model_name,
                            )
                        )

                        persistence_df = prediction_df.copy()
                        persistence_df["Predicted"] = persistence_df["Persistence"]
                        all_strat.extend(
                            calculate_stratified_metrics(
                                persistence_df,
                                city,
                                "Persistence",
                            )
                        )

                    all_val.append({
                        "Run_ID": run_id,
                        "City": city,
                        "Horizon": horizon,
                        "Selected_Model": best_model_name,
                        "Ridge_Val_RMSE": val_scores["Ridge"],
                        "MLP_Val_RMSE": val_scores["MLP"],
                        "Persistence_Val_RMSE": persist_val["RMSE"],
                    })

                except Exception as exc:
                    print(f"Error processing {city}, horizon {horizon}h: {exc}")
                    failures.append((city, horizon, str(exc)))
                    continue

        except Exception as exc:
            print(f"Error processing city {city}: {exc}")
            failures.append((city, "ALL", str(exc)))
            continue

    if all_eda:
        pd.DataFrame(all_eda).to_csv(
            os.path.join(RESULT_DIR, "eda_summary.csv"),
            index=False,
        )

    if all_adf:
        pd.DataFrame(all_adf).to_csv(
            os.path.join(RESULT_DIR, "adf_results.csv"),
            index=False,
        )

    val_df = pd.DataFrame(all_val)
    if not val_df.empty:
        val_df.to_csv(
            os.path.join(RESULT_DIR, "validation_model_selection.csv"),
            index=False,
        )

    metrics_df = pd.DataFrame(all_metrics)
    if not metrics_df.empty:
        metrics_df.to_csv(
            os.path.join(RESULT_DIR, "metrics_main.csv"),
            index=False,
        )
        plot_multistep_rmse(metrics_df)

    dm_df = pd.DataFrame(all_dm)
    if not dm_df.empty:
        dm_df.to_csv(
            os.path.join(RESULT_DIR, "dm_tests.csv"),
            index=False,
        )

    lb_df = pd.DataFrame(all_lb)
    if not lb_df.empty:
        lb_df.to_csv(
            os.path.join(RESULT_DIR, "ljung_box_results.csv"),
            index=False,
        )

    if all_strat:
        pd.DataFrame(all_strat).to_csv(
            os.path.join(RESULT_DIR, "stratified_metrics.csv"),
            index=False,
        )

    print("\n" + "-" * 60)
    print(f"Pipeline finished (run_id={run_id}) with integrity checks.")
    print("Output directory:", OUTPUT_DIR)

    all_ok = True
    all_ok &= check_combination_integrity(val_df, ["City", "Horizon"], "validation_model_selection", run_id)
    all_ok &= check_combination_integrity(metrics_df, ["City", "Horizon", "Model"], "metrics_main", run_id)
    all_ok &= check_combination_integrity(dm_df, ["City", "Horizon", "Model", "Baseline"], "dm_tests", run_id)
    all_ok &= check_combination_integrity(lb_df, ["City", "Horizon", "Model"], "ljung_box_results", run_id)
    all_ok &= check_h1_prediction_csvs(run_id)

    missing_artifacts = []
    mismatched_artifacts = []
    for city in CITIES:
        for horizon in HORIZONS:
            expected_path = os.path.join(MODEL_DIR, f"{city}_best_h{horizon}.joblib")
            if saved_run_artifacts.get((city, horizon)) != expected_path or not os.path.exists(expected_path):
                missing_artifacts.append(f"{city}_best_h{horizon}.joblib")
                continue
            loaded = joblib.load(expected_path)
            if loaded.get("run_id") != run_id:
                mismatched_artifacts.append(f"{city}_best_h{horizon}.joblib")

    if missing_artifacts:
        all_ok = False
        print("FAIL: Missing artifacts from this run:", missing_artifacts)
    if mismatched_artifacts:
        all_ok = False
        print("FAIL: Stale run_id artifacts detected:", mismatched_artifacts)
    if not missing_artifacts and not mismatched_artifacts:
        print(f"OK: All {len(CITIES) * len(HORIZONS)} model artifacts belong to run_id={run_id}.")

    if failures:
        all_ok = False
        print("\nRecorded failures:")
        for city, horizon, reason in failures:
            print(f"  - City={city}, Horizon={horizon}: {reason}")

    if all_ok and not failures:
        print(f"\nRUN SUCCESSFUL (run_id={run_id})")
    else:
        print(f"\nRUN INCOMPLETE (run_id={run_id})")

    if not metrics_df.empty:
        print("\nTest performance summary:")
        print(
            metrics_df[
                ["City", "Horizon", "Model", "MAE", "RMSE", "R2", "PICP_90", "MPIW_90"]
            ].to_string(index=False)
        )


if __name__ == "__main__":
    main()