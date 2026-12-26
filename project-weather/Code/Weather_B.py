import os
import uuid
import warnings
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import wasserstein_distance
from sklearn.preprocessing import StandardScaler

from Weather import (
    OUTPUT_DIR,
    CITIES,
    TARGET,
    HORIZONS,
    RANDOM_STATE,
    TRAIN_END,
    VAL_END,
    CONFORMAL_ALPHA,
    MIN_TRAIN_SAMPLES,
    MIN_VAL_SAMPLES,
    MIN_TEST_SAMPLES,
    find_input_csv,
    load_data,
    clean_and_resample,
    build_features,
    make_model,
    calculate_metrics,
    compute_conformal_interval,
)

warnings.filterwarnings("default")


# 1. Project B Configuration

LOCO_DIR = os.path.join(OUTPUT_DIR, "loco")
LOCO_RESULT_DIR = os.path.join(LOCO_DIR, "results")
LOCO_FIG_DIR = os.path.join(LOCO_DIR, "figures")

os.makedirs(LOCO_RESULT_DIR, exist_ok=True)
os.makedirs(LOCO_FIG_DIR, exist_ok=True)

FOLDS = [
    {"fold": 1, "sources": ["Phoenix", "Houston"], "target": "Chicago"},
    {"fold": 2, "sources": ["Houston", "Chicago"], "target": "Phoenix"},
    {"fold": 3, "sources": ["Phoenix", "Chicago"], "target": "Houston"},
]

FEWSHOT_BUDGETS = [0.05, 0.10, 0.20]
BASELINES = ["Persistence", "SeasonalNaive"]
N_BOOTSTRAP = 500
BOOTSTRAP_BLOCK_SIZE = 24

EXPECTED_CSVS = [
    "loco_metrics.csv",
    "transfer_comparison.csv",
    "loco_macro_summary.csv",
    "fewshot_curve.csv",
    "distribution_shift.csv",
    "transfer_bootstrap.csv",
]

REPRESENTATIVE_CITY = "Chicago"
REPRESENTATIVE_FOLD = 1


def clear_loco_owned_outputs():
    """Remove only files owned by Project B LOCO runs without touching Project A."""
    for fname in EXPECTED_CSVS:
        fpath = os.path.join(LOCO_RESULT_DIR, fname)
        if os.path.exists(fpath):
            os.remove(fpath)

    owned_figs = [
        "loco_generalization_comparison.png",
        "fewshot_learning_curve.png",
        "shift_vs_degradation.png",
    ] + [
        f"{REPRESENTATIVE_CITY}_h{h}_transfer_prediction_residual.png"
        for h in HORIZONS
    ]
    for fname in owned_figs:
        fpath = os.path.join(LOCO_FIG_DIR, fname)
        if os.path.exists(fpath):
            os.remove(fpath)


# 2. Helper Functions

def prepare_city_horizon(feature_df, feature_cols, horizon):
    data = feature_df.copy().sort_index()
    data["Target"] = data[TARGET].shift(-horizon)
    data["Target_Time"] = data.index + pd.Timedelta(hours=horizon)
    data["SeasonalNaive"] = data[TARGET].shift(24 - horizon)
    data = data.dropna(subset=feature_cols + ["Target"])

    feature_time = data.index
    target_time = data["Target_Time"]

    train_mask = (feature_time < TRAIN_END) & (target_time < TRAIN_END)
    val_mask = (
        (feature_time >= TRAIN_END)
        & (feature_time < VAL_END)
        & (target_time < VAL_END)
    )
    test_mask = feature_time >= VAL_END

    train_df = data.loc[train_mask].copy().sort_index()
    val_df = data.loc[val_mask].copy().sort_index()
    test_df = data.loc[test_mask].copy().sort_index()

    if len(train_df) < MIN_TRAIN_SAMPLES:
        raise ValueError(f"Horizon {horizon}h: insufficient training samples ({len(train_df)})")
    if len(val_df) < MIN_VAL_SAMPLES:
        raise ValueError(f"Horizon {horizon}h: insufficient validation samples ({len(val_df)})")
    if len(test_df) < MIN_TEST_SAMPLES:
        raise ValueError(f"Horizon {horizon}h: insufficient test samples ({len(test_df)})")

    return train_df, val_df, test_df


def _check_finite_split(df, feature_cols, label):
    if not np.isfinite(df[feature_cols].to_numpy(dtype=float)).all():
        raise ValueError(f"Non-finite feature values in {label}")
    if not np.isfinite(df["Target"].to_numpy(dtype=float)).all():
        raise ValueError(f"Non-finite target values in {label}")


def fit_models_and_select(train_df, select_val_df, cal_df, test_df, feature_cols):
    _check_finite_split(train_df, feature_cols, "train_df")
    _check_finite_split(select_val_df, feature_cols, "select_val_df")
    _check_finite_split(cal_df, feature_cols, "cal_df")
    _check_finite_split(test_df, feature_cols, "test_df")

    scaler = StandardScaler()
    X_train = scaler.fit_transform(train_df[feature_cols])
    X_select = scaler.transform(select_val_df[feature_cols])
    X_cal = scaler.transform(cal_df[feature_cols])
    X_test = scaler.transform(test_df[feature_cols])

    if not (
        np.isfinite(X_train).all()
        and np.isfinite(X_select).all()
        and np.isfinite(X_cal).all()
        and np.isfinite(X_test).all()
    ):
        raise ValueError("Non-finite values after StandardScaler in Project B")

    y_train = train_df["Target"].to_numpy(dtype=float)

    models = {}
    for model_name in ["Ridge", "MLP"]:
        model = make_model(model_name)
        model.fit(X_train, y_train)
        models[model_name] = model

    val_scores = {}
    cal_preds = {}
    test_preds = {}

    for model_name in ["Ridge", "MLP"]:
        select_pred = models[model_name].predict(X_select)
        cal_pred = models[model_name].predict(X_cal)
        test_pred = models[model_name].predict(X_test)

        if not (
            np.isfinite(select_pred).all()
            and np.isfinite(cal_pred).all()
            and np.isfinite(test_pred).all()
        ):
            raise ValueError(f"Non-finite predictions from {model_name} in Project B")

        val_scores[model_name] = calculate_metrics(
            select_val_df["Target"].to_numpy(dtype=float),
            select_pred,
        )["RMSE"]
        cal_preds[model_name] = cal_pred
        test_preds[model_name] = test_pred

    best_model_name = min(val_scores, key=val_scores.get)

    return {
        "best_model_name": best_model_name,
        "val_scores": val_scores,
        "cal_pred": cal_preds[best_model_name],
        "test_pred": test_preds[best_model_name],
    }


def evaluate_with_conformal(cal_y, cal_pred, test_y, test_pred):
    q, q_level, picp, mpiw, pinball, _ = compute_conformal_interval(
        cal_y,
        cal_pred,
        test_y,
        test_pred,
        alpha=CONFORMAL_ALPHA,
    )
    metrics = calculate_metrics(test_y, test_pred)

    return {
        "MAE": metrics["MAE"],
        "RMSE": metrics["RMSE"],
        "R2": metrics["R2"],
        "Conformal_Q": q,
        "Conformal_Q_Level": q_level,
        "PICP_90": picp,
        "MPIW_90": mpiw,
        "Pinball_90": pinball,
    }


def compute_distribution_shift(source_train_df, target_train_df, feature_cols):
    scaler = StandardScaler()
    src_scaled = scaler.fit_transform(source_train_df[feature_cols])
    tgt_scaled = scaler.transform(target_train_df[feature_cols])

    mean_l2 = float(np.linalg.norm(src_scaled.mean(axis=0) - tgt_scaled.mean(axis=0)))
    std_l2 = float(np.linalg.norm(src_scaled.std(axis=0) - tgt_scaled.std(axis=0)))
    w_values = [
        wasserstein_distance(src_scaled[:, i], tgt_scaled[:, i])
        for i in range(len(feature_cols))
    ]

    return {
        "Mean_L2": mean_l2,
        "Std_L2": std_l2,
        "Wasserstein_Mean": float(np.mean(w_values)),
    }


def block_bootstrap_rmse_diff(
    y_true,
    pred_a,
    pred_b,
    times,
    block_size=BOOTSTRAP_BLOCK_SIZE,
    n_boot=N_BOOTSTRAP,
    random_state=RANDOM_STATE,
):
    y_true = np.asarray(y_true, dtype=float)
    pred_a = np.asarray(pred_a, dtype=float)
    pred_b = np.asarray(pred_b, dtype=float)
    times = pd.to_datetime(times)

    T = len(y_true)

    if not (
        len(pred_a) == T
        and len(pred_b) == T
        and len(times) == T
    ):
        raise ValueError("Bootstrap arrays and times have inconsistent lengths.")

    if T < block_size:
        return np.nan, np.nan, np.nan

    if not (
        np.isfinite(y_true).all()
        and np.isfinite(pred_a).all()
        and np.isfinite(pred_b).all()
    ):
        raise ValueError("Non-finite values in paired bootstrap inputs.")

    time_values = times.to_numpy(dtype="datetime64[ns]")
    one_hour = np.timedelta64(1, "h")

    # Only use blocks containing exactly 24 consecutive hourly observations.
    valid_starts = []

    for start in range(T - block_size + 1):
        block_times = time_values[start:start + block_size]

        if np.all(np.diff(block_times) == one_hour):
            valid_starts.append(start)

    if len(valid_starts) < 2:
        return np.nan, np.nan, np.nan

    rmse_a = float(np.sqrt(np.mean((y_true - pred_a) ** 2)))
    rmse_b = float(np.sqrt(np.mean((y_true - pred_b) ** 2)))
    point = rmse_a - rmse_b

    rng = np.random.RandomState(random_state)
    n_blocks = int(np.ceil(T / block_size))
    deltas = []

    for _ in range(n_boot):
        starts = rng.choice(valid_starts, size=n_blocks, replace=True)

        idx = np.concatenate([
            np.arange(start, start + block_size)
            for start in starts
        ])[:T]

        a_rmse = float(
            np.sqrt(np.mean((y_true[idx] - pred_a[idx]) ** 2))
        )

        b_rmse = float(
            np.sqrt(np.mean((y_true[idx] - pred_b[idx]) ** 2))
        )

        deltas.append(a_rmse - b_rmse)

    deltas = np.asarray(deltas, dtype=float)

    return (
        point,
        float(np.percentile(deltas, 2.5)),
        float(np.percentile(deltas, 97.5)),
    )


# 3. Plotting (Aligned with Project A Visual Standards)

def plot_loco_generalization_multistep(transfer_df):
    horizons = sorted(HORIZONS)
    fig, axes = plt.subplots(len(horizons), 2, figsize=(15, 4.5 * len(horizons)), sharex=True)
    if len(horizons) == 1:
        axes = np.array([axes])

    rmse_specs = [
        ("TargetOnly_RMSE", "Target-only"),
        ("SourceOnly_RMSE", "Source-only"),
        ("FewShot20_RMSE", "Few-shot 20%"),
        ("Persistence_RMSE", "Persistence"),
        ("SeasonalNaive_RMSE", "SeasonalNaive"),
    ]
    picp_specs = [
        ("TargetOnly_PICP90", "Target-only"),
        ("SourceOnly_PICP90", "Source-only"),
        ("FewShot20_PICP90", "Few-shot 20%"),
    ]

    for row_idx, h in enumerate(horizons):
        sub = transfer_df[transfer_df["Horizon"] == h].copy()
        cities = sub["Target_City"].tolist()
        x = np.arange(len(cities))

        ax_rmse = axes[row_idx, 0]
        w_rmse = 0.15
        for i, (col, label) in enumerate(rmse_specs):
            vals = sub[col].to_numpy(dtype=float) if col in sub.columns else np.full(len(cities), np.nan)
            ax_rmse.bar(x + (i - 2.0) * w_rmse, vals, w_rmse, label=label)
        ax_rmse.set_xticks(x)
        ax_rmse.set_xticklabels(cities)
        ax_rmse.set_ylabel("RMSE (°C)")
        ax_rmse.set_title(f"LOCO RMSE Comparison (h={h}h)")
        ax_rmse.grid(axis="y", alpha=0.3)
        if row_idx == 0:
            ax_rmse.legend(fontsize=8)

        ax_picp = axes[row_idx, 1]
        w_picp = 0.24
        for i, (col, label) in enumerate(picp_specs):
            vals = sub[col].to_numpy(dtype=float) if col in sub.columns else np.full(len(cities), np.nan)
            ax_picp.bar(x + (i - 1.0) * w_picp, vals, w_picp, label=label)
        ax_picp.axhline(0.90, linestyle="--", color="red", label="Nominal 0.90")
        ax_picp.set_xticks(x)
        ax_picp.set_xticklabels(cities)
        ax_picp.set_ylabel("PICP_90")
        ax_picp.set_title(f"Empirical Coverage (h={h}h)")
        ax_picp.grid(axis="y", alpha=0.3)
        if row_idx == 0:
            ax_picp.legend(fontsize=8)

    axes[-1, 0].set_xlabel("Target City")
    axes[-1, 1].set_xlabel("Target City")
    plt.tight_layout()
    plt.savefig(os.path.join(LOCO_FIG_DIR, "loco_generalization_comparison.png"), dpi=200)
    plt.close()


def plot_fewshot_curve_multistep(fewshot_df):
    horizons = sorted(HORIZONS)
    fig, axes = plt.subplots(len(horizons), 2, figsize=(15, 4.5 * len(horizons)), sharex=True)
    if len(horizons) == 1:
        axes = np.array([axes])

    plot_df = fewshot_df.copy()
    plot_df["Budget_Num"] = plot_df["FewShot_Budget"].astype(str).str.rstrip("%").astype(float)

    for row_idx, h in enumerate(horizons):
        sub_h = plot_df[plot_df["Horizon"] == h]
        ax_rmse = axes[row_idx, 0]
        ax_picp = axes[row_idx, 1]

        for target_city, grp in sub_h.groupby("Target_City"):
            grp = grp.sort_values("Budget_Num")
            ax_rmse.plot(grp["Budget_Num"], grp["RMSE"], marker="o", label=target_city)
            ax_picp.plot(grp["Budget_Num"], grp["PICP_90"], marker="o", label=target_city)

        ax_rmse.set_ylabel("RMSE (°C)")
        ax_rmse.set_title(f"Few-shot Adaptation RMSE (h={h}h)")
        ax_rmse.grid(alpha=0.3)
        if row_idx == 0:
            ax_rmse.legend()

        ax_picp.axhline(0.90, linestyle="--", color="red", label="Nominal 0.90")
        ax_picp.set_ylabel("PICP_90")
        ax_picp.set_title(f"Few-shot Adaptation Coverage (h={h}h)")
        ax_picp.grid(alpha=0.3)
        if row_idx == 0:
            ax_picp.legend()

    axes[-1, 0].set_xlabel("Few-shot Budget (%)")
    axes[-1, 1].set_xlabel("Few-shot Budget (%)")
    plt.tight_layout()
    plt.savefig(os.path.join(LOCO_FIG_DIR, "fewshot_learning_curve.png"), dpi=200)
    plt.close()


def plot_shift_vs_degradation(shift_df):
    metrics = [
        ("Mean_L2", "Mean L2 Shift"),
        ("Std_L2", "Std L2 Shift"),
        ("Wasserstein_Mean", "Mean 1D Wasserstein Distance"),
    ]
    markers = {1: "o", 6: "s", 24: "^"}

    fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=True)
    for ax, (col, xlabel) in zip(axes, metrics):
        for h in sorted(HORIZONS):
            sub = shift_df[shift_df["Horizon"] == h]
            if not sub.empty:
                ax.scatter(
                    sub[col],
                    sub["RMSE_Degradation"],
                    marker=markers.get(h, "o"),
                    label=f"h={h}h",
                )
        ax.axhline(0, linestyle="--", color="red", linewidth=1)
        ax.set_xlabel(xlabel)
        ax.set_title(f"{xlabel} vs Degradation")
        ax.grid(alpha=0.3)
        ax.legend()

    axes[0].set_ylabel("RMSE Degradation (Source-only - Target-only, °C)")
    plt.tight_layout()
    plt.savefig(os.path.join(LOCO_FIG_DIR, "shift_vs_degradation.png"), dpi=200)
    plt.close()


def plot_representative_transfer_residual(
    horizon,
    times,
    y_true,
    preds_map,
    q_map,
):
    fig, axes = plt.subplots(2, 1, figsize=(15, 9), sharex=True)

    axes[0].plot(times, y_true, label="Actual", linewidth=1.1, color="black")

    styles = [
        ("Target-only", "none", "Target-only", "C0"),
        ("Source-only", "none", "Source-only", "C1"),
        ("Few-shot", "20%", "Few-shot 20%", "C2"),
    ]

    for strategy, budget, label, color in styles:
        key = (REPRESENTATIVE_FOLD, REPRESENTATIVE_CITY, horizon, strategy, budget)
        if key not in preds_map:
            continue
        pred = np.asarray(preds_map[key], dtype=float)
        axes[0].plot(times, pred, label=label, linewidth=0.95, color=color)

        q = q_map.get(key, np.nan)
        if q is not None and np.isfinite(q) and float(q) >= 0.0:
            q_val = float(q)
            axes[0].fill_between(
                times,
                pred - q_val,
                pred + q_val,
                alpha=0.14,
                color=color,
                label=f"{label} 90% PI",
            )

        res = np.asarray(y_true, dtype=float) - pred
        axes[1].plot(times, res, label=f"{label} residual", linewidth=0.8, color=color)

    axes[0].set_title(
        f"{REPRESENTATIVE_CITY} Transfer Prediction & 90% Conformal Intervals "
        f"(Fold {REPRESENTATIVE_FOLD}, h={horizon}h)"
    )
    axes[0].set_ylabel("Temperature (°C)")
    axes[0].legend(ncol=2, fontsize=8)
    axes[0].grid(alpha=0.3)

    axes[1].axhline(0, linestyle="--", linewidth=1, color="black")
    axes[1].set_title("Residuals (Actual - Predicted)")
    axes[1].set_ylabel("Residual (°C)")
    axes[1].set_xlabel("Target Time")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(
        os.path.join(
            LOCO_FIG_DIR,
            f"{REPRESENTATIVE_CITY}_h{horizon}_transfer_prediction_residual.png",
        ),
        dpi=200,
    )
    plt.close()


# 4. Integrity Checks

def check_loco_combinations(df, key_cols, expected_keys, label, run_id):
    if df.empty:
        print(f"FAIL: {label} is empty (run_id={run_id}).")
        return False

    run_df = df[df["Run_ID"] == run_id] if "Run_ID" in df.columns else df
    norm_df = run_df.copy()
    for col in key_cols:
        if col == "FewShot_Budget":
            norm_df[col] = norm_df[col].fillna("none").astype(str)

    observed = [tuple(r) for r in norm_df[key_cols].itertuples(index=False, name=None)]
    counts = Counter(observed)
    observed_set = set(counts.keys())

    missing = sorted(expected_keys - observed_set)
    duplicates = sorted(k for k, cnt in counts.items() if cnt > 1)
    unexpected = sorted(observed_set - expected_keys)

    ok = True
    if missing:
        ok = False
        print(f"FAIL: {label} missing {len(missing)} combinations: {missing[:6]}")
    if duplicates:
        ok = False
        print(f"FAIL: {label} has {len(duplicates)} duplicate combinations: {duplicates[:6]}")
    if unexpected:
        ok = False
        print(
            f"FAIL: {label} has {len(unexpected)} unexpected combinations: "
            f"{unexpected[:6]}"
        )
    if ok:
        print(f"OK: {label} complete & unique ({len(observed)}/{len(expected_keys)}).")
    return ok


def check_csv_artifacts_and_metrics(run_id):
    ok = True
    required_cols_map = {
        "loco_metrics.csv": [
            "Run_ID", "Fold", "Horizon", "Strategy",
            "MAE", "RMSE", "R2",
            "Conformal_Q", "PICP_90", "MPIW_90", "Pinball_90",
        ],
        "transfer_comparison.csv": [
            "Run_ID", "Fold", "Horizon",
            "TargetOnly_RMSE", "SourceOnly_RMSE", "FewShot20_RMSE",
            "TargetOnly_PICP90", "SourceOnly_PICP90", "FewShot20_PICP90",
        ],
        "loco_macro_summary.csv": [
            "Run_ID", "Horizon",
            "TargetOnly_RMSE_Mean", "SourceOnly_RMSE_Mean", "FewShot20_RMSE_Mean",
        ],
        "fewshot_curve.csv": [
            "Run_ID", "Fold", "Horizon", "FewShot_Budget",
            "RMSE", "PICP_90", "MPIW_90", "Pinball_90",
        ],
        "distribution_shift.csv": [
            "Run_ID", "Fold", "Horizon",
            "Mean_L2", "Std_L2", "Wasserstein_Mean", "RMSE_Degradation",
        ],
        "transfer_bootstrap.csv": [
            "Run_ID", "Fold", "Horizon",
            "Comparison", "Delta_RMSE", "CI_Low", "CI_High",
        ],
    }
    numeric_check_map = {
        "loco_metrics.csv": ["MAE", "RMSE"],
        "transfer_comparison.csv": ["TargetOnly_RMSE", "SourceOnly_RMSE", "FewShot20_RMSE"],
        "loco_macro_summary.csv": ["TargetOnly_RMSE_Mean", "SourceOnly_RMSE_Mean", "FewShot20_RMSE_Mean"],
        "fewshot_curve.csv": ["RMSE"],
        "distribution_shift.csv": ["Mean_L2", "Std_L2", "Wasserstein_Mean", "RMSE_Degradation"],
        "transfer_bootstrap.csv": ["Delta_RMSE", "CI_Low", "CI_High"],
    }

    for fname in EXPECTED_CSVS:
        fpath = os.path.join(LOCO_RESULT_DIR, fname)
        if not os.path.exists(fpath):
            ok = False
            print(f"FAIL: missing output CSV: {fname}")
            continue
        df = pd.read_csv(fpath)
        if df.empty:
            ok = False
            print(f"FAIL: empty output CSV: {fname}")
            continue
        req_cols = required_cols_map[fname]
        missing_cols = [c for c in req_cols if c not in df.columns]
        if missing_cols:
            ok = False
            print(f"FAIL: {fname} missing columns: {missing_cols}")
            continue
        bad_runs = sorted(set(df["Run_ID"].astype(str)) - {run_id})
        if bad_runs:
            ok = False
            print(f"FAIL: {fname} Run_ID mismatch: {bad_runs}")
        for col in numeric_check_map[fname]:
            vals = df[col].to_numpy(dtype=float)
            if not np.isfinite(vals).all():
                ok = False
                print(f"FAIL: {fname} has non-finite values in {col}")

    metrics_path = os.path.join(LOCO_RESULT_DIR, "loco_metrics.csv")

    if os.path.exists(metrics_path):
        check_df = pd.read_csv(metrics_path)

        required_metric_cols = {
            "Strategy",
            "Conformal_Q",
            "PICP_90",
            "MPIW_90",
            "Pinball_90",
        }

        if required_metric_cols.issubset(check_df.columns):
            model_mask = check_df["Strategy"].isin(
                ["Target-only", "Source-only", "Few-shot"]
            )

            conformal_cols = [
                "Conformal_Q",
                "PICP_90",
                "MPIW_90",
                "Pinball_90",
            ]

            for col in conformal_cols:
                vals = check_df.loc[model_mask, col].to_numpy(dtype=float)

                if not np.isfinite(vals).all():
                    ok = False
                    print(f"FAIL: non-finite conformal values in {col}")

            if model_mask.any():
                q_values = check_df.loc[
                    model_mask, "Conformal_Q"
                ].to_numpy(dtype=float)

                picp_values = check_df.loc[
                    model_mask, "PICP_90"
                ].to_numpy(dtype=float)

                mpiw_values = check_df.loc[
                    model_mask, "MPIW_90"
                ].to_numpy(dtype=float)

                pinball_values = check_df.loc[
                    model_mask, "Pinball_90"
                ].to_numpy(dtype=float)

                if (q_values < 0).any():
                    ok = False
                    print("FAIL: negative Conformal_Q values")

                if ((picp_values < 0) | (picp_values > 1)).any():
                    ok = False
                    print("FAIL: PICP_90 outside [0, 1]")

                if (mpiw_values < 0).any():
                    ok = False
                    print("FAIL: negative MPIW_90 values")

                if (pinball_values < 0).any():
                    ok = False
                    print("FAIL: negative Pinball_90 values")
        else:
            ok = False
            print(
                "FAIL: loco_metrics.csv missing columns required "
                "for conformal validation."
            )

    bootstrap_path = os.path.join(LOCO_RESULT_DIR, "transfer_bootstrap.csv")

    if os.path.exists(bootstrap_path):
        boot_check = pd.read_csv(bootstrap_path)

        if not boot_check.empty:
            if {"CI_Low", "CI_High"}.issubset(boot_check.columns):
                invalid_ci = boot_check["CI_Low"] > boot_check["CI_High"]

                if invalid_ci.any():
                    ok = False
                    print("FAIL: Bootstrap CI_Low exceeds CI_High")
            else:
                ok = False
                print("FAIL: Bootstrap CSV missing CI_Low or CI_High")

    expected_figs = [
        "loco_generalization_comparison.png",
        "fewshot_learning_curve.png",
        "shift_vs_degradation.png",
    ] + [
        f"{REPRESENTATIVE_CITY}_h{h}_transfer_prediction_residual.png"
        for h in HORIZONS
    ]
    for fig_name in expected_figs:
        fig_path = os.path.join(LOCO_FIG_DIR, fig_name)
        if not os.path.exists(fig_path):
            ok = False
            print(f"FAIL: missing output figure: {fig_name}")

    if ok:
        print(
            f"OK: All {len(EXPECTED_CSVS)} CSVs and {len(expected_figs)} "
            f"figures verified for run_id={run_id}."
        )
    return ok


# 5. Main Pipeline

def main():
    run_id = uuid.uuid4().hex[:8]
    clear_loco_owned_outputs()
    print(f"Starting Project B run_id={run_id}")

    raw_df_b = load_data(find_input_csv())
    city_feature_dfs = {}
    feature_cols = None
    failures = []

    for city in CITIES:
        df_city = raw_df_b[
            raw_df_b["City"].astype(str).str.strip().str.lower() == city.lower()
        ].copy()
        if df_city.empty:
            msg = "No raw data found for city"
            print(f"ERROR | {msg}: {city}")
            failures.append((city, "ALL", "ALL", msg))
            continue
        try:
            hourly = clean_and_resample(df_city, TRAIN_END)
            feature_df, fcols = build_features(hourly)
            city_feature_dfs[city] = feature_df
            if feature_cols is None:
                feature_cols = fcols
        except Exception as exc:
            print(f"ERROR | Preprocess {city}: {exc}")
            failures.append((city, "ALL", "ALL", str(exc)))
            continue

    if not city_feature_dfs or feature_cols is None:
        print("ERROR: No valid city feature data available.")
        if failures:
            print("Recorded failures:")
            for f_id, t_city, h_val, reason in failures:
                print(f"  - Fold/City={f_id}, Target={t_city}, Horizon={h_val}: {reason}")
        print(f"\nRUN INCOMPLETE (run_id={run_id})")
        return

    splits = {}
    for city in city_feature_dfs:
        for horizon in HORIZONS:
            try:
                splits[(city, horizon)] = prepare_city_horizon(
                    city_feature_dfs[city],
                    feature_cols,
                    horizon,
                )
            except Exception as exc:
                print(f"ERROR | Split {city} | Horizon {horizon}h: {exc}")
                failures.append(("SPLIT", city, horizon, str(exc)))

    metrics_rows = []
    shift_rows = []
    bootstrap_rows = []
    pred_store = {}
    conformal_q_store = {}
    test_actual_store = {}
    test_time_store = {}

    for fold_info in FOLDS:
        fold = fold_info["fold"]
        source_cities = fold_info["sources"]
        target_city = fold_info["target"]
        source_label = "+".join(source_cities)

        for horizon in HORIZONS:
            try:
                if (target_city, horizon) not in splits:
                    raise ValueError("Target split unavailable")
                missing_sources = [c for c in source_cities if (c, horizon) not in splits]
                if missing_sources:
                    raise ValueError(f"Source splits unavailable: {missing_sources}")

                print(
                    f"\nProject B | Fold {fold} | Sources: {source_label} "
                    f"| Target: {target_city} | Horizon: {horizon}h"
                )
                source_train = pd.concat(
                    [splits[(c, horizon)][0] for c in source_cities],
                    axis=0,
                    ignore_index=True,
                )
                source_val = pd.concat(
                    [splits[(c, horizon)][1] for c in source_cities],
                    axis=0,
                    ignore_index=True,
                )
                target_train, target_val, target_test = splits[(target_city, horizon)]

                res_target = fit_models_and_select(target_train, target_val, target_val, target_test, feature_cols)
                eval_target = evaluate_with_conformal(
                    target_val["Target"].values, res_target["cal_pred"],
                    target_test["Target"].values, res_target["test_pred"],
                )
                metrics_rows.append({
                    "Run_ID": run_id, "Fold": fold, "Source_Cities": source_label,
                    "Target_City": target_city, "Horizon": horizon,
                    "Strategy": "Target-only", "FewShot_Budget": "none",
                    "Selected_Model": res_target["best_model_name"],
                    "Ridge_Val_RMSE": res_target["val_scores"]["Ridge"],
                    "MLP_Val_RMSE": res_target["val_scores"]["MLP"],
                    **{k: v for k, v in eval_target.items() if k != "Conformal_Q_Level"},
                    "n_train": len(target_train), "n_cal": len(target_val),
                    "n_test": len(target_test), "n_adapt": np.nan,
                })

                res_source = fit_models_and_select(source_train, source_val, source_val, target_test, feature_cols)
                eval_source = evaluate_with_conformal(
                    source_val["Target"].values, res_source["cal_pred"],
                    target_test["Target"].values, res_source["test_pred"],
                )
                metrics_rows.append({
                    "Run_ID": run_id, "Fold": fold, "Source_Cities": source_label,
                    "Target_City": target_city, "Horizon": horizon,
                    "Strategy": "Source-only", "FewShot_Budget": "none",
                    "Selected_Model": res_source["best_model_name"],
                    "Ridge_Val_RMSE": res_source["val_scores"]["Ridge"],
                    "MLP_Val_RMSE": res_source["val_scores"]["MLP"],
                    **{k: v for k, v in eval_source.items() if k != "Conformal_Q_Level"},
                    "n_train": len(source_train), "n_cal": len(source_val),
                    "n_test": len(target_test), "n_adapt": np.nan,
                })

                fewshot_preds_by_budget = {}
                used_k = set()
                for budget in FEWSHOT_BUDGETS:
                    budget_label = f"{int(round(budget * 100))}%"
                    k = max(1, min(len(target_train), int(np.floor(len(target_train) * budget))))
                    if k in used_k:
                        print(
                            f"  WARNING: duplicate few-shot prefix size k={k} "
                            f"for budget {budget_label}"
                        )
                    used_k.add(k)

                    fewshot_train = pd.concat(
                        [source_train, target_train.iloc[:k].copy()],
                        axis=0,
                        ignore_index=True,
                    )
                    res_few = fit_models_and_select(fewshot_train, source_val, target_val, target_test, feature_cols)
                    eval_few = evaluate_with_conformal(
                        target_val["Target"].values, res_few["cal_pred"],
                        target_test["Target"].values, res_few["test_pred"],
                    )
                    fewshot_preds_by_budget[budget] = res_few["test_pred"]
                    conformal_q_store[(fold, target_city, horizon, "Few-shot", budget_label)] = eval_few["Conformal_Q"]

                    metrics_rows.append({
                        "Run_ID": run_id, "Fold": fold, "Source_Cities": source_label,
                        "Target_City": target_city, "Horizon": horizon,
                        "Strategy": "Few-shot", "FewShot_Budget": budget_label,
                        "Selected_Model": res_few["best_model_name"],
                        "Ridge_Val_RMSE": res_few["val_scores"]["Ridge"],
                        "MLP_Val_RMSE": res_few["val_scores"]["MLP"],
                        **{k_m: v_m for k_m, v_m in eval_few.items() if k_m != "Conformal_Q_Level"},
                        "n_train": len(fewshot_train), "n_cal": len(target_val),
                        "n_test": len(target_test), "n_adapt": k,
                    })

                y_baseline = target_test["Target"].to_numpy(dtype=float)
                for baseline_name, b_pred in [
                    ("Persistence", target_test[TARGET].to_numpy(dtype=float)),
                    ("SeasonalNaive", target_test["SeasonalNaive"].to_numpy(dtype=float)),
                ]:
                    b_pred = np.asarray(b_pred, dtype=float)
                    valid_baseline = np.isfinite(y_baseline) & np.isfinite(b_pred)
                    if valid_baseline.sum() < MIN_TEST_SAMPLES:
                        raise ValueError(
                            f"Insufficient valid samples for {baseline_name}: "
                            f"{valid_baseline.sum()}"
                        )
                    b_m = calculate_metrics(
                        y_baseline[valid_baseline],
                        b_pred[valid_baseline],
                    )
                    metrics_rows.append({
                        "Run_ID": run_id, "Fold": fold, "Source_Cities": source_label,
                        "Target_City": target_city, "Horizon": horizon,
                        "Strategy": "Baseline", "FewShot_Budget": "none",
                        "Selected_Model": baseline_name,
                        "Ridge_Val_RMSE": np.nan, "MLP_Val_RMSE": np.nan,
                        "MAE": b_m["MAE"], "RMSE": b_m["RMSE"], "R2": b_m["R2"],
                        "Conformal_Q": np.nan, "PICP_90": np.nan,
                        "MPIW_90": np.nan, "Pinball_90": np.nan,
                        "n_train": 0, "n_cal": 0,
                        "n_test": int(valid_baseline.sum()), "n_adapt": np.nan,
                    })

                shift = compute_distribution_shift(source_train, target_train, feature_cols)
                shift_rows.append({
                    "Run_ID": run_id, "Fold": fold, "Target_City": target_city, "Horizon": horizon,
                    "Mean_L2": shift["Mean_L2"], "Std_L2": shift["Std_L2"],
                    "Wasserstein_Mean": shift["Wasserstein_Mean"],
                    "SourceOnly_RMSE": eval_source["RMSE"],
                    "TargetOnly_RMSE": eval_target["RMSE"],
                    "RMSE_Degradation": eval_source["RMSE"] - eval_target["RMSE"],
                })

                pred_store[(fold, target_city, horizon, "Target-only", "none")] = res_target["test_pred"]
                pred_store[(fold, target_city, horizon, "Source-only", "none")] = res_source["test_pred"]
                conformal_q_store[(fold, target_city, horizon, "Target-only", "none")] = eval_target["Conformal_Q"]
                conformal_q_store[(fold, target_city, horizon, "Source-only", "none")] = eval_source["Conformal_Q"]
                if 0.20 in fewshot_preds_by_budget:
                    pred_store[(fold, target_city, horizon, "Few-shot", "20%")] = fewshot_preds_by_budget[0.20]
                test_actual_store[(fold, target_city, horizon)] = target_test["Target"].values
                test_time_store[(fold, target_city, horizon)] = target_test["Target_Time"].values

                y_true = target_test["Target"].values
                bootstrap_times = target_test["Target_Time"].to_numpy()
                d1, lo1, hi1 = block_bootstrap_rmse_diff(
                    y_true,
                    res_source["test_pred"],
                    res_target["test_pred"],
                    bootstrap_times,
                )
                bootstrap_rows.append({
                    "Run_ID": run_id, "Fold": fold, "Target_City": target_city, "Horizon": horizon,
                    "Comparison": "SourceOnly_minus_TargetOnly",
                    "Delta_RMSE": d1, "CI_Low": lo1, "CI_High": hi1,
                })
                if 0.20 in fewshot_preds_by_budget:
                    d2, lo2, hi2 = block_bootstrap_rmse_diff(
                        y_true,
                        fewshot_preds_by_budget[0.20],
                        res_source["test_pred"],
                        bootstrap_times,
                    )
                    bootstrap_rows.append({
                        "Run_ID": run_id, "Fold": fold, "Target_City": target_city, "Horizon": horizon,
                        "Comparison": "FewShot20_minus_SourceOnly",
                        "Delta_RMSE": d2, "CI_Low": lo2, "CI_High": hi2,
                    })

            except Exception as exc:
                print(f"ERROR | Fold {fold} | Target {target_city} | Horizon {horizon}h: {exc}")
                failures.append((fold, target_city, horizon, str(exc)))
                continue

    metrics_df = pd.DataFrame(metrics_rows)
    shift_df = pd.DataFrame(shift_rows)
    bootstrap_df = pd.DataFrame(bootstrap_rows)
    transfer_rows = []
    macro_rows = []

    if not metrics_df.empty:
        for fold_info in FOLDS:
            fold = fold_info["fold"]
            target_city = fold_info["target"]
            for horizon in HORIZONS:
                sub = metrics_df[
                    (metrics_df["Fold"] == fold)
                    & (metrics_df["Target_City"] == target_city)
                    & (metrics_df["Horizon"] == horizon)
                ]

                def pick(strategy, budget="none", model=None):
                    q = sub[(sub["Strategy"] == strategy) & (sub["FewShot_Budget"] == budget)]
                    if model is not None:
                        q = q[q["Selected_Model"] == model]
                    return None if q.empty else q.iloc[0]

                t_row = pick("Target-only")
                s_row = pick("Source-only")
                f_row = pick("Few-shot", "20%")
                p_row = pick("Baseline", "none", "Persistence")
                sn_row = pick("Baseline", "none", "SeasonalNaive")

                row = {"Run_ID": run_id, "Fold": fold, "Target_City": target_city, "Horizon": horizon}
                for prefix, r in [
                    ("TargetOnly", t_row),
                    ("SourceOnly", s_row),
                    ("FewShot20", f_row),
                    ("Persistence", p_row),
                    ("SeasonalNaive", sn_row),
                ]:
                    row[f"{prefix}_RMSE"] = np.nan if r is None else r["RMSE"]
                    row[f"{prefix}_PICP90"] = np.nan if r is None else r["PICP_90"]
                row["Transfer_Gap_RMSE"] = (
                    np.nan if (t_row is None or s_row is None) else (s_row["RMSE"] - t_row["RMSE"])
                )
                row["Transfer_Gap_PICP"] = (
                    np.nan if (t_row is None or s_row is None) else (s_row["PICP_90"] - t_row["PICP_90"])
                )
                transfer_rows.append(row)

        transfer_df = pd.DataFrame(transfer_rows)
        for horizon in HORIZONS:
            sub = transfer_df[transfer_df["Horizon"] == horizon]
            m_row = {"Run_ID": run_id, "Horizon": horizon}
            for col in [
                "Persistence_RMSE", "SeasonalNaive_RMSE",
                "TargetOnly_RMSE", "SourceOnly_RMSE", "FewShot20_RMSE",
                "TargetOnly_PICP90", "SourceOnly_PICP90", "FewShot20_PICP90",
                "Transfer_Gap_RMSE", "Transfer_Gap_PICP",
            ]:
                m_row[f"{col}_Mean"] = sub[col].mean()
                m_row[f"{col}_Std"] = sub[col].std()
            macro_rows.append(m_row)
        macro_df = pd.DataFrame(macro_rows)
        fewshot_df = metrics_df[metrics_df["Strategy"] == "Few-shot"].copy()
    else:
        transfer_df = pd.DataFrame()
        macro_df = pd.DataFrame()
        fewshot_df = pd.DataFrame()

    if not metrics_df.empty:
        metrics_df.to_csv(os.path.join(LOCO_RESULT_DIR, "loco_metrics.csv"), index=False)
    if not transfer_df.empty:
        transfer_df.to_csv(os.path.join(LOCO_RESULT_DIR, "transfer_comparison.csv"), index=False)
    if not macro_df.empty:
        macro_df.to_csv(os.path.join(LOCO_RESULT_DIR, "loco_macro_summary.csv"), index=False)
    if not fewshot_df.empty:
        fewshot_df.to_csv(os.path.join(LOCO_RESULT_DIR, "fewshot_curve.csv"), index=False)
    if not shift_df.empty:
        shift_df.to_csv(os.path.join(LOCO_RESULT_DIR, "distribution_shift.csv"), index=False)
    if not bootstrap_df.empty:
        bootstrap_df.to_csv(os.path.join(LOCO_RESULT_DIR, "transfer_bootstrap.csv"), index=False)

    # Plots aligned with Project A visual standards (guarded against failures)
    plot_tasks = [
        (
            "loco_generalization_comparison",
            lambda: plot_loco_generalization_multistep(transfer_df)
            if not transfer_df.empty else None,
        ),
        (
            "fewshot_learning_curve",
            lambda: plot_fewshot_curve_multistep(fewshot_df)
            if not fewshot_df.empty else None,
        ),
        (
            "shift_vs_degradation",
            lambda: plot_shift_vs_degradation(shift_df)
            if not shift_df.empty else None,
        ),
    ]
    for plot_name, plot_func in plot_tasks:
        try:
            plot_func()
        except Exception as exc:
            print(f"ERROR | Plot {plot_name}: {exc}")
            failures.append(("PLOT", plot_name, "ALL", str(exc)))

    for horizon in HORIZONS:
        rep_key = (REPRESENTATIVE_FOLD, REPRESENTATIVE_CITY, horizon)
        if rep_key in test_time_store and rep_key in test_actual_store:
            try:
                plot_representative_transfer_residual(
                    horizon=horizon,
                    times=test_time_store[rep_key],
                    y_true=test_actual_store[rep_key],
                    preds_map=pred_store,
                    q_map=conformal_q_store,
                )
            except Exception as exc:
                plot_name = f"{REPRESENTATIVE_CITY}_h{horizon}_transfer_prediction_residual"
                print(f"ERROR | Plot {plot_name}: {exc}")
                failures.append(("PLOT", plot_name, horizon, str(exc)))

    # Combination-level integrity checks
    print("\n" + "-" * 60)
    print(f"Pipeline finished (run_id={run_id}) with integrity checks.")
    print("Output directory:", LOCO_DIR)

    all_ok = True

    expected_model_keys = {
        (f["fold"], f["target"], h, s, b, m)
        for f in FOLDS
        for h in HORIZONS
        for s, b, m in (
            [("Target-only", "none", None)]
            + [("Source-only", "none", None)]
            + [("Few-shot", f"{int(round(b * 100))}%", None) for b in FEWSHOT_BUDGETS]
            + [("Baseline", "none", base) for base in BASELINES]
        )
    }
    if metrics_df.empty:
        print(f"FAIL: loco_metrics is empty (run_id={run_id}).")
        all_ok = False
    else:
        metrics_check_df = metrics_df.copy()
        metrics_check_df["Combo_Model"] = np.where(
            metrics_check_df["Strategy"] == "Baseline",
            metrics_check_df["Selected_Model"].astype(str),
            None,
        )
        run_m = metrics_check_df[metrics_check_df["Run_ID"] == run_id].copy()
        run_m["FewShot_Budget"] = run_m["FewShot_Budget"].fillna("none").astype(str)
        observed_m = [
            tuple(r)
            for r in run_m[
                ["Fold", "Target_City", "Horizon", "Strategy", "FewShot_Budget", "Combo_Model"]
            ].itertuples(index=False, name=None)
        ]
        counts_m = Counter(observed_m)
        missing_m = sorted(expected_model_keys - set(counts_m.keys()))
        dups_m = sorted(k for k, cnt in counts_m.items() if cnt > 1)
        unexpected_m = sorted(set(counts_m.keys()) - expected_model_keys)
        if missing_m:
            all_ok = False
            print(f"FAIL: loco_metrics missing {len(missing_m)} combinations: {missing_m[:6]}")
        if dups_m:
            all_ok = False
            print(f"FAIL: loco_metrics has {len(dups_m)} duplicate combinations: {dups_m[:6]}")
        if unexpected_m:
            all_ok = False
            print(
                f"FAIL: loco_metrics has {len(unexpected_m)} unexpected combinations: "
                f"{unexpected_m[:6]}"
            )
        if not missing_m and not dups_m and not unexpected_m:
            print(f"OK: loco_metrics complete & unique ({len(observed_m)}/{len(expected_model_keys)}).")

    expected_fh = {(f["fold"], f["target"], h) for f in FOLDS for h in HORIZONS}
    all_ok &= check_loco_combinations(transfer_df, ["Fold", "Target_City", "Horizon"], expected_fh, "transfer_comparison", run_id)
    all_ok &= check_loco_combinations(shift_df, ["Fold", "Target_City", "Horizon"], expected_fh, "distribution_shift", run_id)
    all_ok &= check_loco_combinations(macro_df, ["Horizon"], {(h,) for h in HORIZONS}, "loco_macro_summary", run_id)

    expected_few_keys = {
        (f["fold"], f["target"], h, "Few-shot", f"{int(round(b * 100))}%")
        for f in FOLDS for h in HORIZONS for b in FEWSHOT_BUDGETS
    }
    all_ok &= check_loco_combinations(
        fewshot_df,
        ["Fold", "Target_City", "Horizon", "Strategy", "FewShot_Budget"],
        expected_few_keys,
        "fewshot_curve",
        run_id,
    )

    expected_boot_keys = {
        (f["fold"], f["target"], h, comp)
        for f in FOLDS for h in HORIZONS
        for comp in ["SourceOnly_minus_TargetOnly", "FewShot20_minus_SourceOnly"]
    }
    all_ok &= check_loco_combinations(
        bootstrap_df,
        ["Fold", "Target_City", "Horizon", "Comparison"],
        expected_boot_keys,
        "transfer_bootstrap",
        run_id,
    )

    all_ok &= check_csv_artifacts_and_metrics(run_id)

    if failures:
        all_ok = False
        print("\nRecorded failures:")
        for fold, target_city, horizon, reason in failures:
            print(f"  - Fold={fold}, Target={target_city}, Horizon={horizon}: {reason}")

    if all_ok and not failures:
        print(f"\nRUN SUCCESSFUL (run_id={run_id})")
    else:
        print(f"\nRUN INCOMPLETE (run_id={run_id})")


if __name__ == "__main__":
    main()