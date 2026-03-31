"""
feature_engineering.py
Computes per-recruit personalised features from raw daily logs.

Features generated:
    acwr                  – Acute (7-day) / Chronic (28-day) workload ratio
    load_spike            – % deviation from personal 4-week rolling mean
    perf_deviation_run    – z-score of run time vs personal baseline
    perf_deviation_str    – z-score of strength vs personal baseline
    recovery_score        – composite: sleep + wellness + resting-HR index
    sleep_deficit         – hours below personal mean sleep
    hr_elevation          – % rise in resting HR vs personal baseline
    wellness_drop         – drop in wellness score vs personal 4-wk mean
    monotony              – SD of 7-day load (low monotony = varied load)
    strain                – weekly load × monotony (Foster's strain)
    label                 – original OTS binary label
"""

import numpy as np
import pandas as pd


# ── Helpers ──────────────────────────────────────────────────────────────────

def _rolling_mean(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window=window, min_periods=1).mean()

def _rolling_std(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window=window, min_periods=2).std().fillna(1)

def _zscore_vs_baseline(series: pd.Series, baseline_mean: pd.Series,
                         baseline_std: pd.Series) -> pd.Series:
    return (series - baseline_mean) / baseline_std.clip(lower=0.5)


# ── Main feature builder ─────────────────────────────────────────────────────

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    df  : raw dataframe (one row per recruit × day)
    Returns a new dataframe with engineered features (one row per recruit × day).
    Rows with insufficient history (day < 7) are dropped.
    """
    all_frames = []

    for rid, grp in df.groupby("recruit_id"):
        grp = grp.sort_values("day").copy()

        load = grp["training_load"]

        # ── Workload ratios ────────────────────────────────────────────────
        acute   = _rolling_mean(load, 7)
        chronic = _rolling_mean(load, 28).clip(lower=1)
        grp["acwr"] = (acute / chronic).round(3)

        baseline_load = _rolling_mean(load, 28)
        grp["load_spike"] = ((load - baseline_load) / baseline_load.clip(lower=1) * 100).round(2)

        # ── Performance deviations (vs personal 4-week baseline) ───────────
        run_mean = _rolling_mean(grp["run_time_min"], 28)
        run_std  = _rolling_std(grp["run_time_min"], 28)
        grp["perf_deviation_run"] = _zscore_vs_baseline(
            grp["run_time_min"], run_mean, run_std).round(3)

        str_mean = _rolling_mean(grp["strength_score"], 28)
        str_std  = _rolling_std(grp["strength_score"], 28)
        # Negative z-score = decline (bad), so flip sign
        grp["perf_deviation_str"] = (-1 * _zscore_vs_baseline(
            grp["strength_score"], str_mean, str_std)).round(3)

        # ── Recovery composite ─────────────────────────────────────────────
        # Sleep contribution (0–40 pts)
        sleep_base = _rolling_mean(grp["sleep_hours"], 28)
        sleep_score = ((grp["sleep_hours"] / sleep_base.clip(lower=1)) * 40).clip(0, 40)

        # Wellness contribution (0–40 pts)
        wellness_base = _rolling_mean(grp["wellness_score"], 28)
        wellness_score = ((grp["wellness_score"] / wellness_base.clip(lower=0.1)) * 40).clip(0, 40)

        # Resting HR contribution (0–20 pts): lower elevation = more pts
        hr_base = _rolling_mean(grp["resting_hr"], 28)
        hr_ratio = grp["resting_hr"] / hr_base.clip(lower=1)
        hr_score = ((2 - hr_ratio) * 20).clip(0, 20)

        grp["recovery_score"] = (sleep_score + wellness_score + hr_score).round(1)

        # ── Individual sub-features ────────────────────────────────────────
        grp["sleep_deficit"]  = (sleep_base - grp["sleep_hours"]).clip(lower=0).round(2)
        grp["hr_elevation"]   = ((grp["resting_hr"] - hr_base) / hr_base.clip(lower=1) * 100).round(2)
        grp["wellness_drop"]  = (wellness_base - grp["wellness_score"]).clip(lower=0).round(2)

        # ── Training monotony & strain (Foster 1998) ──────────────────────
        load_7d_std   = _rolling_std(load, 7).clip(lower=0.1)
        load_7d_mean  = _rolling_mean(load, 7)
        grp["monotony"] = (load_7d_mean / load_7d_std).round(3)
        grp["strain"]   = (load_7d_mean * grp["monotony"]).round(1)

        all_frames.append(grp)

    out = pd.concat(all_frames, ignore_index=True)

    # Drop rows with insufficient history
    out = out[out["day"] >= 7].reset_index(drop=True)

    feature_cols = [
        "recruit_id", "day", "week",
        "acwr", "load_spike",
        "perf_deviation_run", "perf_deviation_str",
        "recovery_score", "sleep_deficit",
        "hr_elevation", "wellness_drop",
        "monotony", "strain",
        "ots_label",
    ]
    return out[feature_cols]


def save_features(df_raw: pd.DataFrame,
                  save_path: str = "data/features.csv") -> pd.DataFrame:
    import os
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    feat_df = build_features(df_raw)
    feat_df.to_csv(save_path, index=False)
    print(f"[Features] {len(feat_df):,} rows, {feat_df.columns.tolist()}")
    print(f"[Features] OTS prevalence: {feat_df['ots_label'].mean():.1%}")
    return feat_df


if __name__ == "__main__":
    from data_generator import generate_dataset
    raw = generate_dataset()
    save_features(raw)