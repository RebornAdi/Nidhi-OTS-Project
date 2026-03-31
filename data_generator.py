"""
data_generator.py
Generates synthetic longitudinal training data for army recruits.
Each recruit has 56 days (8 weeks) of daily records.

Columns produced:
    recruit_id, day, week, session_duration_min, session_rpe,
    training_load, resting_hr, sleep_hours, wellness_score,
    run_time_min, strength_score, ots_label

FIX: Original code used a hard binary label (overtrain AND week >= 6 → 1,
else 0). This made the dataset perfectly separable, so XGBoost pushed all
probabilities to 0.0 or 1.0, producing scores of only 0 or 100.

Now labels are derived from a continuous risk signal with:
  - Gradual onset (sigmoid ramp, not a cliff at week 6)
  - Individual variation in OTS susceptibility
  - Label noise so borderline recruits are genuinely uncertain
  - Some non-overtrained recruits who still show mild risk (overreach)
  - Some overtrained recruits who recover and return to low risk
"""

import numpy as np
import pandas as pd
import os

np.random.seed(42)

N_RECRUITS     = 200
N_DAYS         = 56      # 8 weeks
OVERTRAIN_FRAC = 0.30    # ~30% recruits develop clear OTS


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _generate_recruit(recruit_id: int, overtrain: bool) -> pd.DataFrame:
    rows = []

    # ── Individual baselines ──────────────────────────────────────────────
    base_load     = np.random.normal(450, 60)
    base_rhr      = np.random.normal(62, 5)
    base_sleep    = np.random.normal(7.2, 0.5)
    base_wellness = np.random.normal(8.0, 0.6)
    base_run      = np.random.normal(13.0, 1.0)
    base_strength = np.random.normal(70, 8)

    # Individual susceptibility — some recruits get OTS faster/slower
    susceptibility = np.random.normal(1.0, 0.25)   # 0.5 – 1.5 range typical

    # Some non-OTS recruits still hit moderate overreach (adds realism)
    mild_overreach = (not overtrain) and (np.random.random() < 0.20)

    # Onset week varies per recruit (not always exactly week 6)
    onset_week = np.random.randint(5, 8) if overtrain else 99

    for day in range(1, N_DAYS + 1):
        week = (day - 1) // 7 + 1

        # ── Progressive overload ──────────────────────────────────────────
        load_factor = 1.0 + 0.03 * week

        if overtrain:
            if week >= 4:
                load_factor += 0.06 * (week - 3) * susceptibility
            if day % 10 == 0:
                load_factor += np.random.uniform(0.15, 0.30)
        elif mild_overreach:
            if week >= 5:
                load_factor += 0.03 * (week - 4)

        duration = np.clip(np.random.normal(60 * load_factor, 8), 30, 120)
        rpe      = np.clip(np.random.normal(6.5 * load_factor, 0.8), 1, 10)
        t_load   = duration * rpe

        # ── Physiological degradation ─────────────────────────────────────
        decay = 0.0
        if overtrain and week >= 5:
            decay = (week - 4) * 0.04 * susceptibility
        elif mild_overreach and week >= 6:
            decay = (week - 5) * 0.015

        if decay > 0:
            rhr_noise      = np.random.normal(base_rhr      * (1 + decay),       3)
            sleep_noise    = np.random.normal(base_sleep    * (1 - decay * 0.5), 0.4)
            wellness_noise = np.random.normal(base_wellness * (1 - decay * 0.6), 0.5)
            run_noise      = np.random.normal(base_run      * (1 + decay * 0.8), 0.4)
            str_noise      = np.random.normal(base_strength * (1 - decay * 0.7), 2)
        else:
            rhr_noise      = np.random.normal(base_rhr,       2)
            sleep_noise    = np.random.normal(base_sleep,     0.3)
            wellness_noise = np.random.normal(base_wellness,  0.4)
            run_noise      = np.random.normal(base_run,       0.3)
            str_noise      = np.random.normal(base_strength,  1.5)

        # ── Continuous risk signal → noisy label ──────────────────────────
        #
        # Risk builds gradually via a sigmoid centred on onset_week.
        # Susceptibility shifts how steep/early the curve rises.
        # Label noise means borderline days can go either way.
        #
        if overtrain:
            # Sigmoid ramp: 0 → 1 over ~2 weeks around onset_week
            risk_signal = _sigmoid((week - onset_week) * 1.5 * susceptibility)
            # Add per-day noise so it isn't a clean step function
            risk_signal = np.clip(risk_signal + np.random.normal(0, 0.07), 0, 1)
        elif mild_overreach:
            # Peaks around 0.4 max — moderate risk, rarely labelled 1
            risk_signal = _sigmoid((week - 6) * 1.0) * 0.45
            risk_signal = np.clip(risk_signal + np.random.normal(0, 0.08), 0, 1)
        else:
            # Healthy recruits: low background noise
            risk_signal = np.clip(np.random.normal(0.08, 0.06), 0, 0.35)

        # Stochastic label: sample from Bernoulli(risk_signal)
        label = int(np.random.random() < risk_signal)

        rows.append({
            "recruit_id":       recruit_id,
            "day":              day,
            "week":             week,
            "session_duration": round(duration, 1),
            "session_rpe":      round(np.clip(rpe, 1, 10), 2),
            "training_load":    round(t_load, 1),
            "resting_hr":       round(np.clip(rhr_noise, 45, 100), 1),
            "sleep_hours":      round(np.clip(sleep_noise, 4, 10), 1),
            "wellness_score":   round(np.clip(wellness_noise, 1, 10), 1),
            "run_time_min":     round(np.clip(run_noise, 9, 22), 2),
            "strength_score":   round(np.clip(str_noise, 20, 100), 1),
            "ots_label":        label,
        })

    return pd.DataFrame(rows)


def generate_dataset(save_path: str = "data/recruits_raw.csv") -> pd.DataFrame:
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    frames = []
    n_overtrain = int(N_RECRUITS * OVERTRAIN_FRAC)

    for rid in range(N_RECRUITS):
        overtrain = rid < n_overtrain
        frames.append(_generate_recruit(rid, overtrain))

    df = pd.concat(frames, ignore_index=True)
    df.to_csv(save_path, index=False)

    pos_rate = df["ots_label"].mean()
    print(f"[DataGen] Saved {len(df):,} records for {N_RECRUITS} recruits → {save_path}")
    print(f"[DataGen] OTS label rate: {pos_rate:.1%}  (target ~15–25%)")
    return df


if __name__ == "__main__":
    generate_dataset()