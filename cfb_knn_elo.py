
import argparse
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# -----------------------------
# Helpers
# -----------------------------

def to_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def safe_rate(num: pd.Series, den: pd.Series) -> pd.Series:
    # fraction with zero / NaN safe handling
    num = to_numeric(num)
    den = to_numeric(den)
    return np.where((den > 0) & (~den.isna()), num / den, np.nan)


def possession_to_minutes(s: pd.Series) -> pd.Series:
    # Expect "MM:SS" strings; returns minutes as float
    def parse_one(x):
        if pd.isna(x):
            return np.nan
        if isinstance(x, (int, float)):
            return float(x)
        x = str(x).strip()
        if ":" in x:
            mm, ss = x.split(":")[:2]
            try:
                return int(mm) + int(ss)/60.0
            except Exception:
                return np.nan
        # fallback: try numeric
        try:
            return float(x)
        except Exception:
            return np.nan
    return s.map(parse_one)


def parse_datetime(date_col: pd.Series, time_col: pd.Series) -> pd.Series:
    # date like "2024-10-05" (or similar) and time like "3:30 PM"
    def parse_one(d, t):
        ds = str(d) if not pd.isna(d) else ""
        ts = str(t) if not pd.isna(t) else "12:00 AM"
        for fmt in ("%Y-%m-%d %I:%M %p", "%m/%d/%Y %I:%M %p", "%Y-%m-%d", "%m/%d/%Y"):
            try:
                return datetime.strptime(f"{ds} {ts}", fmt)
            except Exception:
                pass
        try:
            return pd.to_datetime(f"{ds} {ts}")
        except Exception:
            return pd.NaT
    return [parse_one(d, t) for d, t in zip(date_col, time_col)]


# -----------------------------
# Elo Rating
# -----------------------------

@dataclass
class EloConfig:
    k: float = 20.0
    home_adv: float = 55.0   # typical college HFA ~ 55 Elo points
    margin_mult: float = 1.0 # optional margin-of-victory multiplier


def expected_score(ra: float, rb: float) -> float:
    return 1.0 / (1.0 + 10 ** ((rb - ra) / 400.0))


def elo_update(ra: float, rb: float, score_a: float, cfg: EloConfig, is_home_a: bool) -> Tuple[float, float]:
    # Apply home field advantage by shifting ratings prior to expectation
    adj_a = ra + (cfg.home_adv if is_home_a else 0.0)
    adj_b = rb + (cfg.home_adv if not is_home_a else 0.0)
    exp_a = expected_score(adj_a, adj_b)
    new_ra = ra + cfg.k * (score_a - exp_a)
    new_rb = rb + cfg.k * ((1 - score_a) - (1 - exp_a))
    return new_ra, new_rb


def compute_elo(df_games: pd.DataFrame, cfg: EloConfig = EloConfig()) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Expects columns: ['date', 'time_et', 'away', 'home', 'score_away', 'score_home']
    Returns:
      ratings_df: final Elo by team
      games_with_elo: input df with pre/post ratings and win probs
    """
    # Sort chronologically
    times = parse_datetime(df_games["date"], df_games.get("time_et", pd.Series([np.nan]*len(df_games))))
    g = df_games.assign(_dt=times).sort_values(["_dt"]).reset_index(drop=True)

    ratings: Dict[str, float] = {}
    rows = []
    for _, row in g.iterrows():
        a = row["away"]; h = row["home"]
        sa = float(row["score_away"]); sh = float(row["score_home"])

        ra = ratings.get(a, 1500.0)
        rh = ratings.get(h, 1500.0)

        # Pre-game win prob of away (as away team, not home)
        # For away team, home field belongs to home side.
        away_win_prob = expected_score(ra, rh + cfg.home_adv)

        score_a = 1.0 if sa > sh else (0.5 if sa == sh else 0.0)
        new_ra, new_rh = elo_update(ra, rh, score_a, cfg, is_home_a=False)

        ratings[a] = new_ra
        ratings[h] = new_rh

        rows.append({
            **row.to_dict(),
            "elo_pre_away": ra,
            "elo_pre_home": rh,
            "elo_post_away": new_ra,
            "elo_post_home": new_rh,
            "away_win_prob": away_win_prob,
        })

    games_with_elo = pd.DataFrame(rows)
    ratings_df = pd.DataFrame(
        [{"team": t, "elo": r} for t, r in sorted(ratings.items(), key=lambda x: -x[1])]
    )
    return ratings_df, games_with_elo


# -----------------------------
# Main pipeline
# -----------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, required=True, help="Path to your college football CSV")
    parser.add_argument("--neighbors", type=int, default=7, help="k for KNN")
    parser.add_argument("--seed", type=int, default=42, help="random seed")
    args = parser.parse_args()

    outdir = Path(".")
    df = pd.read_csv(args.csv)

    # ---- normalize column names (lowercase) ----
    df.columns = [c.strip().lower() for c in df.columns]

    required = [
        "season","week","date","time_et","away","home",
        "rank_away","rank_home","score_away","score_home",
        "first_downs_away","first_downs_home",
        "pass_yards_away","pass_yards_home",
        "rush_yards_away","rush_yards_home",
        "total_yards_away","total_yards_home",
        "fum_away","fum_home","int_away","int_home",
        "pen_yards_away","pen_yards_home",
        "third_down_comp_away","third_down_att_away",
        "third_down_comp_home","third_down_att_home",
        "fourth_down_comp_away","fourth_down_att_away",
        "fourth_down_comp_home","fourth_down_att_home",
        "possession_away","possession_home",
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise SystemExit(f"Missing required columns: {missing}")

    # ---- Coerce numeric rankings and filter Top-30 vs Top-30 ----
    df["rank_away"] = to_numeric(df["rank_away"])
    df["rank_home"] = to_numeric(df["rank_home"])

    # Only keep rows where both ranks exist and are <= 30
    filt = df["rank_away"].le(30) & df["rank_home"].le(30)
    filtered = df.loc[filt].copy()

    # If dates are strings like "YYYY-MM-DD" or "MM/DD/YYYY", keep as-is; we parse later for Elo.
    # Ensure scores are numeric
    for c in ["score_away","score_home"]:
        filtered[c] = to_numeric(filtered[c])

    # Save for inspection
    filtered_path = outdir / "filtered_top30_games.csv"
    filtered.to_csv(filtered_path, index=False)

    # ---- Feature engineering (diffs) ----
    # possession to minutes
    filtered["possession_away_min"] = possession_to_minutes(filtered["possession_away"])
    filtered["possession_home_min"] = possession_to_minutes(filtered["possession_home"])

    # rates
    filtered["third_down_rate_away"] = safe_rate(filtered["third_down_comp_away"], filtered["third_down_att_away"])
    filtered["third_down_rate_home"] = safe_rate(filtered["third_down_comp_home"], filtered["third_down_att_home"])
    filtered["fourth_down_rate_away"] = safe_rate(filtered["fourth_down_comp_away"], filtered["fourth_down_att_away"])
    filtered["fourth_down_rate_home"] = safe_rate(filtered["fourth_down_comp_home"], filtered["fourth_down_att_home"])

    # base diffs (away - home)
    diff_pairs = [
        ("first_downs","first_downs_away","first_downs_home"),
        ("pass_yards","pass_yards_away","pass_yards_home"),
        ("rush_yards","rush_yards_away","rush_yards_home"),
        ("total_yards","total_yards_away","total_yards_home"),
        ("fum","fum_away","fum_home"),
        ("int","int_away","int_home"),
        ("pen_yards","pen_yards_away","pen_yards_home"),
        ("possession_min","possession_away_min","possession_home_min"),
        ("third_down_rate","third_down_rate_away","third_down_rate_home"),
        ("fourth_down_rate","fourth_down_rate_away","fourth_down_rate_home"),
    ]
    for name, a, h in diff_pairs:
        filtered[f"{name}_diff"] = to_numeric(filtered[a]) - to_numeric(filtered[h])

    # rank diff (lower rank is better; positive means away is better ranked)
    filtered["rank_diff"] = (30 - filtered["rank_away"]) - (30 - filtered["rank_home"])

    # target: away win
    filtered["away_win"] = (filtered["score_away"] > filtered["score_home"]).astype(int)

    # Features to use
    feature_cols = [c for c in filtered.columns if c.endswith("_diff")] + ["rank_diff"]

    features_df = filtered[["season","week","date","time_et","away","home","away_win"] + feature_cols].copy()
    features_path = outdir / "features_top30.csv"
    features_df.to_csv(features_path, index=False)

    # ---- KNN pipeline with imputation + scaling ----
    X = filtered[feature_cols].to_numpy()
    y = filtered["away_win"].to_numpy()

    # handle potential small dataset
    test_size = 0.2 if len(filtered) >= 20 else 0.33

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=args.seed, stratify=y if len(np.unique(y)) > 1 else None
    )

    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier(n_neighbors=args.neighbors)),
    ])

    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)

    # Some datasets may be single-class in test; guard AUC
    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "report": classification_report(y_test, y_pred, output_dict=True, zero_division=0),
    }
    # Probabilities if available + at least 2 classes
    if hasattr(pipe, "predict_proba") and len(np.unique(y_train)) > 1 and len(np.unique(y_test)) > 1:
        y_proba = pipe.predict_proba(X_test)[:, 1]
        try:
            metrics["roc_auc"] = float(roc_auc_score(y_test, y_proba))
        except Exception:
            metrics["roc_auc"] = None

    with open(outdir / "knn_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("KNN Metrics:")
    print(json.dumps(metrics, indent=2))

    # ---- Elo ratings on the same Top-30 dataset ----
    ratings_df, games_with_elo = compute_elo(
        filtered[["date","time_et","away","home","score_away","score_home"]].copy()
    )
    ratings_df.to_csv(outdir / "elo_ratings.csv", index=False)
    games_with_elo.to_csv(outdir / "games_with_elo.csv", index=False)

    print("\nArtifacts written:")
    print(f" - {filtered_path}")
    print(f" - {features_path}")
    print(f" - knn_metrics.json")
    print(f" - elo_ratings.csv")
    print(f" - games_with_elo.csv")


if __name__ == "__main__":
    main()
