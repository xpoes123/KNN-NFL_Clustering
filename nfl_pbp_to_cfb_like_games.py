
import argparse
import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, Tuple

AFC_TEAMS = {"BUF","MIA","NE","NYJ","BAL","CIN","CLE","PIT","HOU","IND","JAX","TEN","DEN","KC","LV","LAC"}
NFC_TEAMS = {"DAL","NYG","PHI","WAS","CHI","DET","GB","MIN","ATL","CAR","NO","TB","ARI","LAR","SEA","SF"}

def team_conf(t: str) -> str:
    if t in AFC_TEAMS: return "AFC"
    if t in NFC_TEAMS: return "NFC"
    return ""

def possession_seconds_from_drive_rows(drive_rows: pd.DataFrame) -> int:
    # drive_time_of_possession is a string "M:SS"; sum to seconds
    def to_secs(x):
        if pd.isna(x): return 0
        s = str(x)
        if ":" in s:
            m, ss = s.split(":")[:2]
            try:
                return int(m)*60 + int(ss)
            except: return 0
        try:
            return int(float(s))
        except:
            return 0
    return int(drive_rows["drive_time_of_possession"].map(to_secs).sum())

def compute_quarter_scoring(pbp: pd.DataFrame, home: str, away: str) -> Dict[str,int]:
    # Use total_home_score/total_away_score snapshots to compute per-quarter deltas.
    # Identify last play per quarter (qtr in {1,2,3,4,5+ for OT}).
    qlast = pbp.sort_values(["qtr","game_seconds_remaining"]).groupby("qtr").tail(1)
    # cumulative by end of quarter
    h_by_q = qlast.set_index("qtr")["total_home_score"].to_dict()
    a_by_q = qlast.set_index("qtr")["total_away_score"].to_dict()

    # deltas
    q1_home = h_by_q.get(1,0)
    q2_home = h_by_q.get(2,0) - h_by_q.get(1,0)
    q3_home = h_by_q.get(3,0) - h_by_q.get(2,0)
    q4_home = h_by_q.get(4,0) - h_by_q.get(3,0)
    ot_home = max(0, h_by_q.get(5,0) - h_by_q.get(4,0))  # OT is qtr>=5; use qtr==5 if present

    q1_away = a_by_q.get(1,0)
    q2_away = a_by_q.get(2,0) - a_by_q.get(1,0)
    q3_away = a_by_q.get(3,0) - a_by_q.get(2,0)
    q4_away = a_by_q.get(4,0) - a_by_q.get(3,0)
    ot_away = max(0, a_by_q.get(5,0) - a_by_q.get(4,0))

    return {
        "q1_home": int(q1_home), "q2_home": int(q2_home), "q3_home": int(q3_home), "q4_home": int(q4_home), "ot_home": int(ot_home),
        "q1_away": int(q1_away), "q2_away": int(q2_away), "q3_away": int(q3_away), "q4_away": int(q4_away), "ot_away": int(ot_away),
    }

def aggregate_team_game(pbp_game: pd.DataFrame, team: str, is_home: bool) -> dict:
    off = pbp_game[pbp_game["posteam"] == team]
    pen_team = pbp_game[pbp_game["penalty_team"] == team]

    # First downs (rush/pass/penalty)
    first_downs = int(off["first_down_rush"].fillna(0).sum() + off["first_down_pass"].fillna(0).sum() + off["first_down_penalty"].fillna(0).sum())

    # Third/Fourth down conversions/attempts
    third_conv = int(off["third_down_converted"].fillna(0).sum())
    third_fail = int(off["third_down_failed"].fillna(0).sum())
    fourth_conv = int(off["fourth_down_converted"].fillna(0).sum())
    fourth_fail = int(off["fourth_down_failed"].fillna(0).sum())

    # Passing / rushing
    pass_att = int(off["pass_attempt"].fillna(0).sum())
    pass_comp = int(off["complete_pass"].fillna(0).sum())
    pass_yds = int(off["passing_yards"].fillna(0).sum())

    rush_att = int(off["rush_attempt"].fillna(0).sum())
    rush_yds = int(off["rushing_yards"].fillna(0).sum())

    total_yards = pass_yds + rush_yds

    # Turnovers
    interceptions = int(off["interception"].fillna(0).sum()) if "interception" in off.columns else int(off["interception_player_id"].notna().sum())
    fumbles_lost = int(off["fumble_lost"].fillna(0).sum()) if "fumble_lost" in off.columns else int(off["fumble"].fillna(0).sum())

    # Penalties
    pen_num = int(pen_team["penalty"].fillna(0).sum()) if "penalty" in pen_team.columns else int(pen_team["penalty_yards"].notna().sum())
    pen_yards = int(pen_team["penalty_yards"].fillna(0).sum()) if "penalty_yards" in pen_team.columns else 0

    # Possession from drive summaries (final play per drive)
    drive_end = pbp_game.dropna(subset=["fixed_drive"]).sort_values(["fixed_drive","game_seconds_remaining"]).groupby("fixed_drive").tail(1)
    team_drive_rows = drive_end[drive_end["posteam"] == team]
    def to_secs(x):
        s = str(x)
        if ":" in s:
            m, ss = s.split(":")[:2]
            try:
                return int(m)*60 + int(ss)
            except:
                return 0
        try:
            return int(float(s))
        except:
            return 0
    poss_secs = int(team_drive_rows["drive_time_of_possession"].fillna("0:00").map(to_secs).sum())
    poss_min = round(poss_secs / 60.0, 2)

    prefix = "home" if is_home else "away"
    return {
        f"first_downs_{prefix}": first_downs,
        f"third_down_comp_{prefix}": third_conv,
        f"third_down_att_{prefix}": third_conv + third_fail,
        f"fourth_down_comp_{prefix}": fourth_conv,
        f"fourth_down_att_{prefix}": fourth_conv + fourth_fail,
        f"pass_comp_{prefix}": pass_comp,
        f"pass_att_{prefix}": pass_att,
        f"pass_yards_{prefix}": pass_yds,
        f"rush_att_{prefix}": rush_att,
        f"rush_yards_{prefix}": rush_yds,
        f"total_yards_{prefix}": total_yards,
        f"int_{prefix}": interceptions,
        f"fum_{prefix}": fumbles_lost,
        f"pen_num_{prefix}": pen_num,
        f"pen_yards_{prefix}": pen_yards,
        f"possession_{prefix}": poss_min,
    }

def build_games_table(pbp: pd.DataFrame) -> pd.DataFrame:
    keycols = ["game_id","home_team","away_team","season_type","week","game_date"]
    games = pbp[keycols].drop_duplicates().copy()
    rows = []
    for _, g in games.iterrows():
        gid = g["game_id"]
        home = g["home_team"]; away = g["away_team"]
        week = g["week"]; date = g["game_date"]; season_type = g["season_type"]

        pbp_game = pbp[pbp["game_id"] == gid].copy()
        if pbp_game.empty:
            continue

        # final scores from last row in time
        last = pbp_game.sort_values(["qtr","game_seconds_remaining"]).head(1)
        if last.empty:
            continue
        total_home = int(last["total_home_score"].iloc[0])
        total_away = int(last["total_away_score"].iloc[0])

        qs = compute_quarter_scoring(pbp_game, home, away)
        agg_home = aggregate_team_game(pbp_game, home, is_home=True)
        agg_away = aggregate_team_game(pbp_game, away, is_home=False)

        # season from game_id prefix (YYYY_)
        try:
            season = int(str(gid).split("_")[0])
        except Exception:
            season = pd.to_datetime(date).year if pd.notna(date) else None

        row = {
            "season": season,
            "week": int(week) if pd.notna(week) else None,
            "date": date,
            "time_et": "",
            "game_type": season_type,
            "away": away,
            "home": home,
            "rank_away": np.nan,
            "rank_home": np.nan,
            "conf_away": team_conf(away),
            "conf_home": team_conf(home),
            "neutral": 0,
            "score_away": total_away,
            "score_home": total_home,
            "q1_away": qs["q1_away"], "q2_away": qs["q2_away"], "q3_away": qs["q3_away"], "q4_away": qs["q4_away"], "ot_away": qs["ot_away"],
            "q1_home": qs["q1_home"], "q2_home": qs["q2_home"], "q3_home": qs["q3_home"], "q4_home": qs["q4_home"], "ot_home": qs["ot_home"],
            **agg_away, **agg_home,
            "attendance": np.nan,
            "tv": "",
        }
        rows.append(row)

    out = pd.DataFrame(rows)
    cols = [
        "season","week","date","time_et","game_type","away","home","rank_away","rank_home",
        "conf_away","conf_home","neutral","score_away","score_home",
        "q1_away","q2_away","q3_away","q4_away","ot_away",
        "q1_home","q2_home","q3_home","q4_home","ot_home",
        "first_downs_away","first_downs_home",
        "third_down_comp_away","third_down_att_away","third_down_comp_home","third_down_att_home",
        "fourth_down_comp_away","fourth_down_att_away","fourth_down_comp_home","fourth_down_att_home",
        "pass_comp_away","pass_att_away","pass_yards_away","pass_comp_home","pass_att_home","pass_yards_home",
        "rush_att_away","rush_yards_away","rush_att_home","rush_yards_home",
        "total_yards_away","total_yards_home",
        "fum_away","fum_home","int_away","int_home",
        "pen_num_away","pen_yards_away","pen_num_home","pen_yards_home",
        "possession_away","possession_home","attendance","tv"
    ]
    for c in cols:
        if c not in out.columns:
            out[c] = np.nan
    return out[cols].sort_values(["season","week","date","home","away"]).reset_index(drop=True)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pbp", required=True, help="Path to nflfastR-style play-by-play CSV")
    ap.add_argument("--out", default="games_cfb_like.csv", help="Output CSV path")
    args = ap.parse_args()

    df = pd.read_csv(args.pbp, low_memory=False)
    games = build_games_table(df)
    games.to_csv(args.out, index=False)
    print(f"Wrote {args.out} with {len(games)} games.")

if __name__ == "__main__":
    main()
