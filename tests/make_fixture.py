"""Synthetic data with the competition's schema.

The real files may not be redistributed, so the pipeline is tested on random data
that shares only column names, types and rough scales. Nothing here is a result.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

DRILLS = {
    "WR": ["GAUNTLET_DRILL", "GO_ROUTE_RIGHT", "SLANT_ROUTE_LEFT"],
    "TE": ["GAUNTLET_DRILL", "IN_ROUTE_LEFT"],
    "DB": ["GAUNTLET_DRILL", "W_DRILL"],
    "DL": ["RUN_THE_HOOP_DRILL", "PASS_RUSH_DRILL"],
    "OL": ["PASS_RUSH_DROP", "SCREEN_DRILL"],
}


def sprint(vmax, tau, seconds, lead=1.0):
    t = np.arange(0, seconds, 0.1)
    return np.where(t < lead, 0.05, vmax * (1 - np.exp(-(t - lead) / tau)))


def main(out, n_per_pos=36, games_per_year=6, plays=8, seed=7):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    pid, players, combine, track = 50000, [], [], []
    talent = {}
    for pos in DRILLS:
        for _ in range(n_per_pos):
            pid += 1
            year = int(rng.choice([2023, 2024, 2025]))
            v = {"WR": 10, "DB": 10, "TE": 9.3, "DL": 8.7, "OL": 7.8}[pos] + rng.normal(0, 0.3)
            tax = np.clip(rng.normal(0.08, 0.02), 0, 0.3)
            talent[pid] = (pos, year, v, tax)
            drafted = rng.random() < 0.85
            pick = int(rng.integers(1, 257)) if drafted else np.nan
            players.append((pid, f"Player {pid}", year, pos, "2001-01-01", "State U", "Conf",
                            np.ceil(pick / 36) if drafted else np.nan, np.nan, pick))
            combine.append((year, pid, pos, 74 + rng.normal(0, 2), int(200 + rng.normal(0, 15)), 9.5, 32.0, 77.0,
                            1.55 + rng.normal(0, .04), 4.5 + (10 - v) * .25 + rng.normal(0, .03), 35.0, 122.0,
                            np.nan, np.nan, np.nan, 70, 70.0, 70.0))
            reps = [("FORTY_YARD_DASH", "FORTY_YARD_DASH", k, v * rng.normal(1, .008), 6.5) for k in (1, 2)]
            for d in DRILLS[pos]:
                for k in (1, 2):
                    reps.append((f"SKILL_DRILLS_{pos}", d, k, v * (1 - tax) * rng.normal(1, .012), 8.5))
            for j, (dt, dn, k, vm, sec) in enumerate(reps):
                s = sprint(vm, 0.95, sec) + rng.normal(0, .03, int(round(sec * 10)))
                s = np.abs(s)
                x = 20 + np.cumsum(s) * 0.1
                t = pd.date_range(f"{year}-03-02T10:00:00", periods=len(s), freq="100ms") + pd.Timedelta(minutes=j)
                ts = t.strftime("%Y-%m-%dT%H:%M:%S.%f").str[:-3]
                track.append(pd.DataFrame({
                    "draft_year": year, "event_id": f"{pid}_{j}", "nfl_id": pid, "entity_type": "PLAYER", "time": ts,
                    "drill_type": dt, "drill_name": dn, "attempt": k, "x": x, "y": 25.0 + rng.normal(0, .02, len(s)),
                    "s": s, "a": np.abs(np.gradient(s, .1)), "dis": s * .1, "dir": 90.0}))
    pd.DataFrame(players, columns=["nfl_id", "display_name", "draft_year", "nfl_position", "birth_date", "college_name",
                                   "college_conference", "draft_round", "draft_pick_within_round", "draft_overall_pick"]
                 ).to_csv(out / "players.csv", index=False, na_rep="NA")
    pd.DataFrame(combine, columns=["draft_year", "nfl_id", "combine_position", "combine_height", "combine_weight",
                                   "hand_size", "arm_length", "wing_span", "ten_yd_split", "forty", "vertical",
                                   "broad_jump", "three_cone", "short_shuttle", "bench_reps", "ngs_athleticism_score",
                                   "ngs_college_production_score", "ngs_final_score"]
                 ).to_csv(out / "combine_results.csv", index=False, na_rep="NA")
    pd.concat(track).to_csv(out / "combine_tracking.csv", index=False, na_rep="NA")

    games, pp, gt = [], [], {2023: [], 2024: [], 2025: []}
    routes = ["GO", "OUT", "SLANT", "CROSS", "HITCH"]
    for y in (2023, 2024, 2025):
        for g in range(games_per_year):
            gid = y * 1000000 + 90100 + g
            games.append((gid, gid, y, "REG", g + 1, "KC", "DET"))
            for p, (pos, yr, v, tax) in talent.items():
                if yr > y:
                    continue
                for q in range(plays):
                    play = 10 + q
                    is_rec = pos in ("WR", "TE")
                    target = is_rec and rng.random() < .8
                    caught = target and rng.random() < .8
                    air = float(np.round(rng.gamma(2, 5) - 4, 1))
                    xyac = float(np.round(rng.gamma(2, 2), 2)) if caught else np.nan
                    yac = round(max(0, xyac + rng.normal(0, 2) - 20 * (tax - .08)), 1) if caught else np.nan
                    pr = pos == "DL" and rng.random() < .12
                    row = dict(game_id=gid, play_id=play, team_abbr="KC", nfl_id=p, lined_up_position=pos,
                               play_description="synthetic", quarter=int(rng.integers(1, 5)), down=1, yards_to_go=10,
                               possession_team="KC", yardline_side="KC", yardline_number=int(rng.integers(5, 50)),
                               game_clock="10:00", play_direction="right",
                               pass_result=("C" if caught else "I"), pass_length=air, play_nullified_by_penalty="N",
                               yards_gained=0, team_coverage_man_zone=str(rng.choice(["MAN_COVERAGE", "ZONE_COVERAGE"])),
                               target=bool(target), rec_yards=(air + yac) if caught else np.nan,
                               yards_after_catch=yac, route_ran=str(rng.choice(routes)) if is_rec else np.nan,
                               separation_at_pass_forward=float(rng.gamma(3, 1)) if is_rec else np.nan,
                               cushion=6.0 if is_rec else np.nan, expected_yards_after_catch=xyac,
                               pass_rushers_encountered=1.0 if pos == "OL" else np.nan,
                               peak_pressure_probability_allowed=float(rng.random()) if pos == "OL" else np.nan,
                               pressure_allowed=bool(rng.random() < .08) if pos == "OL" else np.nan,
                               player_get_off=float(rng.normal(.8, .1)) if pos == "DL" else np.nan,
                               time_to_pressure=2.5 if pr else np.nan)
                    pp.append(row)
                    if p % 2 == 0 or caught:
                        n = 60
                        s = np.clip(sprint(v * rng.uniform(.6, .95), 1.0, 6.0, .5) + rng.normal(0, .05, n), 0, None)
                        y_ = np.full(n, 25.0); xs = 30 + np.cumsum(s) * .1
                        if caught:
                            # contact comes ~0.8 s after the catch; slower synthetic players fight on longer
                            hit = 34 + int(rng.integers(4, 14)); end = min(n - 1, hit + 1 + int(rng.poisson(max(1, 6 - 5 * (v - 9.7)))))
                            s[hit:] *= .35; s[end:] = 0; y_ = 25 + np.cumsum(s * rng.normal(0, 2.0)) * .1; dirx = rng.choice([1, 1, 1, .25, -1]); xs = 30 + np.cumsum(s * np.where((np.arange(n) > 20) & (np.arange(n) < 38), dirx, 1)) * .1
                        ev = np.array([None] * n, dtype=object)
                        ev[5], ev[25] = "ball_snap", "pass_forward"
                        if caught:
                            ev[33], ev[34], ev[hit], ev[end] = "pass_arrived", "pass_outcome_caught", "first_contact", "tackle"
                            row["yards_after_catch"] = round(xs[end] - xs[34], 1); row["expected_yards_after_catch"] = max(0, 5 + rng.normal(0, 1.5))
                        t = pd.date_range(f"{y}-09-10T13:00:00", periods=n, freq="100ms") + pd.Timedelta(minutes=q)
                        gt[y].append(pd.DataFrame({
                            "game_id": gid, "play_id": play, "nfl_id": p,
                            "time": t.strftime("%Y-%m-%dT%H:%M:%S.%f").str[:-3],
                            "x": xs, "y": y_, "s": s, "a": np.abs(np.gradient(s, .1)),
                            "dis": s * .1, "o": 90.0, "dir": 90.0, "event": ev}))
    pd.DataFrame(games, columns=["game_id", "game_key", "season", "season_type", "week", "home_team_abbr",
                                 "visitor_team_abbr"]).to_csv(out / "games.csv", index=False)
    pd.DataFrame(pp).to_csv(out / "player_play.csv", index=False, na_rep="NA")
    for y, parts in gt.items():
        pd.concat(parts).to_csv(out / f"game_tracking_{y}.csv", index=False, na_rep="NA")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/synthetic")
