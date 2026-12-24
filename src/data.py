import glob, json, os, warnings
import matplotlib.pyplot as plt, numpy as np, pandas as pd, polars as pl
from scipy.stats import rankdata, spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold, cross_val_predict
warnings.filterwarnings("ignore")
DATA = os.environ.get("BDB") or os.path.dirname(glob.glob("/kaggle/input/**/players.csv", recursive=True)[0])
OUT = os.environ.get("BDB_OUT", "/kaggle/working"); NA = ["NA", ""]; KEY = ["game_id", "play_id", "nfl_id"]; C = pl.col
MPH = 3600 / 1760; CAP = 25; MIN_CATCH = 15; SEED = 2027; R = {}   # R collects every number quoted in the writeup

# --- Combine: one row per player ---------------------------------------------------------------
forty = (pl.read_csv(f"{DATA}/combine_tracking.csv", null_values=NA, infer_schema_length=100000)
         .filter((C("entity_type") == "PLAYER") & (C("drill_type") == "FORTY_YARD_DASH")).sort("event_id", "time"))
rep = forty.group_by("event_id", "nfl_id", "attempt").agg((C("s").max() * MPH).alias("top"))
two = rep.sort("attempt").group_by("nfl_id", maintain_order=True).agg("top").filter(C("top").list.len() >= 2)
R["top_speed_retest_rho"] = spearmanr(two["top"].list.get(0), two["top"].list.get(1))[0]
top = rep.group_by("nfl_id").agg(C("top").max()).to_pandas()
P = (pd.read_csv(f"{DATA}/combine_results.csv").merge(pd.read_csv(f"{DATA}/players.csv")[["nfl_id", "display_name", "draft_overall_pick"]], on="nfl_id")
     .merge(top, on="nfl_id", how="left").rename(columns={"combine_weight": "weight", "combine_position": "pos", "display_name": "name"}))
P["pick"] = P.draft_overall_pick.fillna(270)

# --- Games: one row per regular-season catch, with the catch, first contact and end of play from tracking ---
games = pl.read_csv(f"{DATA}/games.csv").filter(C("season_type") == "REG").select("game_id", "season")
plays = pl.read_csv(f"{DATA}/player_play.csv", null_values=NA, infer_schema_length=400000).join(games, on="game_id")
rec = plays.filter(C("target") & (C("pass_result") == "C") & C("yards_after_catch").is_not_null() & (C("play_nullified_by_penalty") != "Y"))
trk = pl.concat([pl.scan_csv(f"{DATA}/game_tracking_{y}.csv", null_values=NA, infer_schema_length=100000)
                 .select(*KEY, "time", "x", "y", "s", "event").join(rec.lazy().select(KEY), on=KEY, how="semi").collect() for y in (2023, 2024, 2025)])
trk = trk.unique([*KEY, "time"], keep="first").sort(*KEY, "time").with_columns(pl.int_range(pl.len()).over(KEY).alias("i"))
def first(name, *events): return trk.filter(C("event").is_in(list(events))).group_by(KEY).agg(C("i").min().alias(name))
marks = (first("i_catch", "pass_outcome_caught").join(first("i_hit", "first_contact"), on=KEY, how="left")
         .join(first("i_end", "tackle", "out_of_bounds", "touchdown", "fumble"), on=KEY, how="left"))
trk = trk.join(marks, on=KEY).join(rec.select(*KEY, "play_direction"), on=KEY)
trk = trk.with_columns(pl.when(C("play_direction") == "right").then(C("x")).otherwise(120 - C("x")).alias("fx"))   # fx grows toward the end zone
def at(col, when, name, off=0): return C(col).filter(C("i") == C(when) + off).first().alias(name)
snap = trk.group_by(KEY).agg(at("fx", "i_catch", "x0"), at("y", "i_catch", "y0"), at("fx", "i_catch", "xa", -3), at("fx", "i_catch", "xb", 2), at("y", "i_catch", "ya", -3),
                             at("y", "i_catch", "yb", 2), at("s", "i_catch", "v_catch"), at("fx", "i_hit", "x_hit"), at("y", "i_hit", "y_hit"), at("s", "i_hit", "v_hit"),
                             ((C("i_hit") - C("i_catch")).first() / 10).alias("t_hit"), ((C("i_end") - C("i_hit")).first() / 10).alias("t_fight"))
d = rec.join(snap, on=KEY).to_pandas().merge(P[["nfl_id", "name", "pos", "draft_year", "top", "forty", "ten_yd_split", "weight", "combine_height", "vertical", "broad_jump", "pick"]], on="nfl_id")
d = d[d.xa.notna() & d.xb.notna() & d.expected_yards_after_catch.notna()].reset_index(drop=True)
d["angle"] = np.degrees(np.arctan2((d.yb - d.ya).abs(), d.xb - d.xa))          # 0 = running at the end zone, 180 = back to the passer
d["sideline"] = np.minimum(d.y0, 160 / 3 - d.y0); d["to_goal"] = 110 - d.x0
d["yac"] = d.yards_after_catch.clip(upper=CAP); d["xyac"] = d.expected_yards_after_catch.clip(upper=CAP); d["yacoe"] = d.yac - d.xyac
d["hit"] = d.x_hit.notna() & (d.t_hit >= 0); d["before"] = np.where(d.hit, d.x_hit - d.x0, np.nan); d["after"] = np.where(d.hit, d.yards_after_catch - d.before, np.nan)
d["before"] = d.before.clip(-5, CAP); d["after"] = d.after.clip(-5, CAP); d["goal_hit"] = 110 - d.x_hit; d["side_hit"] = np.minimum(d.y_hit, 160 / 3 - d.y_hit)
for c in ("route_ran", "team_coverage_man_zone"): d[c + "_"] = d[c].astype("category").cat.codes
def expected(target, feats, rows):                                               # context-only expectation; a player never trains his own expectation
    m = HistGradientBoostingRegressor(max_iter=150, learning_rate=0.05, max_leaf_nodes=8, min_samples_leaf=40, random_state=SEED)
    return pd.Series(cross_val_predict(m, d.loc[rows, feats], d.loc[rows, target], cv=GroupKFold(10), groups=d.loc[rows, "nfl_id"]), index=d.index[rows])
ctx = ["pass_length", "separation_at_pass_forward", "sideline", "to_goal", "angle", "route_ran_", "team_coverage_man_zone_"]
d["yacoe_own"] = d.yac - expected("yac", ctx, d.yac.notna().values)               # our xYAC: knows the situation, never the receiver's speed
hctx = ["goal_hit", "side_hit", "t_hit", "pass_length", "angle", "route_ran_", "team_coverage_man_zone_"]; h = d.hit.values & d.after.notna().values
d["after_oe"] = d.after - expected("after", hctx, h); d["before_oe"] = d.before - expected("before", ctx, h)
W = d[(d.pos == "WR")].copy(); T = d[d.pos == "TE"].copy()
R.update(catches_wr=len(W), wr=W.nfl_id.nunique(), hit_wr=int(W.hit.sum()), catches_te=len(T), te=T.nfl_id.nunique(), yac_track_r=float(np.corrcoef(*d.loc[h, ["after", "yards_after_catch"]].T.values)[0, 1]))
print(R)
