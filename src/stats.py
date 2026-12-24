rng = np.random.default_rng(SEED)
def players(df, col, n=MIN_CATCH):
    g = df[df[col].notna()].groupby("nfl_id").agg(y=(col, "mean"), n=(col, "size")); return g[g.n >= n]
def table(df, col, n=MIN_CATCH): return players(df, col, n).join(P.set_index("nfl_id"), how="left")
def rho_rows(X, Y):                                                               # Spearman per row, pairwise-complete, vectorised
    bad = np.isnan(X) | np.isnan(Y); X, Y = (rankdata(np.where(bad, np.inf, v), axis=1) for v in (X, Y)); n = (~bad).sum(1); X, Y = (np.where(bad, 0, v - (np.where(bad, 0, v).sum(1) / n)[:, None]) for v in (X, Y))
    return (X * Y).sum(1) / np.sqrt((X ** 2).sum(1) * (Y ** 2).sum(1))
def boot_rho(x, y, B=4000): j = rng.integers(0, len(x), (B, len(x))); return np.nanpercentile(rho_rows(x[j].astype(float), y[j].astype(float)), [2.5, 97.5])
def line(df, col, x="top"):
    t = table(df, col).dropna(subset=[x]); r, p = spearmanr(t[x], t.y); lo, hi = boot_rho(t[x].values, t.y.values); return dict(rho=r, p=p, lo=lo, hi=hi, n=len(t))
# 1. Player level: tracked top speed vs yards after catch, and where on the play the difference arises
for c in ("yacoe", "yacoe_own", "yac", "xyac", "before_oe", "after_oe", "after", "v_catch", "v_hit", "t_fight"): R["rho_" + c] = line(W, c)
R["rho_yacoe_official40"] = line(W, "yacoe", "forty"); R["rho_after_official40"] = line(W, "after_oe", "forty"); R["rho_yacoe_te"] = line(T, "yacoe"); R["rho_after_te"] = line(T, "after_oe")
# 2. Catch level: yards per catch for +1 mph, all receivers kept, players resampled as blocks
def slope(df, col, controls=("weight",), B=1500, x="top"):
    e = df.dropna(subset=[col, x, *controls]); g = [v for v in e.groupby("nfl_id").indices.values()]; X = np.c_[np.ones(len(e)), e[x], e[list(controls)]]; Y = e[col].values
    # sufficient statistics per player make the block bootstrap fast
    A = np.stack([X[j].T @ X[j] for j in g]); b = np.stack([X[j].T @ Y[j] for j in g]); fit = lambda w: np.linalg.lstsq(np.tensordot(w, A, 1), w @ b, rcond=None)[0][1]
    est = fit(np.ones(len(g))); s = [fit(np.bincount(rng.integers(0, len(g), len(g)), minlength=len(g)).astype(float)) for _ in range(B)]; lo, hi = np.percentile(s, [2.5, 97.5])
    return dict(b=est, lo=lo, hi=hi, n=len(e), players=len(g))
A_, Y_ = "after_oe", "yacoe"; S = {"Before contact": slope(W, "before_oe"), "After contact": slope(W, A_)}
for y in (2023, 2024, 2025): S[f"{y} draft class"] = slope(W[W.draft_year == y], A_)
for lab, lo, hi in (("Behind the line", -30, 0), ("1-5 air yards", 0, 5), ("6-12 air yards", 5, 12), ("13+ air yards", 12, 99)): S[lab] = slope(W[(W.pass_length > lo) & (W.pass_length <= hi)], A_)
for lab, lo, hi in (("Running upfield", -1, 45), ("Running across", 45, 100), ("Coming back to the ball", 100, 181)): S[lab] = slope(W[(W.angle > lo) & (W.angle <= hi)], A_)
S["Also adjusted for draft slot"] = slope(W, A_, ("weight", "pick")); S["All catches, YAC over league xYAC"] = slope(W, Y_); S["Tight ends"] = slope(T, A_); R["slopes"] = S
t = table(W, A_).dropna(subset=["top"]); R["loo_rho"] = [float(f([spearmanr(t.drop(i).top, t.drop(i).y)[0] for i in t.index])) for f in (min, max)]   # drop any one receiver
# 3. Did we just get lucky? Shuffle whole Combine profiles between receivers of the same draft class, keep the best |rho| of the entire search each time
traits = ["top", "forty", "ten_yd_split", "weight", "combine_height", "vertical", "broad_jump"]
rt = plays.filter(C("route_ran").is_not_null() & C("pass_result").is_not_null()).to_pandas(); rt["yprr"] = rt.rec_yards.fillna(0); rt = rt.merge(P[["nfl_id", "pos"]], on="nfl_id"); rt = rt[rt.pos == "WR"]
outs = {"YAC over expected": table(W, "yacoe").y, "Yards after contact": table(W, "after_oe").y, "Yards before contact": table(W, "before_oe").y, "Raw YAC": table(W, "yac").y,
        "Separation at throw": table(rt, "separation_at_pass_forward", 60).y, "Yards per route": table(rt, "yprr", 100).y}
Q = P[P.pos == "WR"].set_index("nfl_id"); Y = pd.DataFrame(outs).reindex(Q.index)
X0, Y0 = Q[traits].values.astype(float), Y.values.astype(float); cls = [np.where(Q.draft_year.values == y)[0] for y in (2023, 2024, 2025)]
def grid(ix): return np.stack([[rho_rows(X0[ix, a], np.broadcast_to(Y0[:, b], ix.shape)) for b in range(Y0.shape[1])] for a in range(X0.shape[1])])   # traits x outcomes x shuffles
ident = np.arange(len(Q))[None]; G = pd.DataFrame(grid(ident)[:, :, 0], index=traits, columns=Y.columns); ix = np.repeat(ident, int(os.environ.get("PERM", 5000)), 0)
for c in cls: ix[:, c] = rng.permuted(ix[:, c], axis=1)
null = np.nanmax(np.abs(grid(ix)), axis=(0, 1))
Padj = G.abs().map(lambda v: np.nan if np.isnan(v) else (1 + np.sum(np.array(null) >= v)) / (1 + len(null))); R["grid"] = G.round(2).to_dict(); R["grid_padj"] = Padj.round(4).to_dict()
# 4. Would other reasonable analysts agree? Every combination of outcome, predictor, threshold, controls and sample
def prho(t, x, Z):
    t = t.dropna(subset=["y", x, *Z]); M = np.apply_along_axis(rankdata, 0, t[["y", x, *Z]].values.astype(float)); A = np.c_[np.ones(len(M)), M[:, 2:]]; f = lambda v: v - A @ np.linalg.lstsq(A, v, rcond=None)[0]
    return np.corrcoef(f(M[:, 0]), f(M[:, 1]))[0, 1], len(t)
spec = []
for col, ol in (("yacoe", "League xYAC"), ("yacoe_own", "Our xYAC (no speed input)"), ("after_oe", "After contact, adjusted"), ("after", "After contact, raw")):
    for sl, sub in (("All catches", W), ("No screens", W[W.pass_length > 0]), ("No deep balls", W[W.pass_length <= 20])):
        for n in (10, 15, 25):
            t = table(sub, col, n)
            for x, xl in (("top", "Tracked top speed"), ("forty", "Official 40")):
                for zl, Z in (("None", []), ("Weight", ["weight"]), ("Weight + draft slot", ["weight", "pick"]), ("Weight + slot + class", ["weight", "pick", "draft_year"])):
                    r, k = prho(t, x, Z); spec.append((ol, sl, n, xl, zl, r if x == "top" else -r, k))
spec = pd.DataFrame(spec, columns=["outcome", "sample", "min", "x", "controls", "rho", "n"]).sort_values("rho").reset_index(drop=True)
R["spec"] = dict(k=len(spec), neg=int((spec.rho < 0).sum()), med=spec.rho.median(), by=spec.groupby(["outcome", "x"]).rho.median().round(2).reset_index().values.tolist())
# 5. Would it have worked on draft day? Learn the line on two classes, forecast the third
for col in (A_, Y_):
    f = table(W, col).dropna(subset=["top"]); f["pred"] = np.nan; f["base"] = np.nan
    for y in (2023, 2024, 2025):
        a, m = f[f.draft_year != y], f.draft_year == y; f.loc[m, "pred"] = np.polyval(np.polyfit(a.top, a.y, 1, w=np.sqrt(a.n)), f.top[m]); f.loc[m, "base"] = np.average(a.y, weights=a.n)
    e = lambda c: float(np.average((f[c] - f.y).abs(), weights=f.n)); R["oos_" + col] = dict(rho=spearmanr(f.pred, f.y)[0], mae=e("pred"), mae_mean=e("base"), by={int(y): (round(spearmanr(v.pred, v.y)[0], 2), len(v)) for y, v in f.groupby("draft_year")})
# 6. Selection: who reaches 15 catches?
Q["made"] = Q.index.isin(table(W, "yacoe").index); q3 = pd.qcut(Q.top, 3, labels=["slow", "mid", "fast"]); R["made_by_speed"] = Q.groupby(q3).made.agg(["mean", "size"]).round(2).values.tolist(); R["cuts"] = Q.top.quantile([1/3, 2/3]).round(2).tolist()
def third(df): return pd.cut(df.top, [-1, *Q.top.quantile([1/3, 2/3]), 99], labels=["slow", "mid", "fast"]).astype(str)
W["third"] = third(W); g = W[W.top.notna()]
R["thirds"] = g.groupby("third").agg(players=("nfl_id", "nunique"), catches=("yac", "size"), yac=("yac", "mean"), xyac=("xyac", "mean"), oe=("yacoe", "mean"), before=("before", "mean"), after=("after", "mean"), after_oe=("after_oe", "mean"), hit=("hit", "mean"), vhit=("v_hit", "mean"), fight=("t_fight", "mean"), five=("after", lambda v: (v.dropna() >= 5).mean())).round(3).to_dict("index")
hv = [spearmanr(*pd.concat([players(W[W.game_id % 2 == k], c, 8).y for k in (0, 1)], axis=1).dropna().T.values)[0] for c in (Y_, A_)]; R["split_half"] = [2 * v / (1 + v) for v in hv]
gb = [v for _, v in g[g.hit & g.third.isin(["slow", "fast"])].groupby("nfl_id")]; stat = lambda L: (lambda z: [z[z.third == "slow"].after.mean() - z[z.third == "fast"].after.mean(), (z[z.third == "slow"].after >= 5).mean() - (z[z.third == "fast"].after >= 5).mean()])(pd.concat(L)[["third", "after"]])
bs = np.array([stat([gb[j] for j in rng.integers(0, len(gb), len(gb))]) for _ in range(1000)]); R["gap_after_yards"], R["gap_five_plus"] = [[float(e), *map(float, np.percentile(bs[:, j], [2.5, 97.5]))] for j, e in enumerate(stat(gb))]
# 7. In season: how much film is the Combine worth? Shrink a receiver's first k contact catches toward (a) the league mean or (b) the line his speed implies; score both on the same target, his catches after the 20th
H = W[W.after_oe.notna() & W.top.notna()].sort_values(["game_id", "play_id"])
def variance(D, speed):                                                          # within-player variance and true between-player variance around the prior
    q = D.groupby("nfl_id").after_oe.agg(["mean", "var", "size"]).join(D.groupby("nfl_id").top.first()); q = q[q["size"] >= 5]; w = q["size"]; s2 = np.average(q["var"], weights=w - 1)
    c = np.polyfit(q.top, q["mean"], 1, w=np.sqrt(w)) if speed else np.array([0, np.average(q["mean"], weights=w)]); r = q["mean"] - np.polyval(c, q.top); return c, s2, max(np.average(r ** 2, weights=w) - s2 * len(q) / w.sum(), .02)
rows = []
for k in (0, 5, 10, 15, 20):
    for y in (2023, 2024, 2025):
        fit = {sp: variance(H[H.draft_year != y], sp) for sp in (0, 1)}
        for pid, v in H[H.draft_year == y].groupby("nfl_id"):
            if len(v) >= 35: m = v.after_oe.values; rows.append((k, len(v) - 20, m[20:].mean(), *[(m[:k].sum() + s2 / t2 * np.polyval(c, v.top.iloc[0])) / (k + s2 / t2) for c, s2, t2 in fit.values()]))
wk = pd.DataFrame(rows, columns=["k", "n", "rest", "league", "speed"]); R["film"] = {int(k): dict(players=len(v), rmse_league=float(np.sqrt(np.average((v.league - v.rest) ** 2, weights=v.n))), rmse_speed=float(np.sqrt(np.average((v.speed - v.rest) ** 2, weights=v.n))), rho_league=spearmanr(v.league, v.rest)[0], rho_speed=spearmanr(v.speed, v.rest)[0]) for k, v in wk.groupby("k")}
(_, s2, t0), (_, _, t1) = variance(H, 0), variance(H, 1); r2 = 1 - t1 / t0; R["film_weight"] = dict(sd_catch=s2 ** .5, sd_talent=t0 ** .5, share_from_speed=r2, catches_for_half_weight=s2 / t0)
w0, w20 = wk[wk.k == 0], wk[wk.k == 20]; e = {"league0": (w0.league - w0.rest).values ** 2, "speed0": (w0.speed - w0.rest).values ** 2, "league20": (w20.league - w20.rest).values ** 2}; nw = w0.n.values; rm = lambda c, j: np.average(e[c][j], weights=nw[j]) ** .5
R["film_gap"] = {c: [float(rm(c, np.arange(len(nw))) - rm("speed0", np.arange(len(nw)))), *np.percentile([rm(c, j) - rm("speed0", j) for j in rng.integers(0, len(nw), (2000, len(nw)))], [2.5, 97.5]).tolist()] for c in ("league0", "league20")}   # extra error against "Combine speed, no catches"
print(json.dumps(R, default=lambda o: round(float(o), 3)).replace('"', "")[:14000])
