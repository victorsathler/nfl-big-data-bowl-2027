state = rng.bit_generator.state   # restored at the end, so the figures below draw the same random numbers as before
# 8. Is yards after contact a trait or noise? Random halves of each receiver's games, many times
def halves(D, col, B=200, need=8):
    D = D.dropna(subset=[col]); p, ids = pd.factorize(D.nfl_id); gk, gi = np.unique(np.c_[p, pd.factorize(D.game_id)[0]], axis=0, return_inverse=True); gi = np.ravel(gi); y = D[col].values; m = len(ids); a, b = np.full((B, m), np.nan), np.full((B, m), np.nan)
    for s in range(B):
        side = rng.integers(0, 2, len(gk))[gi]
        for k, out in ((0, a), (1, b)):
            u = side == k; n = np.bincount(p[u], minlength=m); out[s] = np.where(n >= need, np.bincount(p[u], y[u], m) / np.maximum(n, 1), np.nan)
    return a, b
sb = lambda r: 2 * r / (1 + r)
def reliab(D, col, B=200, boots=1000, perms=500):
    a, b = halves(D, col, B); est = sb(np.nanmean(rho_rows(a, b))); m = a.shape[1]; bt = []
    for _ in range(boots): j = rng.integers(0, m, m); bt.append(sb(np.nanmean(rho_rows(a[:50, j], b[:50, j]))))
    D = D.dropna(subset=[col]).copy(); y = D[col].values; nl = []
    for _ in range(perms): D["_z"] = rng.permutation(y); nl.append(sb(np.nanmean(rho_rows(*halves(D, "_z", 10)))))
    return dict(rel=est, lo=np.percentile(bt, 2.5), hi=np.percentile(bt, 97.5), p=(1 + np.sum(np.array(nl) >= est)) / (1 + len(nl)), null95=np.percentile(nl, 95), players=float((~np.isnan(a) & ~np.isnan(b)).sum(1).mean()))
E = {"rel_after": reliab(W, A_), "rel_yacoe": reliab(W, Y_)}
H2 = H.copy(); H2["resid"] = H2.after_oe - np.polyval(variance(H, 1)[0], H2.top); E["rel_after_without_speed"] = reliab(H2, "resid")
# season to season, and does speed work in the rookie year and later alike?
ps = W[W.after_oe.notna()].groupby(["nfl_id", "season"]).after_oe.agg(["mean", "size"]).reset_index()
for mn in (10, 15, 20): q = ps[ps["size"] >= mn]; q = q.merge(q.assign(season=q.season - 1), on=["nfl_id", "season"]); E[f"yoy_{mn}"] = (*map(float, spearmanr(q.mean_x, q.mean_y)), len(q))
W["rookie"] = W.season == W.draft_year
for l, s in (("rookie", W[W.rookie]), ("later", W[~W.rookie])): E["slope_" + l] = slope(s, A_); E["rho_" + l] = line(s, A_)
# 9. The screen advice: does the fast receiver win it back before contact? All catches behind the line, contacted or not
SC = W[W.pass_length <= 0]; SH = W[(W.pass_length > 0) & (W.pass_length <= 5)]
for c in ("yacoe", "yacoe_own", "yac", "before_oe", "after_oe"): E["screen_" + c] = slope(SC, c); E["short_" + c] = slope(SH, c)
E["screen_thirds"] = SC[SC.top.notna()].groupby("third").agg(pl=("nfl_id", "nunique"), n=("yac", "size"), yac=("yac", "mean"), xyac=("xyac", "mean"), oe=("yacoe", "mean"), own=("yacoe_own", "mean"), before=("before", "mean"), after=("after", "mean"), hit=("hit", "mean"), ten=("yac", lambda v: (v >= 10).mean()), le2=("yac", lambda v: (v <= 2).mean())).round(3).to_dict("index")
# 10. Draft-day card: what the first two classes would have said about the third
c3, s23, t23 = variance(H[H.draft_year < 2025], 1); k = W.groupby("nfl_id").agg(n=("after_oe", "count"), y=("after_oe", "mean"), after=("after", "mean"))
CD = Q[Q.draft_year == 2025].join(k)[["name", "top", "forty", "pick", "n", "y", "after"]]; CD["proj"] = np.polyval(c3, CD.top); E["fit_23_24"] = [*map(float, c3), s23, t23]
E["cards"] = CD[CD.n >= 8].dropna(subset=["proj"]).sort_values("proj").round(2).values.tolist()
v = CD[CD.n >= 8].dropna(subset=["proj"]); E["card_rho"] = (*map(float, spearmanr(v.proj, v.y)), len(v)); a, b = v[v.proj < v.proj.median()], v[v.proj >= v.proj.median()]; E["card_split"] = [float(np.average(z.y, weights=z.n)) for z in (a, b)]
R["stability"] = E; rng.bit_generator.state = state; print(json.dumps(E, default=lambda o: round(float(o), 3)).replace('"', ""))
