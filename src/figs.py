INK, MUTE, GRID, FAST, SLOW, MID = "#191919", "#666666", "#e6e6e6", "#f47230", "#257de0", "#b5b5b5"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": MID, "axes.labelcolor": MUTE, "xtick.color": MUTE, "ytick.color": MUTE, "text.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": .8, "axes.axisbelow": True, "figure.facecolor": "white", "savefig.facecolor": "white", "figure.dpi": 110})
def head(fig, title, sub):
    fig.text(.012, .985, title, fontsize=16, weight="bold", va="top"); fig.text(.012, .925, sub, fontsize=11, color=MUTE, va="top")
def save(fig, name): fig.savefig(f"{OUT}/{name}.png", dpi=200); plt.show()
# Figure 1 -------------------------------------------------------------------------------------
t = table(W, A_).dropna(subset=["top"]); fig, ax = plt.subplots(figsize=(10, 6.4)); fig.subplots_adjust(top=.84, left=.08, right=.98, bottom=.1)
ax.axhline(0, color=MID, lw=1); ax.scatter(t.top, t.y, s=t.n * 2.2, color=SLOW, alpha=.75, edgecolor="white", lw=1.2)
k = np.polyfit(t.top, t.y, 1, w=np.sqrt(t.n)); xs = np.linspace(t.top.min(), t.top.max(), 50); ax.plot(xs, np.polyval(k, xs), color=INK, lw=2)
bs = np.array([np.polyval(np.polyfit(t.top.values[j], t.y.values[j], 1, w=np.sqrt(t.n.values[j])), xs) for j in (rng.integers(0, len(t), len(t)) for _ in range(1000))]); ax.fill_between(xs, *np.percentile(bs, [2.5, 97.5], 0), color=INK, alpha=.09, lw=0)
lab = pd.concat([t.nlargest(6, "n"), t.nlargest(4, "y"), t.nsmallest(4, "y"), t.nlargest(3, "top"), t.nsmallest(3, "top")]).drop_duplicates("name"); used = []
for _, r in lab.iterrows():
    if all(abs(r.top - a) > .75 or abs(r.y - b) > .16 for a, b in used): ax.annotate(r["name"], (r.top, r.y), xytext=(7, 5), textcoords="offset points", fontsize=9); used.append((r.top, r.y))
q = R["rho_after_oe"]; ax.set_xlim(t.top.min() - .15, t.top.max() + .45); ax.set_xlabel("Top speed in the Combine 40, from sensor tracking (mph)"); ax.set_ylabel("Yards after first contact, over expected, per catch")
head(fig, "The faster the receiver ran in Indianapolis, the less he gains after contact", f"{q['n']} wide receivers with 15+ contacted catches, 2023-25. Dot size = catches. Spearman ρ = {q['rho']:.2f} (95% CI {q['lo']:.2f} to {q['hi']:.2f})"); save(fig, "fig1_speed_vs_after_contact")
# Figure 2: forward progress aligned on first contact --------------------------------------------
z = trk.join(pl.from_pandas(W.loc[W.hit & W.third.isin(["slow", "fast"]) & W.top.notna(), [*KEY, "third", "x_hit"]]), on=KEY).with_columns((C("i") - C("i_hit")).alias("k"), (C("fx") - C("x_hit")).alias("gain"))
z = z.filter((C("k") >= -10) & (C("k") <= 25) & (C("i") <= C("i_end"))).select(*KEY, "third", "k", "gain").to_pandas(); M = z.pivot_table(index=["nfl_id", "game_id", "play_id", "third"], columns="k", values="gain").ffill(axis=1)
fig, ax = plt.subplots(figsize=(10, 5.8)); fig.subplots_adjust(top=.82, left=.08, right=.83, bottom=.11); ax.axvline(0, color=INK, lw=1); ax.axhline(0, color=MID, lw=1); curve = {}
for g, col, lab in (("slow", SLOW, "Slowest third"), ("fast", FAST, "Fastest third")):
    m = M.xs(g, level="third"); ids = m.index.get_level_values(0).values; u, inv = np.unique(ids, return_inverse=True); v = m.values; ok = ~np.isnan(v); v0 = np.where(ok, v, 0)
    num = np.stack([np.bincount(inv, v0[:, j]) for j in range(v.shape[1])], 1); den = np.stack([np.bincount(inv, ok[:, j]) for j in range(v.shape[1])], 1); est = num.sum(0) / den.sum(0)
    B = np.array([num[j].sum(0) / den[j].sum(0) for j in (rng.integers(0, len(u), len(u)) for _ in range(1000))]); lo, hi = np.percentile(B, [2.5, 97.5], 0); xt = m.columns.values / 10
    ax.fill_between(xt, lo, hi, color=col, alpha=.18, lw=0); ax.plot(xt, est, color=col, lw=2.4); ax.annotate(f"{lab}\n{est[-1]:+.2f} yd", (xt[-1], est[-1]), xytext=(8, 16 if g == "slow" else -16), textcoords="offset points", va="center", fontsize=11, weight="bold"); curve[g] = {float(a): round(float(b), 2) for a, b in zip(xt, est) if round(a * 10) % 5 == 0}
R["curve"] = curve; ax.set_xlabel("Seconds from first contact"); ax.set_ylabel("Yards toward the end zone, from contact spot"); ax.text(.03, ax.get_ylim()[1] * .97, "first contact", va="top", fontsize=10, color=MUTE); ax.set_xlim(-1, 2.5)
head(fig, "Same approach, different finish: the gap opens after a defender arrives", "Average forward progress on WR catches, by Combine top-speed third. Bands: 95% CI, players resampled"); save(fig, "fig2_progress_at_contact")
# Figure 3: forest ------------------------------------------------------------------------------
rows = [("Where on the play", ["Before contact", "After contact"]), ("After contact, by class", ["2023 draft class", "2024 draft class", "2025 draft class"]), ("After contact, by depth", ["Behind the line", "1-5 air yards", "6-12 air yards", "13+ air yards"]),
        ("After contact, by direction", ["Running upfield", "Running across", "Coming back to the ball"]), ("Checks", ["Also adjusted for draft slot", "All catches, YAC over league xYAC", "Tight ends"])]
fig, ax = plt.subplots(figsize=(10, 7.6)); fig.subplots_adjust(top=.87, left=.32, right=.97, bottom=.08); y = 0; tk = []
for title, items in rows:
    ax.text(-.47, y, title, transform=ax.get_yaxis_transform(), weight="bold", fontsize=10.5, va="center"); y -= 1
    for it in items:
        s = S[it]; col = FAST if s["hi"] < 0 else MID; ax.plot([s["lo"], s["hi"]], [y, y], color=col, lw=2.4, solid_capstyle="round"); ax.scatter([s["b"]], [y], s=60, color=col, edgecolor="white", lw=1.5, zorder=3); tk.append((y, it)); y -= 1
    y -= .4
ax.axvline(0, color=INK, lw=1); ax.set_yticks([a for a, _ in tk], [b for _, b in tk], color=INK); ax.grid(axis="y", visible=False); ax.set_ylim(y + .6, .8); ax.set_xlabel("Change in yards per catch for +1 mph of Combine top speed"); ax.set_xlim(max(-2.2, min(s["lo"] for s in S.values()) - .05), min(1.5, max(s["hi"] for s in S.values()) + .05))
head(fig, "The speed penalty starts at contact and points one way in every receiver cut", "Yards over expected, adjusted for weight. Bars: 95% CI, players resampled. Orange excludes zero"); save(fig, "fig3_forest")
# Figure 4: specification curve -------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(10, 5.4)); fig.subplots_adjust(top=.81, left=.08, right=.98, bottom=.12); ax.axhline(0, color=INK, lw=1)
for x, col in (("Tracked top speed", FAST), ("Official 40", SLOW)): v = spec[spec.x == x]; ax.scatter(v.index, v.rho, s=26, color=col, label=x, edgecolor="white", lw=.5)
ax.set_xlabel(f"{len(spec)} analyses, sorted"); ax.set_ylabel("Partial Spearman ρ, faster vs. outcome"); ax.set_ylim(min(-.7, spec.rho.min() - .05), max(.15, spec.rho.max() + .05)); ax.legend(frameon=False, loc="lower right", ncol=2)
head(fig, f"{R['spec']['neg']} of {len(spec)} reasonable analyses point the same way", "4 outcomes × 3 catch samples × 3 minimum-catch cut-offs × 4 control sets × 2 speed measures"); save(fig, "fig4_specification_curve")
# Figure 5: trait x outcome map ---------------------------------------------------------------------
from matplotlib.colors import LinearSegmentedColormap
cm = LinearSegmentedColormap.from_list("d", [FAST, "#f2f2f2", SLOW]); g = G.copy(); g.loc[["forty", "ten_yd_split"]] *= -1; names = ["Tracked top speed", "Official 40 (faster = +)", "10-yd split (faster = +)", "Weight", "Height", "Vertical", "Broad jump"]
fig, ax = plt.subplots(figsize=(10, 5.4)); fig.subplots_adjust(top=.74, left=.23, right=.98, bottom=.03); ax.imshow(g.values, cmap=cm, vmin=-.65, vmax=.65, aspect="auto"); ax.grid(False); ax.xaxis.tick_top()
ax.set_xticks(range(6), [c.replace(" over ", "\nover ").replace(" after ", "\nafter ").replace(" before ", "\nbefore ").replace(" at ", "\nat ").replace(" per ", "\nper ") for c in g.columns], color=INK); ax.set_yticks(range(7), names, color=INK); ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
for a in range(7):
    for b in range(6): p = Padj.values[a, b]; ax.text(b, a, f"{g.values[a, b]:+.2f}" + ("*" if p < .05 else ""), ha="center", va="center", weight="bold" if p < .05 else "normal", color=INK)
for e in range(7): ax.axhline(e - .5, color="white", lw=2); ax.axvline(e - .5, color="white", lw=2)
head(fig, "Size costs separation. Speed costs yards after contact.", "Spearman ρ, wide receivers. * survives correction for searching all 42 cells (max-ρ permutation within draft class, p < .05)"); save(fig, "fig5_trait_map")
# Figure 6: what the Combine is worth in season --------------------------------------------------------
F = pd.DataFrame(R["film"]).T; fig, ax = plt.subplots(figsize=(10, 5)); fig.subplots_adjust(top=.8, left=.08, right=.8, bottom=.12)
for c, col, lab, dy in (("rmse_league", MID, "Catches + league average", 0), ("rmse_speed", FAST, "Catches + Combine speed", 0)): ax.plot(F.index, F[c], color=col, lw=2.4, marker="o", ms=8, mec="white"); ax.annotate(lab.replace(" + ", "\n+ "), (F.index[-1], F[c].iloc[-1]), xytext=(10, 0), textcoords="offset points", va="center", weight="bold")
ax.set_xticks(F.index); ax.set_xlabel("Contacted catches seen before forecasting"); ax.set_ylabel("Forecast error, yards per catch (RMSE)"); head(fig, "Start from his Combine speed, not from the league average", f"Error forecasting the same catches, those after a receiver's 20th. Priors learned on the other draft classes. {int(F.players.iloc[0])} receivers"); save(fig, "fig6_film_value")
# Scouting table: yards after contact against the line his speed implies, shrunk for sample size -------------
t = table(W, A_).dropna(subset=["top"]).copy(); t["after"] = players(W, "after").y; c, s2, t2 = variance(H, 1); t["line"] = np.polyval(c, t.top); t["beat"] = t.n / (t.n + s2 / t2) * (t.y - t.line); cols = ["name", "top", "n", "after", "y", "line"]
R["beat"] = t.nlargest(8, "beat")[cols].round(2).values.tolist(); R["trail"] = t.nsmallest(8, "beat")[cols].round(2).values.tolist(); R["fit"] = [float(v) for v in c]
print(json.dumps({x: R[x] for x in ("curve", "beat", "trail", "fit")}, default=float)); json.dump(R, open(f"{OUT}/results.json", "w"), default=float, indent=1)
