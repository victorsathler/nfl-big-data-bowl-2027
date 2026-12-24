"""Card image for the Kaggle writeup (560x280, drawn at 2x)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SLOW, FAST, INK, MUTED, BG = "#257de0", "#f47230", "#0b0b0b", "#52514e", "#fcfcfb"
fig = plt.figure(figsize=(5.6, 2.8), dpi=200, facecolor=BG)
fig.text(.05, .80, "Fast Until Touched", fontsize=19, weight="bold", color=INK)
fig.text(.05, .69, "Yards after first contact, per contacted catch", fontsize=9.5, color=MUTED)
ax = fig.add_axes([.05, .10, .9, .50], facecolor=BG)
for y, v, c, name in [(1, 3.22, SLOW, "Slowest third at the Combine"), (0, 2.53, FAST, "Fastest third at the Combine")]:
    ax.barh(y, v, height=.42, color=c)
    ax.text(0, y + .30, name, fontsize=9.5, color=INK, va="bottom")
    ax.text(v + .06, y, f"{v:.2f}", fontsize=15, weight="bold", color=INK, va="center")
ax.set_xlim(0, 3.75); ax.set_ylim(-.3, 1.7); ax.axis("off")
fig.savefig("writeup/card.png", facecolor=BG)
