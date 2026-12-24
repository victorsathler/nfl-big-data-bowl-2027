"""Card image for the Kaggle writeup (560x280, drawn at 2x). The left square also works alone as the thumbnail."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SLOW, FAST, INK, MUTED, BG = "#257de0", "#f47230", "#0b0b0b", "#52514e", "#fcfcfb"
fig = plt.figure(figsize=(5.6, 2.8), dpi=200, facecolor=BG)
fig.text(.04, .81, "Fast Until Touched", fontsize=16, weight="bold", color=INK)
fig.text(.04, .71, "Yards after first contact", fontsize=10, color=MUTED)
ax = fig.add_axes([.04, .10, .43, .52], facecolor=BG)
for y, v, c, name in [(1, 3.22, SLOW, "Slowest third"), (0, 2.53, FAST, "Fastest third")]:
    ax.barh(y, v, height=.42, color=c)
    ax.text(0, y + .28, name, fontsize=10, color=INK, va="bottom")
    ax.text(v + .08, y, f"{v:.2f}", fontsize=14, weight="bold", color=INK, va="center")
ax.set_xlim(0, 4.2); ax.set_ylim(-.3, 1.7); ax.axis("off")
fig.text(.57, .43, "\u22120.69", fontsize=38, weight="bold", color=FAST)
fig.text(.57, .32, "yards per contacted catch", fontsize=10, color=INK)
fig.text(.57, .23, "for the fastest receivers", fontsize=10, color=INK)
fig.savefig("writeup/card.png", facecolor=BG)
