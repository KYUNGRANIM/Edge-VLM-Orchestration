#!/usr/bin/env python3
"""Latency against an assumed link rate: the low-bandwidth scenarios of bandwidth_sensitivity.py as a figure (estimate).

    python3 analysis/system_costs/bandwidth_latency_plot.py   -> analysis/results/figures/bandwidth_latency.{pdf,png},
                                                                analysis/results/bandwidth_latency.csv

per_image() of bandwidth_sensitivity.py (MEDIC held-out 600; routing and processing times as measured, a constrained
hop takes bytes x 8 / rate) is evaluated at ten rates per decade from 0.02 to 50 Mbit/s (R10 preferred numbers):
  (a) link to Jetson   Ours' Pi -> Jetson hop, and Direct@Jetson's camera -> Jetson upload capped at the rate
                       (its "Pi-Jetson link slowed" rows); the camera link stays as measured
  (b) both links       camera -> Pi and Pi -> Jetson at the same rate, Ours against Fixed@Pi, mean and 95th percentile
The CSV holds every plotted value and the measured-link rows. Contention, retransmissions and timeouts are not modelled.
"""
import contextlib
import io
import runpy
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, MultipleLocator, NullLocator  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results"
FIGS = RESULTS / "figures"
FIGS.mkdir(parents=True, exist_ok=True)
sys.argv = [str(HERE / "bandwidth_sensitivity.py"), "medic"]
with contextlib.redirect_stdout(io.StringIO()):
    B = runpy.run_path(str(HERE / "bandwidth_sensitivity.py"))
per_image = B["per_image"]
cam_mbit = float(np.median(B["cam_rate"])) / 1e6  # measured camera -> Pi rate (median, as in wireless_sensitivity.py)
back_mbit = float(np.median(B["back_b"] * 8 / np.maximum(B["back_ms"], 1) * 1000)) / 1e6  # measured Pi -> Jetson rate

R10 = (1, 1.25, 1.6, 2, 2.5, 3.15, 4, 5, 6.3, 8)
RATES = sorted(r for r in {round(m * 10.0 ** e, 6) for e in range(-2, 2) for m in R10} if 0.02 <= r <= 50)
NAME = {"Ours": "Our policy", "Fixed@Pi": "Fixed-Termination@Pi", "Direct@Jetson": "Direct@Jetson"}
SCENARIOS = {  # scenario: (method, links set to the rate, per_image arguments for a rate in bit/s)
    "link_to_jetson": (("Ours", "Pi-Jetson", lambda b: {"b_back": b}),
                       ("Direct@Jetson", "camera-Jetson upload", lambda b: {"b_back": b})),
    "both_links": (("Ours", "camera-Pi and Pi-Jetson", lambda b: {"b_local": b, "b_back": b}),
                   ("Fixed@Pi", "camera-Pi", lambda b: {"b_local": b, "b_back": b})),
}


def row(scenario, name, link, rate, lat):
    return dict(scenario=scenario, method=NAME[name], link=link, assumed_rate_mbit_s=rate,
                mean_latency_s=float(np.mean(lat)), p95_latency_s=float(np.percentile(lat, 95)))


rows = [row("measured", n, "as measured", np.nan, per_image(n)) for n in NAME]
for scenario, entries in SCENARIOS.items():
    rows += [row(scenario, n, link, r, per_image(n, **kw(r * 1e6))) for n, link, kw in entries for r in RATES]
df = pd.DataFrame(rows)
df.round({"mean_latency_s": 3, "p95_latency_s": 3}).to_csv(RESULTS / "bandwidth_latency.csv", index=False)


def series(scenario, method):
    return df[(df.scenario == scenario) & (df.method == method)]


def at(scenario, method, rate=None, stat="mean_latency_s"):
    d = series(scenario, method)
    return float(d[stat].iloc[0] if rate is None else d.loc[np.isclose(d.assumed_rate_mbit_s, rate), stat].iloc[0])


# ---------------- figure (style of figures.py)
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman No9 L", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9.0, "axes.labelsize": 9.0, "axes.linewidth": 0.8,
    "xtick.labelsize": 8.4, "ytick.labelsize": 8.4,
    "xtick.major.width": 0.8, "ytick.major.width": 0.8,
    "xtick.major.size": 3.0, "ytick.major.size": 3.0,
    "figure.dpi": 200, "savefig.dpi": 600,
    "pdf.fonttype": 42, "ps.fonttype": 42,
})
# Ours and Pi as in figures.py; the Jetson rose is a step deeper than its #B86D78 so that it stays apart from the green
# under protanopia and deuteranopia (OKLab difference 8.1 instead of 5.9).
STYLE = {"Our policy": ("#2E7A50", "o"), "Fixed-Termination@Pi": ("#C68A4B", "s"), "Direct@Jetson": ("#B65A80", "^")}
INK, MUTED, REF = "#333333", "#6A6A6A", "#9A9A9A"
DASH = (0, (3.2, 1.8))
FS = 7.2
CLEAR = dict(boxstyle="square,pad=0.1", fc="white", ec="none")  # keeps the dotted grid from running through a label


def marker(ax, x, y, method, filled=True, ms=5.2, z=6):
    color, mk = STYLE[method]
    ax.plot([x], [y], marker=mk, ms=ms + (0.6 if mk == "^" else 0), ls="none", zorder=z, clip_on=False,
            mfc=color if filled else "white", mec="white" if filled else color, mew=0.8 if filled else 1.1)


def rate_line(ax, x, label=None):
    ax.axvline(x, color=REF, lw=0.8, ls=(0, (2.4, 1.6)), zorder=1)
    if label:
        ax.annotate(label, xy=(x, 1), xycoords=("data", "axes fraction"), xytext=(3, -2), textcoords="offset points",
                    ha="left", va="top", fontsize=FS, color=MUTED)


fig, (a, b) = plt.subplots(1, 2, figsize=(6.3, 2.6))

# (a) link to Jetson constrained: measured operating points and the 0.05 Mbit/s cap
for m in ("Our policy", "Direct@Jetson"):
    d = series("link_to_jetson", m)
    a.plot(d.assumed_rate_mbit_s, d.mean_latency_s, color=STYLE[m][0], lw=1.5, zorder=3)
rate_line(a, 0.05, "0.05 Mbit/s cap")
m_ours, m_dj = at("measured", "Our policy"), at("measured", "Direct@Jetson")
c_ours, c_dj = at("link_to_jetson", "Our policy", 0.05), at("link_to_jetson", "Direct@Jetson", 0.05)
marker(a, back_mbit, m_ours, "Our policy", filled=False)
marker(a, cam_mbit, m_dj, "Direct@Jetson", filled=False)
marker(a, 0.05, c_ours, "Our policy", ms=6.6)
marker(a, 0.05, c_dj, "Direct@Jetson", ms=4.6, z=7)
a.annotate(f"{m_ours:.1f} s, measured\nPi–Jetson rate ({back_mbit:.0f} Mbit/s)", xy=(back_mbit, m_ours), xytext=(-2, 5),
           textcoords="offset points", ha="right", va="bottom", fontsize=FS, color=INK, bbox=CLEAR)
a.annotate(f"{m_dj:.1f} s, measured\ncamera rate ({cam_mbit:.1f} Mbit/s)", xy=(cam_mbit, m_dj), xytext=(2, 5),
           textcoords="offset points", ha="left", va="bottom", fontsize=FS, color=INK, bbox=CLEAR)
a.annotate(f"Our policy {c_ours:.1f} s\nDirect@Jetson {c_dj:.1f} s", xy=(0.05, (c_ours + c_dj) / 2), xytext=(10, 22),
           textcoords="offset points", ha="left", va="bottom", fontsize=FS, color=INK, bbox=CLEAR,
           arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6, shrinkA=0, shrinkB=4))
a.set_title("(a) Link to Jetson constrained", fontsize=9, loc="left", pad=4)
a.set_ylabel("Estimated mean latency (s)")
a.set_ylim(0, 1.06 * series("link_to_jetson", "Direct@Jetson").mean_latency_s.max())
a.yaxis.set_major_locator(MultipleLocator(25))

# (b) both inter-tier links constrained: mean (solid) and 95th percentile (dashed), values at 0.1 Mbit/s
for m in ("Our policy", "Fixed-Termination@Pi"):
    d = series("both_links", m)
    b.plot(d.assumed_rate_mbit_s, d.mean_latency_s, color=STYLE[m][0], lw=1.5, zorder=3)
    b.plot(d.assumed_rate_mbit_s, d.p95_latency_s, color=STYLE[m][0], lw=1.5, ls=DASH, zorder=3)
    for stat in ("mean_latency_s", "p95_latency_s"):
        marker(b, 0.1, at("both_links", m, 0.1, stat), m)
rate_line(b, 0.1)
x0, y0, dy, t = 0.245, 0.90, 0.092, b.transAxes  # readout table: glyph and name, mean, 95th percentile
b.add_patch(Rectangle((x0 - 0.02, y0 - 2 * dy - 0.045), 1.0 - x0 + 0.02, 2 * dy + 0.125, transform=t, fc="white",
                      ec="#CFCFCF", lw=0.7, alpha=0.9, zorder=4))  # the frame of the Fig. 4 legend
b.text(x0, y0, "At 0.1 Mbit/s", transform=t, ha="left", va="baseline", fontsize=FS, color=MUTED, zorder=5)
for x, head in ((0.79, "mean"), (0.985, "95th pct.")):
    b.text(x, y0, head, transform=t, ha="right", va="baseline", fontsize=FS, color=MUTED, zorder=5)
for i, m in enumerate(("Our policy", "Fixed-Termination@Pi"), start=1):
    y = y0 - i * dy
    color, mk = STYLE[m]
    b.add_line(Line2D([x0, x0 + 0.03, x0 + 0.06], [y + 0.022] * 3, transform=t, color=color, lw=1.5, marker=mk,
                      markevery=[1], ms=4.2, mfc=color, mec="white", mew=0.6, zorder=5))
    b.text(x0 + 0.072, y, m, transform=t, ha="left", va="baseline", fontsize=FS, color=INK, zorder=5)
    for x, stat in ((0.79, "mean_latency_s"), (0.985, "p95_latency_s")):
        b.text(x, y, f"{at('both_links', m, 0.1, stat):.1f} s", transform=t, ha="right", va="baseline", fontsize=FS,
               color=INK, zorder=5)
b.set_title("(b) Both inter-tier links constrained", fontsize=9, loc="left", pad=4)
b.set_ylabel("Estimated latency (s)")
b.set_ylim(0, 1.04 * series("both_links", "Our policy").p95_latency_s.max())
b.yaxis.set_major_locator(MultipleLocator(100))

for ax in (a, b):
    ax.set_xscale("log")
    ax.set_xlim(RATES[0], RATES[-1])
    ax.xaxis.set_major_locator(FixedLocator([0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("Assumed link rate (Mbit/s)")
    ax.grid(True, linestyle=":", linewidth=0.45, color="#E2E2E2", zorder=0)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(INK); ax.spines["bottom"].set_color(INK)
handles = [Line2D([0], [0], color=c, lw=1.5, marker=mk, ms=4.6, mfc=c, mec="white", mew=0.7, label=m)
           for m, (c, mk) in STYLE.items()]
handles += [Line2D([0], [0], color=MUTED, lw=1.5, label="mean"),
            Line2D([0], [0], color=MUTED, lw=1.5, ls=DASH, label="95th percentile")]
fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=5, frameon=False, fontsize=7.6,
           handlelength=2.2, columnspacing=1.4, borderaxespad=0.1)
fig.tight_layout(pad=0.25, rect=(0, 0, 1, 0.93))
fig.savefig(FIGS / "bandwidth_latency.png", dpi=200, bbox_inches="tight", pad_inches=0.02, facecolor="white")
fig.savefig(FIGS / "bandwidth_latency.pdf", bbox_inches="tight", pad_inches=0.02, facecolor="white",
            metadata={"CreationDate": None})  # no timestamp, so a re-run writes the same file
plt.close(fig)

print(f"MEDIC held-out {len(B['m5'])} (estimate); measured camera-Pi {cam_mbit:.2f} Mbit/s, Pi-Jetson {back_mbit:.1f} "
      f"Mbit/s (median); {len(RATES)} rates {RATES[0]:g}..{RATES[-1]:g} Mbit/s")
print("  mean / p95 latency s       measured        (a) link to Jetson 0.05   (b) both links 0.1")
for m in NAME.values():
    cells = [f"{at('measured', m):6.1f} /{at('measured', m, stat='p95_latency_s'):6.1f}"]
    for scenario, rate in (("link_to_jetson", 0.05), ("both_links", 0.1)):
        cells.append(f"{at(scenario, m, rate):10.1f} /{at(scenario, m, rate, 'p95_latency_s'):6.1f}"
                     if len(series(scenario, m)) else f"{'-':>18s}")
    print(f"  {m:22s}" + "   ".join(cells))
print(f"written: {FIGS / 'bandwidth_latency.pdf'}, .png, {RESULTS / 'bandwidth_latency.csv'}")
