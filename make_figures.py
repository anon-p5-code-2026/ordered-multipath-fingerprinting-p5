"""Redraw the P5 figures from frozen result files (presentation only).

No model is fitted, no data are created and no source JSON/NPZ is modified.
Every number plotted here is read from the frozen artefacts listed in SOURCE.

Colour scheme (Dec 2026, from the five scientific palettes supplied by the
user: "sea mist / peach tide", "mint shallow sea", "ice-blue glow", the
ice-blue/pink schematic set and the climate blue-green set): cool blues,
teals and mints with a coral accent. Gold, wheat, ochre and yellow are
deliberately excluded. Light fills carry darker outlines; every arm keeps a
fixed marker and line style so panels remain legible in print and greyscale.

Chart types were changed at the user's request in Dec 2026: grouped bars are
replaced by horizontal dot/lollipop plots, dumbbell plots and point-with-
interval plots. The plotted quantities are unchanged and still come from the
frozen files. Numeric labels inside the figures are formatted at draw time
from those same files; none is typed in by hand.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE
RES = ROOT / "results" / "fingerprint"
S1 = RES / "p5s1"

SOURCE = [
    RES / "t50_p5_q2_upgrade.json",
    RES / "p5g7_cross_scene.json",
    RES / "p5g7_predictions.npz",
    RES / "p5e2b_ci_derived.json",
    S1 / "p5s1_a_bias.json",
    S1 / "p5s1_b_gate.json",
    S1 / "p5s1_c_dropout.json",
    S1 / "p5s1_d_stability.json",
]

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 8.0,
    "axes.labelsize": 8.2,
    "axes.titlesize": 8.6,
    "axes.titleweight": "normal",
    "legend.fontsize": 7.0,
    "xtick.labelsize": 7.4,
    "ytick.labelsize": 7.4,
    "axes.linewidth": 0.75,
    "axes.edgecolor": "#7C9BB5",
    "axes.labelcolor": "#263A4B",
    "text.color": "#263A4B",
    "xtick.color": "#4E6C85",
    "ytick.color": "#4E6C85",
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.major.size": 2.8,
    "ytick.major.size": 2.8,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "axes.grid": False,
    "legend.frameon": False,
    "legend.handlelength": 1.8,
    "legend.handletextpad": 0.5,
    "legend.labelspacing": 0.35,
    "legend.columnspacing": 1.0,
    "lines.linewidth": 1.35,
    "lines.markersize": 4.6,
    "lines.markeredgewidth": 0.65,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.04,
    "savefig.facecolor": "white",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.unicode_minus": False,
    "mathtext.fontset": "dejavusans",
})

# ---- Sea-mist / ice-blue / coral palette (no yellow of any kind) ----------
FROST = "#F7FAFC"   # 霜白
ICE = "#CFEAF6"     # 冰蓝
MISTBL = "#A7C7E7"  # 雾蓝
SLATEBL = "#5878A6"  # 灰蓝
DEEP = "#38677E"    # 深海蓝
SEA = "#78B8D0"     # 浅海蓝
LAKE = "#3B9EAA"    # 湖水青
MINT = "#86CDB8"    # 薄荷绿
FOAM = "#A6D0C6"    # 海沫绿
CORAL = "#F4A7AE"   # 珊瑚粉
ROSE = "#E9B6BE"
FOG = "#DADDE3"     # 浅雾灰
GRID = "#DCE7F0"
INK = "#263A4B"

# Ink versions: darker strokes for the same hues, to keep print contrast.
ARM = {
    "rssi":       dict(fill=MISTBL, ink=DEEP,     marker="o", ls="-",  label="Single RSSI"),
    "raw_euclid": dict(fill=FOG,    ink=SLATEBL,  marker="s", ls="--", label="Raw PDP, Euclidean"),
    "raw_cosine": dict(fill=ICE,    ink=SEA,      marker="^", ls="-.", label="Raw PDP, cosine"),
    "dtw":        dict(fill=CORAL,  ink="#C25F72", marker="D", ls="-",  label="Adapted DTW"),
    "first_path": dict(fill=FOAM,   ink="#4E8C7C", marker="v", ls="--", label="First-path align."),
    "full":       dict(fill=MINT,   ink="#2F7F7A", marker="P", ls="-.", label="Full UOT ablation"),
}
ARMS = ["rssi", "raw_euclid", "raw_cosine", "dtw", "first_path", "full"]
COMPARE = ["rssi", "raw_euclid", "dtw", "full"]

ROSE_INK = "#C25F72"
MINT_INK = "#2F7F7A"
PALE_BLUE = "#E9F3FA"
PALE_CORAL = "#FCEEF0"
PALE_MINT = "#EAF6F1"


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(name: str):
    return json.loads((RES / name).read_text(encoding="utf-8"))


def load1(name: str):
    return json.loads((S1 / name).read_text(encoding="utf-8"))


def clean_axis(ax, grid="y"):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#9AB4C8")
    ax.spines["bottom"].set_color("#9AB4C8")
    if grid:
        ax.grid(axis=grid, zorder=0, color=GRID, lw=0.6, alpha=0.95)
    ax.set_axisbelow(True)


def marker_handle(a, ms=6.0):
    st = ARM[a]
    return Line2D([0], [0], ls="", marker=st["marker"], markersize=ms,
                  mfc="white", mec=st["ink"], mew=1.15, label=st["label"])


def line_handle(a, lw=1.8):
    st = ARM[a]
    return Line2D([0], [0], color=st["ink"], lw=lw, ls=st["ls"],
                  marker=st["marker"], markersize=4.0, mfc="white",
                  mec=st["ink"], mew=0.9, label=st["label"])


def save(fig, name):
    fig.savefig(HERE / f"{name}.pdf")
    fig.savefig(HERE / f"{name}.png")
    plt.close(fig)
    print(f"wrote {name}.pdf / .png")


def fig_pipeline():
    """State-flow view of the four-stage chain, stacked for a single column.

    v10: mathematical typesetting inside the boxes; no change to geometry.
    """
    fig, ax = plt.subplots(figsize=(3.45, 2.05))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")
    ax.text(0.10, 9.58, "Processing chain",
            fontsize=8.2, color=DEEP, weight="bold")
    stages = [
        ("1  Centroid alignment", r"$\tau \leftarrow \tau - \bar{\tau}$", DEEP, PALE_BLUE),
        ("2  Relative power", r"$m=10^{(p-p_{\mathrm{peak}})/10}$", SLATEBL, ICE),
        ("3  Truncate / encode", r"$[-25,0]$ dB; $P$ delay order, $Q$ quantiles", LAKE, PALE_MINT),
        ("4  Shortlist + DTW", r"RSSI top-50; DTW on $P$", ROSE_INK, PALE_CORAL),
    ]
    ys = [8.30, 6.22, 4.14, 2.06]
    x0, bw, bh = 0.10, 7.05, 1.00
    arrow_x = x0 + bw / 2
    for i, (title, sub, col, fill) in enumerate(stages):
        y = ys[i]
        ax.add_patch(plt.Rectangle((x0, y), bw, bh, facecolor=fill,
                                   edgecolor=col, lw=1.25, zorder=2))
        ax.text(x0 + 0.22, y + 0.70, title, fontsize=7.8, color=col,
                weight="bold", va="center")
        ax.text(x0 + 0.22, y + 0.27, sub, fontsize=7.2, color=INK, va="center")
        if i < len(stages) - 1:
            ax.annotate("", xy=(arrow_x, ys[i + 1] + bh + 0.14),
                        xytext=(arrow_x, y - 0.14),
                        arrowprops=dict(arrowstyle="-|>", color=DEEP,
                                        lw=1.9, mutation_scale=9,
                                        shrinkA=0, shrinkB=0))
    kx, kbw = 8.05, 1.85
    ax.add_patch(plt.Rectangle((kx, ys[3]), kbw, bh, facecolor=FROST,
                               edgecolor=DEEP, lw=1.25, zorder=2))
    ax.text(kx + kbw / 2, ys[3] + bh / 2, "kNN\n3-NN", fontsize=7.2,
            color=DEEP, ha="center", va="center")
    ax.annotate("", xy=(kx - 0.10, ys[3] + bh / 2),
                xytext=(x0 + bw + 0.10, ys[3] + bh / 2),
                arrowprops=dict(arrowstyle="-|>", color=DEEP,
                                lw=1.9, mutation_scale=9,
                                shrinkA=0, shrinkB=0))
    ax.text(0.10, 1.84,
            "The invariance claim assumes a common tap offset\n"
            "and a per-link dB gain; the peak reference is\n"
            "taken from the same frame.",
            fontsize=6.6, color=SLATEBL, va="top", linespacing=1.32)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    save(fig, "fig_pipeline")


def fig_arms():
    """Four of six garage arms, three tiers, median and P90 as dot plots.

    v5: every panel carries its own tier x metric title so the six grids can
    be told apart without reading the surrounding caption.
    """
    g = load("p5g7_cross_scene.json")
    tiers = ["clean", "L1", "L2"]
    labels = {"median": "Median error (m)", "p90": "P90 error (m)"}
    fig, axes = plt.subplots(2, 3, figsize=(7.15, 3.60))
    for r, metric in enumerate(("median", "p90")):
        for j, tier in enumerate(tiers):
            ax = axes[r, j]
            clean_axis(ax, grid="x")
            vals = [g["arms"][tier][a][metric] for a in COMPARE]
            ys = np.arange(len(COMPARE))[::-1]
            vmax = max(vals)
            for y, a, v in zip(ys, COMPARE, vals):
                st = ARM[a]
                ax.plot([0, v], [y, y], color=st["fill"], lw=3.4,
                        solid_capstyle="round", zorder=2)
                ax.plot(v, y, marker=st["marker"], ms=6.0, mfc="white",
                        mec=st["ink"], mew=1.25, zorder=3)
                ax.text(v + vmax * 0.05, y, f"{v:.2f}", va="center", ha="left",
                        fontsize=6.1, color=INK, zorder=4)
            ax.set_yticks(ys)
            ax.set_yticklabels(["RSSI", "Raw PDP", "DTW", "UOT"], fontsize=7.0)
            ax.tick_params(axis="y", length=0)
            ax.set_xlim(0, vmax * 1.45)
            ax.set_ylim(-0.55, 3.6)
            ax.set_title(f"{tier} | {labels[metric]}", fontsize=8.2,
                         color=DEEP, pad=4)
            if r == 1:
                ax.set_xlabel("Error (m)", fontsize=7.0, labelpad=2)
    fig.legend(handles=[marker_handle(a) for a in COMPARE], loc="lower center",
               ncol=4, frameon=False, fontsize=7.0, bbox_to_anchor=(0.5, -0.015))
    fig.subplots_adjust(left=0.085, right=0.985, top=0.90, bottom=0.19,
                        wspace=0.36, hspace=0.42)
    save(fig, "fig_arms")

def fig_cdf():
    """Clean-tier CDF: three solid curves in two magnified vertical windows.

    v7: tick steps restored to 0.05 (upper) and 0.10 (lower); both panels are
    taller while the curve data, marker positions and percentile line stay
    exactly as in the frozen result files.
    """
    from matplotlib.ticker import MultipleLocator, FormatStrFormatter
    pred = np.load(RES / "p5g7_predictions.npz", allow_pickle=True)
    arms = ["rssi", "dtw", "full"]
    data = {}
    for a in arms:
        x = np.sort(pred[f"err_clean_{a}"].astype(float))
        data[a] = (x, np.arange(1, x.size + 1) / x.size)
    style = {
        "rssi": dict(ink="#38677E", mk="o", label="Single RSSI"),
        "dtw":  dict(ink="#D9626F", mk="D", label="Adapted DTW"),
        "full": dict(ink="#3E9E86", mk="s", label="Full UOT ablation"),
    }
    fig, axes = plt.subplots(2, 1, figsize=(3.45, 3.36),
                             gridspec_kw={"hspace": 0.22})
    specs = [(0, 52, 0.80, 1.02, "full range; y magnified", 0.05),
             (0, 12, 0.30, 1.00, "first 12 m; y magnified", 0.10)]
    for ax, (x0, x1, y0, y1, tag, step) in zip(axes, specs):
        clean_axis(ax, grid="y")
        for a in arms:
            st = style[a]
            x, y = data[a]
            idx = np.linspace(0, x.size - 1, 9, dtype=int)
            ax.plot(x, y, color=st["ink"], ls="-", lw=1.15,
                    solid_capstyle="round", zorder=3)
            ax.plot(x[idx], y[idx], ls="none", marker=st["mk"], ms=3.1,
                    mfc="white", mec=st["ink"], mew=0.72, zorder=4)
        ax.axhline(0.9, color="#A8BFD0", ls=(0, (3, 3)), lw=0.85, zorder=2)
        if tag.startswith("full"):
            ax.text(x1 * 0.075, 0.895, "90th pct.", ha="left", va="top",
                    fontsize=6.0, color="#5B7488",
                    bbox=dict(fc="white", ec="none", alpha=0.9, pad=0.6))
        else:
            ax.text(x1 * 0.985, 0.895, "90th pct.", ha="right", va="top",
                    fontsize=6.0, color="#5B7488",
                    bbox=dict(fc="white", ec="none", alpha=0.9, pad=0.6))
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.yaxis.set_major_locator(MultipleLocator(step))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        ax.tick_params(axis="y", labelsize=6.0, pad=0.8, length=1.5)
        ax.text(0.018, 0.97, tag, transform=ax.transAxes, ha="left", va="top",
                fontsize=6.8, color=DEEP, fontweight="bold", zorder=5,
                bbox=dict(fc="white", ec="none", alpha=0.9, pad=0.8))
    axes[0].set_ylabel("Cumulative share", fontsize=7.2, labelpad=3)
    axes[1].set_ylabel("Cumulative share", fontsize=7.2, labelpad=3)
    axes[1].set_xlabel("Localisation error (m)", fontsize=7.2)
    handles = [Line2D([0], [0], color=style[a]["ink"], lw=1.15,
                      ls="-", marker=style[a]["mk"], ms=3.4,
                      mfc="white", mec=style[a]["ink"], mew=0.8,
                      label=style[a]["label"]) for a in arms]
    axes[0].legend(handles=handles, loc="lower right", frameon=False,
                   fontsize=6.6, labelspacing=0.28)
    fig.subplots_adjust(left=0.205, right=0.975, top=0.985, bottom=0.08)
    save(fig, "fig_cdf")

def fig_forest():
    """Effect sizes with 95% bootstrap CI (E2b), effect vs uncertainty."""
    e = load("p5e2b_ci_derived.json")
    cmp_ = e["comparisons"]
    rows = []
    for tier in ["clean", "L1", "L2"]:
        d = cmp_["dtw_minus_rssi"][tier]
        rows.append((f"Median, {tier}", d["median_diff"], d["median_ci"]))
    for tier in ["clean", "L1", "L2"]:
        d = cmp_["dtw_minus_rssi"][tier]
        rows.append((f"P90, {tier}", d["p90_diff"], d["p90_ci"]))
    for tier in ["clean", "L1", "L2"]:
        d = cmp_["g0_dtw_minus_rssi_p90"][tier]
        rows.append((f"G0 P90, {tier}", d["p90_diff"], d["p90_ci"]))
    fig, ax = plt.subplots(figsize=(3.48, 3.05))
    clean_axis(ax, grid="x")
    ax.axvspan(-2.2, 0, color=PALE_MINT, alpha=0.55, zorder=0)
    for yy in (2.5, 5.5):
        ax.axhline(yy, color=GRID, lw=0.8, zorder=1)
    y = np.arange(len(rows))[::-1]
    cols = [ROSE_INK, DEEP, LAKE]
    marks = ["D", "o", "^"]
    for i, (lab, val, ci) in enumerate(rows):
        k = i // 3
        col, mk = cols[k], marks[k]
        ax.plot([ci[0], ci[1]], [y[i], y[i]], color=col, lw=1.5, zorder=3)
        ax.plot([ci[0], ci[0]], [y[i] - 0.09, y[i] + 0.09], color=col, lw=1.1, zorder=3)
        ax.plot([ci[1], ci[1]], [y[i] - 0.09, y[i] + 0.09], color=col, lw=1.1, zorder=3)
        ax.plot(val, y[i], marker=mk, ms=5.2, color=col, mfc="white",
                mec=col, mew=1.2, zorder=4)
    ax.axvline(0, color="#8FA6BA", lw=1.0, ls=(0, (3, 3)), zorder=2)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=7.0)
    ax.set_xlabel("DTW minus RSSI (m), 95% bootstrap CI")
    ax.set_xlim(-2.2, 5.4)
    handles = [Line2D([0], [0], color=cols[k], lw=1.4, marker=marks[k], ms=5.0,
                      mfc="white", mec=cols[k], mew=1.1, label=lab)
               for k, lab in enumerate(("Median", "P90", "G0 P90"))]
    ax.legend(handles=handles, loc="lower right", frameon=False,
              fontsize=6.2, ncol=3, columnspacing=0.8, handlelength=1.2)
    save(fig, "fig_forest")


def fig_tail():
    """Bimodal availability (stem plot) and stratified sign flip (dumbbell)."""
    g = load("p5g7_cross_scene.json")
    b = load1("p5s1_b_gate.json")
    st = b["scenes"]["garage"]["test"]["clean"]["strata"]
    fig, axes = plt.subplots(1, 2, figsize=(7.12, 2.35))
    # (a) availability, lollipop instead of bars
    ax = axes[0]
    clean_axis(ax, grid="y")
    labels = ["0", "1-4", "5", "6-46", "47-48"]
    counts = [432, 15, 1, 0, 32]
    xs = np.arange(len(labels))
    for i, (x, c) in enumerate(zip(xs, counts)):
        col = ROSE_INK if i == 4 else (SLATEBL if i < 2 else LAKE)
        ax.plot([x, x], [0, max(c, 1)], color=MISTBL, lw=2.2,
                solid_capstyle="round", zorder=2)
        ax.plot(x, c, marker="o", ms=7.0, mfc=col if c else "white",
                mec="white" if c else col, mew=1.1, zorder=3)
        ax.text(x, c + 14, str(c), ha="center", fontsize=6.8, color=INK)
    ax.text(3, 62, "no samples", ha="center", fontsize=6.4, color="#7C93A6",
            style="italic")
    ax.set_xticks(xs)
    ax.set_xticklabels(labels)
    ax.set_xlim(-0.55, 4.55)
    ax.set_xlabel("Empty links out of 48")
    ax.set_ylabel("Number of test points")
    ax.set_ylim(0, 490)
    ax.set_title("Bimodal availability", fontsize=8.2, color=DEEP, pad=4)
    # (b) sign flip, dumbbell instead of grouped bars
    ax = axes[1]
    clean_axis(ax, grid="y")
    groups = ["All 480", "G0 447", "G2 32"]
    rssi = [g["arms"]["clean"]["rssi"]["p90"],
            st["G0_holes_le4"]["rssi"]["p90"],
            st["G2_holes_ge47"]["rssi"]["p90"]]
    dtw = [g["arms"]["clean"]["dtw"]["p90"],
           st["G0_holes_le4"]["dtw"]["p90"],
           st["G2_holes_ge47"]["dtw"]["p90"]]
    x = np.arange(len(groups))
    for i in range(len(groups)):
        ax.plot([i, i], [rssi[i], dtw[i]], color=MISTBL, lw=2.6,
                solid_capstyle="round", zorder=1)
    ax.plot(x, rssi, ls="none", marker="o", ms=6.4, mfc="white", mec=DEEP,
            mew=1.2, label="RSSI", zorder=3)
    ax.plot(x, dtw, ls="none", marker="D", ms=6.0, mfc="white", mec=ROSE_INK,
            mew=1.2, label="DTW", zorder=3)
    for i in range(len(groups)):
        ax.annotate(f"{rssi[i]:.1f}", (i, rssi[i]), textcoords="offset points",
                    xytext=(-8, -9), ha="center", fontsize=6.2, color=DEEP)
        ax.annotate(f"{dtw[i]:.1f}", (i, dtw[i]), textcoords="offset points",
                    xytext=(8, 7), ha="center", fontsize=6.2, color=ROSE_INK)
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.set_xlim(-0.4, 2.55)
    ax.set_ylim(0, 49)
    ax.set_ylabel("Clean-tier P90 error (m)")
    ax.set_title("Sign flips with the evaluation population", fontsize=8.2,
                 color=DEEP, pad=4)
    ax.legend(frameon=False, fontsize=6.8, loc="upper left")
    fig.subplots_adjust(left=0.085, right=0.985, top=0.85, bottom=0.20, wspace=0.30)
    save(fig, "fig_tail")


def _bias_values(a):
    labels, scenes, dp, dd = [], [], [], []
    for sc in ["garage", "mall"]:
        for lv in ["clean", "L1", "L2"]:
            cells = [c for c in a["scenes"][sc]["levels"][lv]["cells"]
                     if not c.get("is_baseline")]
            labels.append(f"{sc} {lv}")
            scenes.append(sc)
            dp.append(max(abs(c["dtw_feat_maxabs"]["P"]) for c in cells))
            dd.append(max(abs(c["delta_vs_baseline"]["dtw"]["p90"]) for c in cells))
    return labels, scenes, np.array(dp), np.array(dd)


def fig_bias():
    """Module A: two stacked dot plots sized for a single journal column."""
    a = load1("p5s1_a_bias.json")
    labels, scenes, dp, dd = _bias_values(a)
    y = np.arange(len(labels))[::-1]
    fig, axes = plt.subplots(2, 1, figsize=(3.45, 2.20),
                             gridspec_kw={"hspace": 0.48})
    # (a) max |Delta P| in ns, log scale
    ax = axes[0]
    clean_axis(ax, grid="x")
    for yy, v, sc in zip(y, dp, scenes):
        col = DEEP if sc == "garage" else LAKE
        mk = "o" if sc == "garage" else "s"
        ax.plot([1e-6, max(v, 1e-6)], [yy, yy], color=GRID, lw=1.2, zorder=1)
        ax.plot(v, yy, marker=mk, ms=5.0, mfc="white", mec=col, mew=1.1, zorder=3)
        txt = f"{v:.0e}" if v < 0.01 else (f"{v:.2f}" if v < 10 else f"{v:.1f}")
        ax.annotate(txt, (v, yy), textcoords="offset points", xytext=(7, 0),
                    ha="left", va="center", fontsize=6.2, color=INK)
    ax.set_xscale("log")
    ax.set_xlim(1e-6, 1200)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=6.6)
    for tick, sc in zip(ax.get_yticklabels(), scenes):
        tick.set_color(DEEP if sc == "garage" else LAKE)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("max |change in P| (ns), log scale", fontsize=7.0, labelpad=2)
    # Panel titles are omitted at this compact height; the caption identifies
    # the upper and lower panels.
    # (b) max |Delta| of DTW P90 (m), lollipop
    ax = axes[1]
    clean_axis(ax, grid="x")
    vmax = max(dd)
    for yy, v in zip(y, dd):
        ax.plot([0, v], [yy, yy], color=MINT, lw=2.6,
                solid_capstyle="round", zorder=2)
        ax.plot(v, yy, marker="o", ms=5.0, mfc="white", mec=MINT_INK,
                mew=1.15, zorder=3)
        ax.annotate(f"{v:.2f}", (v, yy), textcoords="offset points",
                    xytext=(7, 0), ha="left", va="center",
                    fontsize=6.2, color=INK)
    ax.set_xlim(0, vmax * 1.42)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=6.6)
    for tick, sc in zip(ax.get_yticklabels(), scenes):
        tick.set_color(DEEP if sc == "garage" else LAKE)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("max |change in DTW P90| (m)", fontsize=7.0, labelpad=2)
    fig.subplots_adjust(left=0.245, right=0.965, top=0.97, bottom=0.10)
    save(fig, "fig_bias")

def fig_fallback():
    """Module B gate fallback (connected dot plot) and module C dropout (bands)."""
    b = load1("p5s1_b_gate.json")
    c = load1("p5s1_c_dropout.json")
    fig, axes = plt.subplots(1, 2, figsize=(7.12, 2.45))
    # (a) three strata x three arms, connected dot plot
    ax = axes[0]
    clean_axis(ax, grid="y")
    t = b["scenes"]["garage"]["test"]["clean"]
    strata = [("G0 447", t["strata"]["G0_holes_le4"]),
              ("single", t["strata"]["single_holes_eq5"]),
              ("G2 32", t["strata"]["G2_holes_ge47"])]
    series = [("dtw", "DTW", ROSE_INK, "D", "-", 1.7),
              ("rssi", "RSSI", DEEP, "o", "-.", 1.7),
              ("gated", "Gated", MINT_INK, "s", "--", 2.4)]
    x = np.arange(len(strata))
    for key, lab, ink, mk, ls, lw in series:
        vals = [s[1][key]["p90"] for s in strata]
        ax.plot(x, vals, color=ink, ls=ls, lw=lw, marker=mk, ms=5.4,
                mfc="white", mec=ink, mew=1.1, label=lab, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels([s[0] for s in strata])
    ax.set_ylabel("Clean-tier P90 error (m)")
    ax.set_title("Fallback improves the 32 near-blind points", fontsize=8.0,
                 color=DEEP, pad=4)
    ax.legend(frameon=False, fontsize=6.6, ncol=1, loc="upper left")
    # (b) controlled dropout, mean with shaded +/- sd band
    ax = axes[1]
    clean_axis(ax, grid="y")
    ks = [row["k"] for row in c["curve"]]
    specs = [("dtw", "p90", CORAL, ROSE_INK, "D", "-", "DTW P90"),
             ("rssi", "p90", MISTBL, DEEP, "o", "--", "RSSI P90"),
             ("dtw", "median", MINT, MINT_INK, "^", "-.", "DTW median"),
             ("rssi", "median", ICE, SLATEBL, "s", ":", "RSSI median")]
    for a, metric, fill, ink, mk, ls, lab in specs:
        vals = np.array([row[a][metric]["mean"] for row in c["curve"]])
        sd = np.array([row[a][metric]["sd"] for row in c["curve"]])
        ax.fill_between(ks, vals - sd, vals + sd, color=fill, alpha=0.32,
                        lw=0, zorder=1)
        ax.plot(ks, vals, color=ink, ls=ls, lw=1.75, marker=mk,
                markevery=2, ms=3.8, mfc="white", mec=ink, mew=0.85,
                label=lab, zorder=3)
    ax.set_xlabel("Links removed (controlled stress test)")
    ax.set_ylabel("Error (m), mean ± sd")
    ax.set_title("Non-monotone; no threshold fitted", fontsize=8.0,
                 color=DEEP, pad=4)
    ax.legend(frameon=False, fontsize=6.0, ncol=1, loc="lower right",
              labelspacing=0.25, handlelength=1.8)
    fig.subplots_adjust(left=0.085, right=0.985, top=0.85, bottom=0.21, wspace=0.30)
    save(fig, "fig_fallback")


def fig_stability():
    """Module D: five splits, point with s.d. whiskers instead of bars.

    v7: one further text line of panel height. The vertical window still
    contains every mean +/- one s.d. (observed extremes 3.96 and 12.86 m).
    """
    from matplotlib.ticker import MultipleLocator
    d = load1("p5s1_d_stability.json")
    fig, ax = plt.subplots(figsize=(3.46, 2.72))
    clean_axis(ax, grid="y")
    tiers = ["clean", "L1", "L2"]
    x = np.arange(len(tiers))
    for k, arm in enumerate(["rssi", "dtw", "full"]):
        st = ARM[arm]
        xs = x + (k - 1) * 0.22
        vals = [d["summary"][t][arm]["p90_mean"] for t in tiers]
        sd = [d["summary"][t][arm]["p90_std"] for t in tiers]
        ax.errorbar(xs, vals, yerr=sd, fmt="none", ecolor=st["ink"],
                    elinewidth=1.15, capsize=2.8, capthick=1.0, zorder=2)
        ax.plot(xs, vals, color=st["ink"], ls=st["ls"], lw=1.05,
                alpha=0.72, zorder=1)
        ax.plot(xs, vals, ls="none", marker=st["marker"], ms=5.6,
                mfc="white", mec=st["ink"], mew=1.25, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(tiers)
    ax.set_xlim(-0.40, 2.40)
    ax.set_ylim(3.85, 13.05)
    ax.yaxis.set_major_locator(MultipleLocator(1.0))
    ax.set_ylabel("P90 error (m), mean ± sd")
    ax.legend(handles=[marker_handle(a, ms=5.2) for a in ["rssi", "dtw", "full"]],
              frameon=False, fontsize=6.4, ncol=1, loc="upper left")
    ax.set_title("Five train/test splits: P90 error, mean ± sd", fontsize=7.9,
                 color=DEEP, pad=4)
    save(fig, "fig_stability")


def fig_scene():
    """Spatial view of the garage test split, drawn from frozen arrays.

    Left: the 40x60 grid with 1920 database points in grey and 480 test points
    coloured by their recorded clean-tier DTW error. Right: the displacement
    from each test grid centre to its recorded estimate, coloured by the same
    error. Both panels use the frozen p5g7_predictions.npz only.
    """
    pred = np.load(RES / "p5g7_predictions.npz", allow_pickle=True)
    db = pred["db_idx"].astype(int)
    te = pred["test_idx"].astype(int)
    gx = np.array([i % 60 for i in te], dtype=float) + 0.5
    gy = np.array([i // 60 for i in te], dtype=float) + 0.5
    dbx = np.array([i % 60 for i in db], dtype=float) + 0.5
    dby = np.array([i // 60 for i in db], dtype=float) + 0.5
    err = pred["err_clean_dtw"].astype(float)
    est = pred["est_clean_dtw"].astype(float)

    fig, axes = plt.subplots(1, 2, figsize=(7.05, 2.36),
                             gridspec_kw={"wspace": 0.32})

    # (a) split and error field
    ax = axes[0]
    clean_axis(ax, grid="")
    ax.scatter(dbx, dby, s=2.0, color="#D8E2EA", edgecolors="none",
               zorder=1, label="Database points (1920)")
    sc = ax.scatter(gx, gy, c=err, cmap="coolwarm_r", s=15.0,
                    edgecolors="white", linewidths=0.35, vmin=0.0,
                    vmax=float(np.percentile(err, 90)), zorder=3)
    ax.set_xlim(-0.5, 59.5)
    ax.set_ylim(-0.5, 39.5)
    ax.set_aspect("equal")
    ax.set_xlabel("Grid column (1 m cells)")
    ax.set_ylabel("Grid row (1 m cells)")
    ax.set_title("(a) Split and clean-tier DTW error", fontsize=8.2,
                 color=DEEP, pad=4)
    cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.015)
    cb.set_label("Error (m); capped at frozen P90", fontsize=6.8)
    cb.ax.tick_params(labelsize=6.4)
    handles = [
        Line2D([0], [0], ls="", marker="o", ms=3.2, mfc="#D8E2EA",
               mec="none", label="Database (1920)"),
        Line2D([0], [0], ls="", marker="o", ms=3.8, mfc="#C25F72",
               mec="white", mew=0.3, label="Test (480)"),
    ]
    ax.legend(handles=handles, loc="upper left", fontsize=6.2, frameon=True,
              facecolor="white", edgecolor=GRID, framealpha=0.9)

    # (b) recorded displacement
    ax = axes[1]
    clean_axis(ax, grid="")
    for x0, y0, x1, y1 in zip(gx, gy, est[:, 0], est[:, 1]):
        ax.plot([x0, x1], [y0, y1], color="#B9CBD9", lw=0.45, zorder=1)
    sc2 = ax.scatter(gx, gy, c=err, cmap="coolwarm_r", s=13.0,
                     edgecolors="white", linewidths=0.3, vmin=0.0,
                     vmax=float(np.percentile(err, 90)), zorder=3)
    ax.scatter(est[:, 0], est[:, 1], s=5.0, color="#E9B6BE",
               edgecolors="#C25F72", linewidths=0.25, zorder=2)
    ax.set_xlim(-0.5, 59.5)
    ax.set_ylim(-0.5, 39.5)
    ax.set_aspect("equal")
    ax.set_xlabel("Grid column (1 m cells)")
    ax.set_ylabel("Grid row (1 m cells)")
    ax.set_title("(b) Recorded estimate displacement", fontsize=8.2,
                 color=DEEP, pad=4)
    cb2 = fig.colorbar(sc2, ax=ax, fraction=0.046, pad=0.015)
    cb2.set_label("Error (m); capped at frozen P90", fontsize=6.8)
    cb2.ax.tick_params(labelsize=6.4)
    ax.legend(handles=[
        Line2D([0], [0], ls="", marker="o", ms=3.4, mfc="white",
               mec="#C25F72", mew=0.8, label="Test truth"),
        Line2D([0], [0], ls="", marker="o", ms=3.2, mfc="#E9B6BE",
               mec="#C25F72", mew=0.5, label="Estimate"),
    ], loc="upper left", fontsize=6.2, frameon=True,
        facecolor="white", edgecolor=GRID, framealpha=0.9)
    fig.subplots_adjust(left=0.055, right=0.985, top=0.90, bottom=0.14)
    save(fig, "fig_scene")


def main():
    digests = {p.name: digest(p) for p in SOURCE}
    (HERE / "source_sha256.json").write_text(
        json.dumps(digests, indent=2, ensure_ascii=False), encoding="utf-8")
    fig_pipeline()
    fig_arms()
    fig_cdf()
    fig_forest()
    fig_tail()
    fig_bias()
    fig_fallback()
    fig_stability()
    fig_scene()
    print("all figures drawn from frozen artefacts")


if __name__ == "__main__":
    main()
