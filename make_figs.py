#!/usr/bin/env python
"""Result figures + CSV tables for the acceptance README (academic style).

Figure numbering follows README.md:

  fig01  PP2 architecture            (SVG, make_arch.py - not produced here)
  fig02  PP2 throughput, 12 tests    (Qwen3-8B, 1x4090 | 1x3090)
  fig03  PP2 overload SLO run        (250 Mbps)
  fig04  PP2 bubble rate             (per band, stage, split)
  fig05  PP2 ablation                (12 tests + SLO, per configuration)
  fig06  PP2 quantisation accuracy   (Qwen3-8B, public benchmarks)
  fig07  A3B 40 paired cells         (PP2xTP2, vs native V1 / V2)
  fig08  A3B speedup vs bandwidth
  fig09  A3B decode throughput
  fig10  A3B prefill / mix makespan
  fig11  A3B overload SLO run
  fig12  A3B cross-machine bytes per token
  fig13  A3B bubble rate
  fig14  Qwen3-32B 40 paired cells
  fig15  PP4 and PP2xTP2, 12 tests vs native

Every number comes from data (raw/, round6/ and the CSVs).

  python make_figs.py
  python make_figs.py --only pp2     # fig02-06 only
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LogNorm, TwoSlopeNorm  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FixedLocator, NullLocator  # noqa: E402

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data/raw"        # 40-cell paired runs (prefix cache on)
R6 = ROOT / "data/round6"      # 12-cell runs (prefix cache off)
DATA = ROOT / "data"
FIGS = ROOT / "figs"

BANDS40 = [100, 250, 500, 1000]
BANDS12 = [100, 250, 1000]
DEC = ["dec1", "dec4", "dec16", "dec32", "dec16in256", "dec16in4K"]
SPAN = ["pre2048", "pre4096", "pre8192", "mix"]
CELLS40 = DEC + SPAN
CELLS12 = ["dec4", "dec32", "pre8192", "mix"]
LABEL = {"dec1": "decode M=1", "dec4": "decode M=4", "dec16": "decode M=16",
         "dec32": "decode M=32", "dec16in256": "decode M=16 (256-in)",
         "dec16in4K": "decode M=16 (4K-in)", "pre2048": "prefill 48$\\times$2K",
         "pre4096": "prefill 48$\\times$4K", "pre8192": "prefill 48$\\times$8K",
         "mix": "mixed workload"}
SHORT = {"dec4": "decode\nM=4", "dec32": "decode\nM=32",
         "pre8192": "prefill\n48$\\times$8K", "mix": "mixed\nworkload"}

# ------------------------------------------------------------------ style
# Okabe-Ito colour-blind-safe palette; grey for native baselines.
C_OURS, C_OURS2 = "#0072B2", "#56B4E9"      # ours (--best), ours (light)
C_TPC = "#009E73"                           # ours + TP-C
C_NAT, C_NAT2 = "#D55E00", "#E69F00"        # native default / native V2
C_GREY = "#7F7F7F"
INK = "#1a1a1a"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5,
    "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8,
    "xtick.direction": "in", "ytick.direction": "in",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True,
    "grid.color": "#dcdcdc", "grid.linewidth": 0.5, "grid.linestyle": "-",
    "legend.frameon": False, "lines.linewidth": 1.6, "lines.markersize": 5.5,
    "figure.dpi": 100, "savefig.dpi": 300, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05, "figure.facecolor": "white",
    "axes.facecolor": "white", "hatch.linewidth": 0.6,
})


def save(fig, name):
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / f"{name}.png")
    plt.close(fig)


def panel(ax, tag, dx=-0.02, dy=1.04):
    ax.text(dx, dy, tag, transform=ax.transAxes, fontsize=11,
            fontweight="bold", va="bottom", ha="right")


def bar_label(ax, x, y, s, fs=7.5, dy=0.0, color=INK, below=False):
    ax.annotate(s, (x, y), xytext=(0, -2 - dy if below else 2 + dy),
                textcoords="offset points", ha="center",
                va="top" if below else "bottom", fontsize=fs, color=color,
                zorder=10,
                bbox=dict(boxstyle="square,pad=0.08", fc="white", ec="none",
                          alpha=0.85))


def geo(xs):
    xs = list(xs)
    return math.exp(sum(math.log(x) for x in xs) / len(xs))


def load(d: Path, tag, cell, band):
    return json.load(open(d / f"{tag}_{cell}_{band}.json"))


def val(d: Path, tag, cell, band):
    """Throughput (decode, tok/s) or makespan (prefill/mix, s)."""
    r = load(d, tag, cell, band)
    return r["out_tps_wall"] if cell.startswith("dec") else r["wall"]


def ratio(d, o, n, cell, band):
    """>1: ours better. Decode = tok/s ratio, prefill/mix = makespan ratio."""
    a, b = val(d, o, cell, band), val(d, n, cell, band)
    return a / b if cell.startswith("dec") else b / a


def geo12(o, n, band=None):
    return geo(ratio(R6, o, n, c, b) for b in ([band] if band else BANDS12)
               for c in CELLS12)


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def fmt_x(v):
    return f"{v:.2f}$\\times$"


# =====================================================================
# PP2 (main line): Qwen3-8B, 1x4090 | 1x3090
# =====================================================================
PP2_SYS = [("n8", "native_default_v2"), ("n8v1", "native_v1"),
           ("o8", "ours_best"), ("o8b", "ours_best_tpc")]


def pp2_tables():
    rows = []
    for c in CELLS12:
        for b in BANDS12:
            v = {t: val(R6, f"q8_{t}", c, b) for t, _ in PP2_SYS}
            row = {"cell": c, "band_mbps": b}
            for t, nm in PP2_SYS:
                row[f"{nm}_value"] = v[t]
            for t, nm in PP2_SYS:
                row[f"{nm}_x_vs_default"] = round(
                    v[t] / v["n8"] if c.startswith("dec") else v["n8"] / v[t],
                    3)
            rows.append(row)
    write_csv(DATA / "q8_pp2_cells.csv", rows)
    return rows


def slo_stats(path_json, path_reqs):
    j = json.load(open(path_json))
    reqs = json.load(open(path_reqs))
    ok = [r for r in reqs if r["ttft_ms"] is not None]
    itl = sorted(r["itl_p95"] for r in ok if r["itl_p95"] is not None)
    ttft = sorted(r["ttft_ms"] for r in ok)
    return {"pass": sum(1 for r in reqs if r["good"]), "n": len(reqs),
            "ttft_p50_s": j["ttft_p50_long"] / 1e3,
            "ttft_p95_s": j["ttft_p95_long"] / 1e3,
            "worst_itl_p95_ms": itl[-1] if itl else float("nan"),
            "out_tps": j["out_tps_wall"], "wall_s": j["wall"],
            "ttft_all": ttft, "itl_all": itl}


def fig02_pp2_throughput(rows):
    """12 tests, ours / native default, per band."""
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.7), sharey=True)
    w = 0.36
    for ax, c in zip(axs, CELLS12):
        for k, (key, col, lab) in enumerate(
                (("ours_best", C_OURS, "ours (--best)"),
                 ("ours_best_tpc", C_TPC, "ours (--best-tpc)"))):
            ys = [[r for r in rows if r["cell"] == c and r["band_mbps"] == b][0]
                  [f"{key}_x_vs_default"] for b in BANDS12]
            xs = [i + (k - 0.5) * (w + 0.02) for i in range(3)]
            ax.bar(xs, [y - 1 for y in ys], w, bottom=1.0, color=col,
                   label=lab, zorder=3, edgecolor="white", linewidth=0.4)
            for x, y in zip(xs, ys):
                bar_label(ax, x, y, f"{y:.2f}", 6.3 if k else 7,
                          color=C_TPC if k else INK, below=y < 1,
                          dy=0 if k == 0 else 0)
        ax.axhline(1.0, color=INK, lw=0.9, zorder=4)
        ax.set_yscale("log")
        ax.set_ylim(0.55, 11)
        ax.yaxis.set_major_locator(FixedLocator([0.5, 1, 2, 4, 8]))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_yticklabels(["0.5", "1", "2", "4", "8"])
        ax.set_xticks(range(3), [str(b) for b in BANDS12])
        ax.set_title(SHORT[c].replace("\n", " "), fontsize=9)
        ax.grid(axis="x", visible=False)
        ax.set_xlabel("bandwidth (Mbps)")
    axs[0].set_ylabel("speedup over native default (log)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.07))
    fig.text(0.5, -0.03, "bars start at 1.0 (= native default, V2 runner); "
             "above 1 = ours faster, below 1 = ours slower",
             ha="center", fontsize=7.5, color=C_GREY)
    for a, t in zip(axs, "abcd"):
        panel(a, f"({t})", dx=0.0, dy=1.0)
    fig.tight_layout(w_pad=0.6)
    save(fig, "fig02_pp2_throughput")


def fig03_pp2_slo():
    sysd = [("q8_n8", "native\n(V2)", C_NAT),
            ("q8_n8v1", "native\nV1", C_NAT2),
            ("q8_o8", "ours\nbest", C_OURS),
            ("q8_o8b", "ours\nbest-\ntpc", C_TPC)]
    st = {k: slo_stats(R6 / f"{k}_satlong05_250.json",
                       R6 / f"{k}_satlong05_250.reqs.json") for k, _, _ in sysd}
    rows = [{"system": k.replace("q8_", ""), **{m: round(v[m], 2) for m in
             ("pass", "n", "ttft_p50_s", "ttft_p95_s", "worst_itl_p95_ms",
              "out_tps", "wall_s")}} for k, v in st.items()]
    write_csv(DATA / "q8_pp2_slo_250.csv", rows)

    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.5))
    metrics = [("requests meeting\nall SLOs (of 155)", "pass", None),
               ("TTFT median (s)", "ttft_p50_s", (0.5, 1500)),
               ("worst ITL p95\nover requests (ms)", "worst_itl_p95_ms",
                (60, 12000)),
               ("output throughput\n(tok/s)", "out_tps", None)]
    for ax, (t, key, lim) in zip(axs, metrics):
        for i, (k, lab, col) in enumerate(sysd):
            v = st[k][key]
            ax.bar(i, max(v, 1e-9), 0.7, color=col, zorder=3)
            s = (f"{int(v)}" if key == "pass" else
                 f"{v:.1f}" if key in ("out_tps",) or v < 10 else f"{v:.0f}")
            bar_label(ax, i, max(v, 1e-9), s, 7.5)
        if lim:
            ax.set_yscale("log")
            ax.set_ylim(*lim)
        else:
            ax.set_ylim(0, max(st[k][key] for k, _, _ in sysd) * 1.18)
        ax.set_xticks(range(4), [lab for _, lab, _ in sysd], fontsize=7)
        ax.tick_params(axis="x", length=0)
        ax.grid(axis="x", visible=False)
        ax.set_title(t, fontsize=8.5)
    axs[2].axhline(200, color=INK, lw=0.8, ls="--", zorder=1)
    axs[1].axhline(12, color=INK, lw=0.8, ls="--", zorder=1)
    for ax_, lim_ in ((axs[2], "SLO limit: 200 ms"), (axs[1], "SLO limit: 12 s")):
        ax_.plot([], [], color=INK, lw=0.8, ls="--", label=lim_)
        ax_.legend(loc="upper right", fontsize=6.8, handlelength=1.6,
                   borderaxespad=0.2)
    for a, t in zip(axs, "abcd"):
        panel(a, f"({t})", dx=0.0, dy=1.18)
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig03_pp2_slo")


def fig04_pp2_bubble():
    f = DATA / "q8_pp2_bubble.csv"
    rows = list(csv.DictReader(open(f)))

    def get(sysn, part, band, st):
        return float([r for r in rows if r["system"] == sysn and
                      r["partition"] == part and int(r["band"]) == band and
                      r["stage"] == st][0]["bubble"])
    series = [("native_default_v2", "20,16", C_NAT, "native default (V2)", ""),
              ("native_v1", "20,16", C_NAT2, "native, V1 forced", ""),
              ("ours", "20,16", C_OURS2, "ours, split 20/16", ""),
              ("ours", "24,12", C_OURS, "ours, split 24/12", "")]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    w = 0.26
    for ax, st, gpu in zip(axs, "AB", ("A: RTX 4090", "B: RTX 3090")):
        for k, (sysn, part, col, lab, _) in enumerate(series):
            xs = [i + (k - 1.5) * (w + 0.01) for i in range(3)]
            ys = [get(sysn, part, b, st) for b in BANDS12]
            ax.bar(xs, ys, w, color=col, label=lab, zorder=3)
            for x, y in zip(xs, ys):
                bar_label(ax, x, y, f"{y:.0f}", 6.8)
        for i, b in enumerate(BANDS12):
            half = get("native_default_v2", "20,16", b, st) / 2
            ax.plot([i - 0.42, i + 0.42], [half] * 2, color=INK, lw=0.8,
                    ls=(0, (2, 2)), zorder=5,
                    label="half of native default" if i == 0 else None)
        ax.set_xticks(range(3), [str(b) for b in BANDS12])
        ax.set_xlabel("bandwidth (Mbps)")
        ax.set_ylim(0, 112)
        ax.grid(axis="x", visible=False)
        ax.set_title(f"stage {gpu}", fontsize=9)
    axs[0].set_ylabel("bubble rate (%)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.06),
               columnspacing=1.2, handlelength=1.6)
    for a, t in zip(axs, "ab"):
        panel(a, f"({t})", dx=0.0, dy=1.0)
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig04_pp2_bubble")


# =====================================================================
# PP2xTP2 / A3B
# =====================================================================
def cells40(o, n):
    return [[ratio(RAW, o, n, c, b) for b in BANDS40] for c in CELLS40]


def write40(o, n, name):
    rows = []
    for c in CELLS40:
        for b in BANDS40:
            a, z = load(RAW, o, c, b), load(RAW, n, c, b)
            rows.append({"cell": c, "band_mbps": b,
                         "ours_out_tps": a["out_tps_wall"],
                         "native_out_tps": z["out_tps_wall"],
                         "ours_wall_s": a["wall"], "native_wall_s": z["wall"],
                         "speedup": round(ratio(RAW, o, n, c, b), 3)})
    write_csv(DATA / f"{name}_cells.csv", rows)
    return cells40(o, n)


def heat(ax, mat, title, vmax=10.0):
    arr = [[v for v in r] for r in mat]
    m = vmax
    im = ax.imshow(arr, cmap="RdBu", norm=TwoSlopeNorm(1.0, 0.45, m),
                   aspect="auto")
    for i, r in enumerate(arr):
        for j, v in enumerate(r):
            dark = v > 6.0 or v < 0.62
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if dark else INK,
                    fontweight="bold" if v >= 1.5 else "normal")
    ax.set_xticks(range(4), [str(b) for b in BANDS40])
    ax.set_yticks(range(len(CELLS40)), [LABEL[c] for c in CELLS40])
    ax.set_xlabel("bandwidth (Mbps)")
    ax.grid(False)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    for k in range(len(CELLS40) + 1):
        ax.axhline(k - 0.5, color="white", lw=1.2)
    for k in range(5):
        ax.axvline(k - 0.5, color="white", lw=1.2)
    ax.axhline(5.5, color=INK, lw=1.0)       # decode | prefill+mix
    ax.set_title(title, fontsize=9)
    return im, m


def colorbar(fig, im, m, ax_list):  # m = vmax of the norm
    cb = fig.colorbar(im, ax=ax_list, fraction=0.03, pad=0.02)
    ticks = [t for t in (0.5, 1, 2, 3, 4, 6, 8, 10) if t <= m]
    cb.set_ticks(ticks)
    cb.ax.set_yticklabels([f"{t:g}" for t in ticks])
    cb.set_label("speedup (ours / native, >1 = ours faster)")
    cb.outline.set_visible(False)


def fig07_a3b_cells(m1, m2):
    fig, axs = plt.subplots(1, 2, figsize=(7.4, 3.5), sharey=True)
    im, m = heat(axs[0], m1, "vs native default (V1 runner)")
    heat(axs[1], m2, "vs native V2 runner")
    axs[1].tick_params(labelleft=False)
    g1 = geo(v for r in m1 for v in r)
    g2 = geo(v for r in m2 for v in r)
    axs[0].text(0.5, -0.20, f"geometric mean over 40 cells: {g1:.2f}$\\times$",
                transform=axs[0].transAxes, ha="center", fontsize=8.5)
    axs[1].text(0.5, -0.20, f"geometric mean over 40 cells: {g2:.2f}$\\times$",
                transform=axs[1].transAxes, ha="center", fontsize=8.5)
    for a, t in zip(axs, "ab"):
        panel(a, f"({t})", dx=0.0, dy=1.06)
    colorbar(fig, im, m, list(axs))
    save(fig, "fig07_a3b_cells")


def fig08_a3b_trend(m1, m2):
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True)
    for ax, mat, title in ((axs[0], m1, "vs native default (V1)"),
                           (axs[1], m2, "vs native V2")):
        series = {"decode (6 tests)": [geo(mat[i][j] for i in range(6))
                                       for j in range(4)],
                  "prefill (3 tests)": [geo(mat[i][j] for i in range(6, 9))
                                        for j in range(4)],
                  "mixed workload": [mat[9][j] for j in range(4)],
                  "all 10 tests": [geo(mat[i][j] for i in range(10))
                                   for j in range(4)]}
        sty = {"decode (6 tests)": (C_OURS, "o", "-"),
               "prefill (3 tests)": (C_NAT, "s", "-"),
               "mixed workload": (C_TPC, "^", "-"),
               "all 10 tests": (INK, "D", "--")}
        for k, ys in series.items():
            col, mk, ls = sty[k]
            ax.plot(BANDS40, ys, color=col, marker=mk, ls=ls, label=k,
                    mfc="white" if k == "all 10 tests" else col)
        ax.axhline(1.0, color=C_GREY, lw=0.9, ls=":")
        ax.set_xscale("log")
        ax.set_xticks(BANDS40, [str(b) for b in BANDS40])
        ax.minorticks_off()
        ax.set_xlim(75, 1300)
        ax.set_xlabel("bandwidth (Mbps)")
        ax.set_title(title, fontsize=9)
    axs[0].set_ylabel("speedup (geometric mean)")
    axs[0].legend(loc="upper right", fontsize=7.5)
    for a, t in zip(axs, "ab"):
        panel(a, f"({t})", dx=0.0, dy=1.0)
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig08_a3b_trend")


def fig09_a3b_decode(o, n, n2):
    fig, axs = plt.subplots(1, 4, figsize=(7.4, 2.6), sharey=True)
    ms = [1, 4, 16, 32]
    for ax, b in zip(axs, BANDS40):
        for tag, col, lab, mk in ((o, C_OURS, "ours (--best)", "o"),
                                  (n2, C_NAT2, "native V2", "s"),
                                  (n, C_NAT, "native default (V1)", "^")):
            ys = [load(RAW, tag, f"dec{m}", b)["out_tps_wall"] for m in ms]
            ax.plot(ms, ys, color=col, marker=mk, label=lab)
        ax.set_xscale("log", base=2)
        ax.set_xticks(ms, [str(m) for m in ms])
        ax.minorticks_off()
        ax.set_xlabel("concurrent requests $M$")
        ax.set_title(f"{b} Mbps", fontsize=9)
    axs[0].set_ylabel("output throughput (tok/s)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.08))
    for a, t in zip(axs, "abcd"):
        panel(a, f"({t})", dx=0.0, dy=1.0)
    fig.tight_layout(w_pad=0.5)
    save(fig, "fig09_a3b_decode")


def fig10_a3b_makespan(o, n, n2):
    fig, axs = plt.subplots(1, 4, figsize=(7.4, 2.7))
    xs = ["pre2048", "pre4096", "pre8192", "mix"]
    xl = ["48$\\times$2K", "48$\\times$4K", "48$\\times$8K", "mixed"]
    w = 0.27
    for ax, b in zip(axs, BANDS40):
        ys = {t: [load(RAW, t, c, b)["wall"] for c in xs] for t in (o, n2, n)}
        for k, (t, col, lab) in enumerate(((o, C_OURS, "ours (--best)"),
                                           (n2, C_NAT2, "native V2"),
                                           (n, C_NAT, "native default (V1)"))):
            ax.bar([i + (k - 1) * (w + 0.01) for i in range(4)], ys[t], w,
                   color=col, label=lab, zorder=3)
        for i in range(4):
            bar_label(ax, i, max(ys[n][i], ys[n2][i]),
                      f"{ys[n][i] / ys[o][i]:.1f}$\\times$", 7, color=C_OURS)
        ax.set_xticks(range(4), xl, fontsize=7)
        ax.tick_params(axis="x", length=0)
        ax.grid(axis="x", visible=False)
        ax.set_title(f"{b} Mbps", fontsize=9)
        ax.set_ylim(0, max(ys[n]) * 1.18)
    axs[0].set_ylabel("completion time (s, lower is better)")
    fig.text(0.5, -0.04, "labels: native default (V1) time / ours time",
             ha="center", fontsize=7.5, color=C_GREY)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.08))
    for a, t in zip(axs, "abcd"):
        panel(a, f"({t})", dx=0.0, dy=1.0)
    fig.tight_layout(w_pad=0.6)
    save(fig, "fig10_a3b_makespan")


def fig11_a3b_slo(o, n, n2):
    sysd = [(n, "native\n(V1)", C_NAT), (n2, "native\nV2", C_NAT2),
            (o, "ours\nbest", C_OURS)]
    st = {t: slo_stats(RAW / f"{t}_satlong05_250.json",
                       RAW / f"{t}_satlong05_250.reqs.json") for t, _, _ in sysd}
    rows = [{"metric": m, "ours": round(st[o][m], 2), "native": round(st[n][m], 2),
             "native_v2": round(st[n2][m], 2)}
            for m in ("pass", "n", "ttft_p50_s", "ttft_p95_s",
                      "worst_itl_p95_ms", "out_tps", "wall_s")]
    write_csv(DATA / "a3b_slo_satlong05_250.csv", rows)
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.5))
    metrics = [("requests meeting\nall SLOs (of 155)", "pass", None),
               ("TTFT median (s)", "ttft_p50_s", (0.5, 1500)),
               ("worst ITL p95\nover requests (ms)", "worst_itl_p95_ms",
                (60, 12000)),
               ("output throughput\n(tok/s)", "out_tps", None)]
    for ax, (t, key, lim) in zip(axs, metrics):
        for i, (k, lab, col) in enumerate(sysd):
            v = st[k][key]
            ax.bar(i, max(v, 1e-9), 0.7, color=col, zorder=3)
            s = (f"{int(v)}" if key == "pass" else
                 f"{v:.1f}" if key in ("out_tps",) or v < 10 else f"{v:.0f}")
            bar_label(ax, i, max(v, 1e-9), s, 7.5)
        if lim:
            ax.set_yscale("log")
            ax.set_ylim(*lim)
        else:
            ax.set_ylim(0, max(st[k][key] for k, _, _ in sysd) * 1.18)
        ax.set_xticks(range(3), [lab for _, lab, _ in sysd], fontsize=7)
        ax.tick_params(axis="x", length=0)
        ax.grid(axis="x", visible=False)
        ax.set_title(t, fontsize=8.5)
    axs[2].axhline(200, color=INK, lw=0.8, ls="--", zorder=1)
    axs[1].axhline(12, color=INK, lw=0.8, ls="--", zorder=1)
    for ax_, lim_ in ((axs[2], "SLO limit: 200 ms"), (axs[1], "SLO limit: 12 s")):
        ax_.plot([], [], color=INK, lw=0.8, ls="--", label=lim_)
        ax_.legend(loc="upper right", fontsize=6.8, handlelength=1.6,
                   borderaxespad=0.2)
    for a, t in zip(axs, "abcd"):
        panel(a, f"({t})", dx=0.0, dy=1.18)
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig11_a3b_slo")


def fig12_a3b_wan(o, n):
    def wan(tag):
        out = {}
        for line in open(RAW / f"{tag}_wan.jsonl"):
            d = json.loads(line)
            toks = sum(load(RAW, tag, c, d["band"])["in_tok"] +
                       load(RAW, tag, c, d["band"]).get("out_tok", 0)
                       for c in CELLS40)
            out[d["band"]] = d["tc_bytes"] / toks
        return out
    wo, wn = wan(o), wan(n)
    write_csv(DATA / "a3b_wan_bytes.csv",
              [{"band_mbps": b, "ours_B_per_tok": round(wo[b], 1),
                "native_B_per_tok": round(wn[b], 1),
                "ratio": round(wo[b] / wn[b], 3)} for b in BANDS40])
    fig, ax = plt.subplots(figsize=(3.6, 2.6))
    w = 0.38
    ax.bar([i - w / 2 - 0.01 for i in range(4)], [wo[b] for b in BANDS40], w,
           color=C_OURS, label="ours (--best)", zorder=3)
    ax.bar([i + w / 2 + 0.01 for i in range(4)], [wn[b] for b in BANDS40], w,
           color=C_NAT, label="native", zorder=3)
    for i, b in enumerate(BANDS40):
        bar_label(ax, i - w / 2 - 0.01, wo[b], f"{wo[b]:.0f}", 7)
        bar_label(ax, i + w / 2 + 0.01, wn[b], f"{wn[b]:.0f}", 7)
        ax.text(i, wn[b] * 1.12 + 120, f"{wo[b] / wn[b]:.2f}$\\times$",
                ha="center", fontsize=7.5, color=INK)
    ax.set_xticks(range(4), [str(b) for b in BANDS40])
    ax.set_xlabel("bandwidth (Mbps)")
    ax.set_ylabel("WAN bytes per token")
    ax.set_ylim(0, max(wn.values()) * 1.35)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.12))
    save(fig, "fig12_a3b_wan")


def fig13_a3b_bubble():
    rows = list(csv.DictReader(open(DATA / "a3b_bubble_bands.csv")))
    series = [("native_v1", C_NAT, "native default (V1)"),
              ("native_v2", C_NAT2, "native V2"),
              ("ours", C_OURS, "ours (--best-tpc)")]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
    w = 0.26
    for ax, st, gpu in zip(axs, "AB", ("A: 2$\\times$RTX 4090", "B: 2$\\times$RTX 3090")):
        for k, (sysn, col, lab) in enumerate(series):
            for i, b in enumerate(BANDS12):
                v = [float(r["bubble"]) for r in rows if r["system"] == sysn
                     and int(r["band"]) == b and r["stage"] == st]
                if not v:
                    continue
                x = i + (k - 1) * (w + 0.01)
                ax.bar(x, v[0], w, color=col, zorder=3,
                       label=lab if i == 0 else None)
                bar_label(ax, x, v[0], f"{v[0]:.0f}", 7)
        for i, b in enumerate(BANDS12):
            nv = float([r["bubble"] for r in rows if r["system"] == "native_v1"
                        and int(r["band"]) == b and r["stage"] == st][0])
            ax.plot([i - 0.42, i + 0.42], [nv / 2] * 2, color=INK, lw=0.9,
                    ls=(0, (2, 2)), zorder=5,
                    label="50% of native default" if i == 0 else None)
        ax.set_xticks(range(3), [str(b) for b in BANDS12])
        ax.set_xlabel("bandwidth (Mbps)")
        ax.set_ylim(0, 112)
        ax.grid(axis="x", visible=False)
        ax.set_title(f"stage {gpu}", fontsize=9)
    axs[0].set_ylabel("bubble rate (%)")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.07))
    fig.text(0.5, -0.04, "native V2 at 1000 Mbps not measured (profiler hang, "
             "see text); dotted = half of native default (V1)",
             ha="center", fontsize=7.5, color=C_GREY)
    for a, t in zip(axs, "ab"):
        panel(a, f"({t})", dx=0.0, dy=1.0)
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig13_a3b_bubble")


def fig05_pp2_ablation():
    rows = {r["config"]: r for r in csv.DictReader(
        open(DATA / "q8_pp2_ablation.csv"))}
    groups = [("native baselines",
               [("q9a:natv1", "native, V1 runner (forced)"),
                ("q9a:nat2c", "native default (V2 runner)"),
                ("q9a:nat2t", "native V2 + tok-tail")]),
              ("+ pp_link, on native V2 + tok-tail",
               [("q9a:L2t", "pp_link (bf16, 2 vectors)"),
                ("q9a:LM2t", "+ merge (bf16)"),
                ("q10a:LQ2t", "+ int4 (no merge)"),
                ("q10a:LQM2t", "+ int4 + merge  = --best")]),
              ("variants of --best",
               [("q10a:LQM2ts", "synchronous link"),
                ("q10a:LQM2nt", "without tok-tail"),
                ("q10a:full2t", "+ TP-C (--best-tpc)")])]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.4, 3.9), sharey=True,
                                 gridspec_kw={"width_ratios": [1.5, 1]})
    y, ys, labs, seps = 0, [], [], []
    colmap = {0: C_NAT, 1: C_OURS2, 2: C_OURS}
    for gi, (gname, items) in enumerate(groups):
        for k, lab in items:
            r = rows[k]
            g = float(r["geo_all"])
            col = C_OURS if k == "q10a:LQM2t" else colmap[gi]
            a1.barh(y, g, 0.65, color=col, zorder=3)
            a1.text(g + 0.04, y, f"{g:.2f}", va="center", fontsize=8,
                    zorder=10, bbox=dict(boxstyle="square,pad=0.1", fc="white",
                                         ec="none"))
            p, n = r["slo_pass"].split("/")
            a2.barh(y, int(p), 0.65, color=col, zorder=3)
            a2.text(int(p) + 3, y, p, va="center", fontsize=8, zorder=10,
                    bbox=dict(boxstyle="square,pad=0.1", fc="white",
                              ec="none"))
            ys.append(y)
            labs.append(lab)
            y -= 1
        seps.append(y + 0.5)
        y -= 0.45
    a1.set_yticks(ys, labs)
    for s_ in seps[:-1]:
        a1.axhline(s_ - 0.22, color="#bbbbbb", lw=0.7)
        a2.axhline(s_ - 0.22, color="#bbbbbb", lw=0.7)
    a1.axvline(1.0, color=INK, lw=0.9, ls="--", zorder=4)
    a1.set_xlim(0, 2.4)
    a1.set_xlabel("speedup over native default, V2 (geo-mean, 12 tests)")
    a2.set_xlim(0, 190)
    a2.axvline(155, color=INK, lw=0.8, ls=":", zorder=1)
    a2.set_xlabel("requests meeting all SLOs (of 155)")
    for a in (a1, a2):
        a.grid(axis="y", visible=False)
        a.tick_params(axis="y", length=0)
    panel(a1, "(a)", dx=0.0, dy=1.0)
    panel(a2, "(b)", dx=0.0, dy=1.0)
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig05_pp2_ablation")


def fig14_d32(d32):
    fig, ax = plt.subplots(figsize=(4.0, 3.5))
    im, m = heat(ax, d32, "Qwen3-32B: ours / native (V2)", vmax=4.0)
    g = geo(v for r in d32 for v in r)
    ax.text(0.5, -0.20, f"geometric mean over 40 cells: {g:.2f}$\\times$",
            transform=ax.transAxes, ha="center", fontsize=8.5)
    colorbar(fig, im, m, [ax])
    save(fig, "fig14_d32_cells")


def fig06_pp2_quant():
    rows = {r["config"]: r for r in csv.DictReader(
        open(DATA / "q8_pp2_quant_accuracy.csv"))}
    tasks = [("mmlu", "MMLU", 14042), ("arcc", "ARC-C", 1165),
             ("gsm8k", "GSM8K", 1319)]
    cfgs = [("q9m16", "merged bf16", C_TPC), ("q10m8", "merged int8", C_OURS2),
            ("q10m4", "merged int4 (--best)", C_OURS)]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.9))
    w = 0.26
    for j, (c, lab, col) in enumerate(cfgs):
        xs, ds, es = [], [], []
        for i, (t, _, n) in enumerate(tasks):
            b, g = (int(v) for v in rows[c][f"{t}_lost_gained"].split("/"))
            d = (g - b) / n
            se = math.sqrt(max(b + g - (b - g) ** 2 / n, 0)) / n
            xs.append(i + (j - 1) * (w + 0.02))
            ds.append(100 * d)
            es.append(100 * 1.96 * se)
        a1.bar(xs, ds, w, color=col, label=lab, yerr=es, zorder=3,
               error_kw={"ecolor": INK, "elinewidth": 0.8, "capsize": 2})
    a1.axhline(0, color=INK, lw=0.8)
    a1.set_xticks(range(3), [t[1] for t in tasks])
    a1.set_ylabel("accuracy change vs native (points)")
    a1.grid(axis="x", visible=False)
    a1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3, fontsize=7.5,
              columnspacing=1.0, handlelength=1.4)
    for i, (t, _, _) in enumerate(tasks):
        y = float(rows["q9nat2"][f"{t}_agree_pct"])
        a2.plot([i - 0.4, i + 0.4], [y, y], color=INK, lw=0.9, ls="--", zorder=1)
    for j, (c, lab, col) in enumerate(cfgs):
        xs = [i + (j - 1) * 0.25 for i in range(3)]
        ys = [float(rows[c][f"{t}_agree_pct"]) for t, _, _ in tasks]
        a2.plot(xs, ys, ls="none", marker="o", color=col, ms=6, zorder=3)
    a2.plot([], [], color=INK, ls="--", lw=0.9, label="native vs native rerun")
    a2.set_ylim(92, 100.4)
    a2.set_xticks(range(3), [t[1] for t in tasks])
    a2.set_ylabel("same answer as native (%)")
    a2.grid(axis="x", visible=False)
    a2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), fontsize=7.5)
    panel(a1, "(a)", dx=0.0, dy=1.0)
    panel(a2, "(b)", dx=0.0, dy=1.0)
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig06_pp2_quant")


def fig15_topologies():
    panels = [("PP2$\\times$TP2 (A3B)", "r6_LQM2t", "r6_natv1", "r6_nat2c"),
              ("PP4 (A3B)", "r7_o4f", "p4_n4", "p4_n4v2")]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.7), sharey=True)
    xs = BANDS12 + ["all"]
    w = 0.36
    for ax, (title, o, n1, n2) in zip(axs, panels):
        for k, (n, col, lab) in enumerate(
                ((n1, C_NAT, "vs native default (V1)"),
                 (n2, C_NAT2, "vs native V2"))):
            vals = [geo12(o, n, b) for b in BANDS12] + [geo12(o, n)]
            pos = [i + (k - 0.5) * (w + 0.02) for i in range(4)]
            ax.bar(pos, vals, w, color=C_OURS if k == 0 else C_OURS2,
                   label=lab, zorder=3, hatch="" if k == 0 else "///",
                   edgecolor="white" if k == 0 else C_OURS, linewidth=0.5)
            for p, v in zip(pos, vals):
                bar_label(ax, p, v, f"{v:.2f}", 7)
        ax.axhline(1.0, color=INK, lw=0.9, ls="--", zorder=4)
        ax.set_xticks(range(4), [f"{x}" for x in BANDS12] + ["all 12"])
        ax.set_xlabel("bandwidth (Mbps)")
        ax.set_title(title, fontsize=9)
        ax.set_ylim(0, 4.2)
        ax.grid(axis="x", visible=False)
    axs[0].set_ylabel("speedup (geometric mean)")
    handles = [Patch(facecolor=C_OURS, label="ours vs native default (V1)"),
               Patch(facecolor=C_OURS2, hatch="///", edgecolor=C_OURS,
                     label="ours vs native V2")]
    fig.legend(handles=handles, loc="upper center", ncol=2,
               bbox_to_anchor=(0.5, 1.07))
    for a, t in zip(axs, "ab"):
        panel(a, f"({t})", dx=0.0, dy=1.0)
    fig.tight_layout(w_pad=0.8)
    save(fig, "fig15_topologies")


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=("pp2",), default=None)
    ap.add_argument("--ours", default="fin6_o")
    ap.add_argument("--native", default="fin6_n")
    ap.add_argument("--native2", default="fin6_n2")
    args = ap.parse_args()

    rows = pp2_tables()
    fig02_pp2_throughput(rows)
    fig03_pp2_slo()
    fig04_pp2_bubble()
    fig05_pp2_ablation()
    fig06_pp2_quant()
    if args.only == "pp2":
        return

    o, n, n2 = args.ours, args.native, args.native2
    m1 = write40(o, n, "a3b")
    m2 = write40(o, n2, "a3b_vs_native_v2")
    fig07_a3b_cells(m1, m2)
    fig08_a3b_trend(m1, m2)
    fig09_a3b_decode(o, n, n2)
    fig10_a3b_makespan(o, n, n2)
    fig11_a3b_slo(o, n, n2)
    fig12_a3b_wan(o, n)
    fig13_a3b_bubble()
    d32 = write40("d9_o", "d9_n", "d32")
    fig14_d32(d32)
    fig15_topologies()
    print("A3B geo40 vs V1 %.3f  vs V2 %.3f" % (
        geo(v for r in m1 for v in r), geo(v for r in m2 for v in r)))
    print("32B geo40 %.3f" % geo(v for r in d32 for v in r))
    print("PP2 geo12 vs default: %.3f" % geo(
        r["ours_best_x_vs_default"] for r in rows))


if __name__ == "__main__":
    main()
