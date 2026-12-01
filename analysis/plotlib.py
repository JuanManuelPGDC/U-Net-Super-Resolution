#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
plotlib.py — shared plotting style and helpers (v2, paper format).

Color conventions (identical to the paper):
  MAE_CSI orange | MAE_MSE blue | MSE_CSI green
  Groups: SG blue / BI orange ; Few/Medium/Many ; FS/PB/PT.
Bands: min–max (light) + mean±std (dark).
LaTeX labels for the losses and distinct markers per threshold.
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

PAL = ["#0072B2", "#E69F00", "#009E73"]  # Okabe-Ito: blue, orange, green (fixed order)
COL = {"MAE_CSI": PAL[0], "MAE_MSE": PAL[1], "MSE_CSI": PAL[2]}
COL_GROUP = {"SG": PAL[0], "BI": PAL[1],
             "FS": PAL[0], "PB": PAL[1], "PT": PAL[2],
             "MAE_CSI": PAL[0], "MAE_MSE": PAL[1], "MSE_CSI": PAL[2],
             "Few": PAL[0], "Medium": PAL[1], "Many": PAL[2]}

# LaTeX (mathtext) labels and per-threshold markers
LATEX = {"MAE_CSI": r"$\mathcal{L}_{\mathrm{MAE,CSI}}$",
         "MAE_MSE": r"$\mathcal{L}_{\mathrm{MAE,MSE}}$",
         "MSE_CSI": r"$\mathcal{L}_{\mathrm{MSE,CSI}}$"}
THR_MARKER = {"1mm": "o", "1cm": "s", "5cm": "^", "10cm": "D"}
THR_LBL = {"1mm": r"$1\,$mm", "1cm": r"$1\,$cm", "5cm": r"$5\,$cm", "10cm": r"$10\,$cm"}
THR_ORDER = ["1mm", "1cm", "5cm", "10cm"]

plt.rcParams.update({
    "font.size": 18.5, "axes.titlesize": 19.5, "axes.labelsize": 19.5,
    "legend.fontsize": 17, "xtick.labelsize": 18, "ytick.labelsize": 18,
    "figure.constrained_layout.use": True, "savefig.bbox": "tight",
    "axes.grid": True, "grid.alpha": 0.3, "axes.axisbelow": True,
    "axes.linewidth": 0.9, "lines.linewidth": 2.0, "lines.markersize": 7,
    "legend.frameon": False,
})

FIGDIR = None; TABDIR = None; STATDIR = None


def set_outdirs(root):
    global FIGDIR, TABDIR, STATDIR
    FIGDIR = os.path.join(root, "figures"); TABDIR = os.path.join(root, "tables")
    STATDIR = os.path.join(root, "stats")
    for d in (FIGDIR, TABDIR, STATDIR):
        os.makedirs(d, exist_ok=True)


def study_sub(name):
    """Per-study subfolder (like cfg/logs/models)."""
    return ("1_loss_study" if name.startswith(("study1_","loss1_")) else
            "2_layer_study" if name.startswith("study2_") else
            "3_data_size_study" if name.startswith("study3_") else
            "4_partitioned_study" if name.startswith("study4_") else
            "5_extras" if name.startswith(("study5_","extras_")) else None)

def _dir(base, pref):
    d = os.path.join(base, pref) if pref else base
    os.makedirs(d, exist_ok=True)
    return d


def save(fig, name):
    for ax in fig.axes:          # no titles in any figure, by design
        ax.set_title("")
    """Saves PNG (review) + PDF (paper) and closes."""
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(_dir(FIGDIR, study_sub(name)), f"{name}.{ext}"), dpi=300 if ext == "png" else None)
    plt.close(fig)
    print(f"  [fig] {name}.png/.pdf")


def lbl(key):
    """Pretty label: losses in LaTeX, the rest as-is."""
    return LATEX.get(key, key)


SCEN = {"g": "Test set", "r": "Real case"}


def ylab(metric, unit, pre, thr=None):
    """Uniform y-axis label: 'CSI (%), $1\\,$cm — Real case' / 'MAE (cm) — Test set'."""
    s = f"{metric} ({unit})"
    if thr is not None:
        s += f", {THR_LBL[thr]}"
    return f"{s} — {SCEN[pre]}" if pre else s


def band_ax(ax, x, vals_by_key, keys, colors, xlabel, ylabel, title,
            alpha_labels=None, show_n=False, loc=None):
    """Mean curve + min-max band + ±std band per key (no n= in legend)."""
    for key in keys:
        ys_all = vals_by_key[key]
        means = np.array([np.nanmean(v) if len(v) else np.nan for v in ys_all])
        stds = np.array([np.nanstd(v, ddof=1) if len(v) > 1 else 0.0 for v in ys_all])
        mins = np.array([np.nanmin(v) if len(v) else np.nan for v in ys_all])
        maxs = np.array([np.nanmax(v) if len(v) else np.nan for v in ys_all])
        c = colors(key) if callable(colors) else colors
        ax.fill_between(x, mins, maxs, color=c, alpha=0.15, lw=0)
        ax.fill_between(x, means - stds, means + stds, color=c, alpha=0.30, lw=0)
        ax.plot(x, means, color=c, marker="o", ms=5, lw=1.8, label=lbl(key))
    if alpha_labels is not None:
        ax.set_xticks(x); ax.set_xticklabels(alpha_labels)
    ax.set_xlabel(xlabel); ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)
    ax.legend(loc=loc)


def thr_alpha_ax(ax, rows_sel, x, alpha_labels, metric, pre, colors, thr_order=None):
    """Threshold-vs-alpha sensitivity figure: color = loss, marker = threshold.
    Mean ± std (errorbar). rows_sel: dict loss -> dict alpha -> dict thr -> vals."""
    thr_order = thr_order or THR_ORDER
    for L in rows_sel:
        c = colors(L)
        for t in thr_order:
            ys, es = [], []
            for a_idx in range(len(x)):
                v = rows_sel[L][a_idx].get(t, [])
                ys.append(np.nanmean(v) if len(v) else np.nan)
                es.append(np.nanstd(v, ddof=1) if len(v) > 1 else 0.0)
            ys, es = np.array(ys), np.array(es)
            ax.errorbar(x, ys, yerr=es, color=c, marker=THR_MARKER[t],
                        ms=7, lw=1.8, capsize=3, elinewidth=1.2,
                        label=lbl(L) if t == thr_order[0] else None)
    ax.set_xticks(x); ax.set_xticklabels(alpha_labels)
    ax.set_xlabel(r"loss weight $\alpha_i$")
    ax.set_ylabel(ylab(metric, "%", pre))
    # dual legend: colors (losses) + markers (thresholds)
    h1, l1 = ax.get_legend_handles_labels()
    seen, hL, lL = set(), [], []
    for h, l in zip(h1, l1):
        if l not in seen:
            seen.add(l); hL.append(h); lL.append(l)
    hT = [Line2D([], [], color="0.35", marker=THR_MARKER[t], ls="none", ms=8)
          for t in thr_order]
    lT = [THR_LBL[t] for t in thr_order]
    leg1 = ax.legend(hL, lL, loc="upper left", bbox_to_anchor=(1.02, 1.0), title=None)
    ax.add_artist(leg1)
    # add_artist assigns it the axes clip box; since the legend sits outside,
    # it would be treated as invisible when computing the layout space and
    # would be clipped at the figure edge
    leg1.set_clip_box(None)
    ax.legend(hT, lT, loc="upper left", bbox_to_anchor=(1.02, 0.62), title=r"$\tau$")


def thr_curve_ax(ax, groups, thr_order, metric, colors, ylabel=None, names=None):
    """Curve vs threshold for groups (dict label->dict thr->vals), mean±std band."""
    x = np.arange(len(thr_order))
    for g, dvals in groups.items():
        c = colors(g)
        means = np.array([np.nanmean(dvals.get(t, [])) if len(dvals.get(t, [])) else np.nan
                          for t in thr_order])
        stds = np.array([np.nanstd(dvals.get(t, []), ddof=1) if len(dvals.get(t, [])) > 1
                         else 0.0 for t in thr_order])
        ax.fill_between(x, means - stds, means + stds, color=c, alpha=0.30, lw=0)
        ax.plot(x, means, color=c, marker="o", ms=6, lw=2, label=lbl(names[g] if names else g))
    ax.set_xticks(x); ax.set_xticklabels([THR_LBL[t] for t in thr_order])
    ax.set_xlabel(r"wet threshold $\tau$")
    ax.set_ylabel(ylabel or f"{metric} (%)")


def grouped_boxplot(ax, groups_data, labels, colors, ylabel, title, rot=20):
    bp = ax.boxplot(groups_data, patch_artist=True, widths=0.55,
                    showfliers=False, medianprops=dict(color="k", lw=1.4))
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c); patch.set_alpha(0.45); patch.set_edgecolor(c)
    # 2 whiskers and 2 caps per box: all in the color of THEIR box (index k//2);
    # the only black line is the median
    for k, patch in enumerate(bp["whiskers"]):
        patch.set_color(colors[k // 2])
    for k, patch in enumerate(bp["caps"]):
        patch.set_color(colors[k // 2])
    kw = dict(rotation=rot, ha="right")
    if rot >= 40:      # long labels: hang from the tick without overlapping
        kw.update(va="top", rotation_mode="anchor")
    ax.set_xticklabels([lbl(l) for l in labels], **kw)
    ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title)

    return groups_data, colors


def box_dots(ax, vals, colors, on=True):
    """Scatter points on top of the boxes (deterministic jitter); on=False removes them."""
    for coll in list(ax.collections):
        coll.remove()
    if on:
        rng = np.random.default_rng(42)
        for i, (v, c) in enumerate(zip(vals, colors)):
            if len(v):
                x = rng.normal(i + 1, 0.06, size=len(v))
                ax.plot(x, v, "o", color=c, ms=3.5, alpha=0.75, rasterized=True)


def save_box(fig, name, ax, vals, colors):
    """Standard pair: <name>_box_nodots (plain boxes) and <name>_box_yesdots (with dots)."""
    for on, suf in ((False, "box_nodots"), (True, "box_yesdots")):
        box_dots(ax, vals, colors, on)
        save(fig, f"{name}_{suf}")


def mix_boxplot(ax, vals_test, vals_real, labels, colors, ylabel):
    """Mixed Test set + Real case boxes: two boxes per category with the SAME
    color; Test set with solid edge, Real case with dashed edge and lighter
    fill (distinguishable in B/W too). Returns (positions, values, colors)
    for save_mix_box."""
    n = len(labels)
    pos = [i + 1 for i in range(n)]       # same vertical position: they never overlap
    allpos = pos + pos
    allvals = list(vals_test) + list(vals_real)
    allcols = list(colors) + list(colors)
    bp = ax.boxplot(allvals, positions=allpos, widths=0.55, patch_artist=True,
                    showfliers=False, medianprops=dict(color="k", lw=1.4))
    for k, patch in enumerate(bp["boxes"]):
        c = allcols[k]
        patch.set_facecolor(c); patch.set_edgecolor(c)
        if k < n:                              # Test set: solid
            patch.set_alpha(0.45); patch.set_linestyle("-")
        else:                                  # Real case: dashed and lighter
            patch.set_alpha(0.18); patch.set_linestyle("--")
    for k, ln in enumerate(bp["whiskers"]):        # 2 per box: color of THEIR box
        ln.set_color(allcols[k // 2])
        ln.set_linestyle("-" if k // 2 < n else "--")
    for k, ln in enumerate(bp["caps"]):
        ln.set_color(allcols[k // 2])
        ln.set_linestyle("-" if k // 2 < n else "--")
    for k, ln in enumerate(bp["medians"]):       # 1 per box: black; dashed in Real case
        ln.set_linestyle("-" if k < n else "--")
    ax.set_xticks(range(1, n + 1))
    ax.set_xticklabels([lbl(l) for l in labels], rotation=20, ha="right")
    ax.set_ylabel(ylabel)
    handles = [Patch(facecolor="0.55", edgecolor="0.25", linestyle="-", alpha=0.55, label="Test set"),
               Patch(facecolor="0.85", edgecolor="0.25", linestyle="--", alpha=0.35, label="Real case")]
    ax.legend(handles=handles, frameon=False, loc="best")
    return allpos, allvals, allcols


def save_mix_box(fig, name, ax, allpos, allvals, allcols):
    """Standard _box_nodots/_box_yesdots pair for the mixed figures."""
    for on, suf in ((False, "box_nodots"), (True, "box_yesdots")):
        if on:
            rng = np.random.default_rng(42)
            for k, (v, c) in enumerate(zip(allvals, allcols)):
                if len(v):
                    x = rng.normal(allpos[k], 0.055, size=len(v))
                    ax.plot(x, v, "o", color=c, ms=3.5, alpha=0.75, rasterized=True)
        save(fig, f"{name}_{suf}")


def write_table(name, header, rows, caption_note=""):
    col = "c" * len(header)
    lines = ["\\begin{table}[h!]", "\\centering",
             "\\begin{tabular}{%s}" % col, "\\hline",
             " & ".join(f"\\textbf{{{h}}}" for h in header) + " \\\\", "\\hline"]
    for r in rows:
        lines.append(" & ".join(str(c) for c in r) + " \\\\")
    lines += ["\\hline", "\\end{tabular}"]
    if caption_note:
        lines.append("\\caption{%s}" % caption_note)
    lines.append("\\end{table}")
    with open(os.path.join(_dir(TABDIR, study_sub(name)), name + ".tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(_dir(TABDIR, study_sub(name)), name + ".csv"), "w") as f:
        f.write(";".join(header) + "\n")
        for r in rows:
            f.write(";".join(str(c) for c in r) + "\n")
    print(f"  [tab] {name}.tex/.csv")


def write_stats(name, text):
    with open(os.path.join(_dir(STATDIR, study_sub(name)), name + ".txt"), "w") as f:
        f.write(text)
    print(f"  [stat] {name}.txt")
