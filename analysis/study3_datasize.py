#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
study3_datasize.py — Dataset-size study: Few (halved) / Medium (base) / Many (doubled).
All with MAE_MSE_1e-2, 25 runs.

Outputs: study3_* (curves vs dataset size, boxplots, table, ANOVA/KW stats + Holm).
"""
import os, sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator, NullFormatter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load, sel, metric, THR, THR_LBL
import statlib as st
import plotlib as pl

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
pl.set_outdirs(OUT)

GROUPS = ["Few", "Medium", "Many"]
NTRAIN = {"Few": 720, "Medium": 1440, "Many": 2880}
KEYS = [("train_min", "Training time (min)"), ("infer_real_s", "Real-case inference (s)"),
        ("g_Bias", pl.ylab("Bias", "cm", "g")), ("g_VolErr", pl.ylab("VolErr", "%", "g"))] + \
       [(f"{p}_{k}", pl.ylab(n, u, p))
        for p in ("g", "r") for k, n, u in (("MAE", "MAE", "cm"), ("MSE", "MSE", "cm²"),
                                            ("RMSE", "RMSE", "cm")) if not (p == "g" and k == "MSE")]


def _run():
    rows = load()
    s3 = sel(rows, study="study3")
    G = {g: sel(s3, group=g) for g in GROUPS}
    print({g: len(v) for g, v in G.items()})

    x = np.array([NTRAIN[g] for g in GROUPS], dtype=float)

    # ---------- curves vs dataset size ----------
    for key, ylab in KEYS + [(f"r_CSI_{t}", pl.ylab("CSI", "%", "r", t)) for t in THR]:
        fig, ax = plt.subplots(figsize=(5.6, 4.2))
        for g in GROUPS:
            vals = metric(G[g], key)
            if not vals:
                continue
            m, s = np.mean(vals), np.std(vals, ddof=1)
            ax.fill_between(x, min(vals), max(vals), color=pl.COL_GROUP[g], alpha=0.15)
            ax.errorbar([NTRAIN[g]], [m], yerr=[s], color=pl.COL_GROUP[g], marker="o",
                        capsize=4, lw=1.8)
        ax.set_xscale("log"); ax.set_xticks(x)
        ax.xaxis.set_minor_formatter(NullFormatter())   # no "2x10^3" above the labels
        ax.set_xticklabels([f"{g}\n({NTRAIN[g]})" for g in GROUPS])
        ax.set_xlabel("Training samples"); ax.set_ylabel(ylab)
        fmt_mae(ax, key)
        pl.save(fig, f"study3_{key}")

    # ---------- boxplots ----------
    for key, ylab in KEYS + [(f"r_CSI_{t}", pl.ylab("CSI", "%", "r", t)) for t in THR]:
        gdata = [metric(G[g], key) for g in GROUPS]
        if not any(gdata):
            continue
        fig, ax = plt.subplots(figsize=(5.2, 4.2))
        ret = pl.grouped_boxplot(ax, gdata, GROUPS, [pl.COL_GROUP[g] for g in GROUPS], ylab, None)
        fmt_mae(ax, key)
        pl.save_box(fig, f"study3_{key}", ax, *ret)

    # ---------- Test set + Real case mixes (same color per category) ----------
    for base, unit in (("MAE", "cm"), ("MSE", "cm²"), ("RMSE", "cm")):
        vg = [metric(G[g], f"g_{base}") for g in GROUPS]
        vr = [metric(G[g], f"r_{base}") for g in GROUPS]
        if not (any(vg) and any(vr)):
            continue
        fig, ax = plt.subplots(figsize=(5.2, 4.2))
        ret = pl.mix_boxplot(ax, vg, vr, GROUPS, [pl.COL_GROUP[g] for g in GROUPS],
                             pl.ylab(base, unit, None))
        pl.save_mix_box(fig, f"study3_{base}_mix", ax, *ret)
    for t in THR:
        vg = [metric(G[g], f"g_CSI_{t}") for g in GROUPS]
        vr = [metric(G[g], f"r_CSI_{t}") for g in GROUPS]
        if not (any(vg) and any(vr)):
            continue
        fig, ax = plt.subplots(figsize=(5.2, 4.2))
        ret = pl.mix_boxplot(ax, vg, vr, GROUPS, [pl.COL_GROUP[g] for g in GROUPS],
                             pl.ylab("CSI", "%", None, t))
        pl.save_mix_box(fig, f"study3_CSI_{t}_mix", ax, *ret)

    # ---------- NEW: threshold sensitivity (Few/Medium/Many) ----------
    for m in ("CSI", "F1", "HR", "FAR"):
        for pre, plabel in (("g", "Test set"), ("r", "Real case")):
            groups = {g: {t: metric(G[g], f"{pre}_{m}_{t}") for t in pl.THR_ORDER}
                      for g in GROUPS}
            if not any(any(groups[g].values()) for g in groups):
                continue
            fig, ax = plt.subplots(figsize=(6.4, 4.8))
            pl.thr_curve_ax(ax, groups, pl.THR_ORDER, m, lambda g: pl.COL_GROUP[g],
                            ylabel=pl.ylab(m, "%", pre))
            ax.legend()
            pl.save(fig, f"study3_thr_{m}_{pre}")

    # ---------- table + stats ----------
    allkeys = [k for k, _ in KEYS] + [f"{p}_{m}_{t}" for p in ("g", "r")
                                      for m in ("CSI", "F1", "HR", "FAR") for t in THR]
    cols = ["Metric"] + [f"{g} (mean±std)" for g in GROUPS] + ["KW p", "pairwise (Holm)"]
    rowsT, rep = [], ["STUDY 3 — DATASET SIZE (Few/Medium/Many; 25 runs)", "=" * 78]
    for key in allkeys:
        samples = [metric(G[g], key) for g in GROUPS]
        if not all(len(s) for s in samples):
            continue
        kw = st.compare_k(samples)
        pairs = st.pairwise_holm(samples, GROUPS)
        ptxt = "; ".join(f"{p['a']}-{p['b']}: {st.fmt_p(p['p_holm'])}{st.star(p['p_holm'])}"
                         for p in pairs)
        cells = []
        for vals in samples:
            d = st.describe(vals)
            fmt = "{:.4g}" if any(s in key for s in ("MAE", "MSE (cm²)", "Bias", "RMSE", "train", "infer")) else "{:.2f}"
            cells.append(fmt.format(d["mean"]) + "±{:.2g}".format(d["std"]) if "mean" in d else "n/a")
        rowsT.append([key] + cells + [st.fmt_p(kw.get("kw_p")), ptxt])
        rep.append(f"  {key:14s}: " + " | ".join(f"{g}={st.fmt_d(st.describe(v), 4)}"
                                                 for g, v in zip(GROUPS, samples)))
        rep.append(f"  {'':16s}KW p={st.fmt_p(kw.get('kw_p'))}  ANOVA p={st.fmt_p(kw.get('anova_p'))}  Holm: {ptxt}")
    pl.write_table("study3_table", cols, rowsT,
                   "Few/Medium/Many: mean$\\pm$std (25 runs), Kruskal-Wallis and pairwise Holm.")
    pl.write_stats("study3_stats", "\n".join(rep) + "\n")
    print("study3_datasize: OK")


def fmt_mae(ax, key):
    """MAE: ticks only at 2-decimal positions and labels with 2 decimals."""
    if key.endswith("_MAE"):
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6, steps=[1, 2, 5, 10]))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2f}"))


def main():
    _run()


if __name__ == "__main__":
    main()
