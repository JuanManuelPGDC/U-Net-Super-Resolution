#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
study1_loss.py — Loss-function sensitivity study (study 1). v2

Outputs in outputs/:
  loss1_<metric>.png/pdf                 curve vs alpha (3 losses, bands)
  loss1_thr_<M>_<g|r>.png/pdf            M vs threshold, one subplot PER ALPHA (title = alpha)
  loss1_thralpha_<M>_<g|r>.png/pdf [NEW] M vs alpha; color = loss, marker = threshold,
                                          mean ± std (errorbar), dual legend
  loss1_box_<metric>.png/pdf             boxplots of the 15 configs
  loss1_table_{test,real}, loss1_val_selection, loss1_stats
"""
import os, sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load, sel, metric, ALPHA_ORDER, ALPHA_LBL, LOSSES
import statlib as st
import plotlib as pl

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
pl.set_outdirs(OUT)

SCALARS = [(f"{p}_{k}", pl.ylab(n, u, p))
           for p in ("g", "r")
           for k, n, u in (("MAE", "MAE", "cm"), ("MSE", "MSE", "cm²"), ("RMSE", "RMSE", "cm"))] + \
          [("g_Bias", pl.ylab("Bias", "cm", "g")), ("g_VolErr", pl.ylab("VolErr", "%", "g")),
           ("g_MaskedMAE", pl.ylab("MaskedMAE", "cm", "g"))]
THR_METRICS = ["CSI", "F1", "HR", "FAR"]


def main():
    rows = load()
    s1 = sel(rows, study="study1")
    print(f"study1: {len(s1)} runs")

    x = np.arange(len(ALPHA_ORDER))
    alab = [ALPHA_LBL[a] for a in ALPHA_ORDER]

    # ---------- 1) curves vs alpha ----------
    keys_all = [("train_min", "Training time (min)"),
                ("infer_real_s", "Real-case inference (s)")] + SCALARS + \
               [(f"{p}_{m}_{t}", pl.ylab(m, "%", p, t))
                for p in ("g", "r") for m in THR_METRICS for t in pl.THR_ORDER]
    for key, ylab in keys_all:
        fig, ax = plt.subplots(figsize=(7, 5))
        data = {L: [metric(sel(s1, group=L, alpha=a), key) for a in ALPHA_ORDER] for L in LOSSES}
        pl.band_ax(ax, x, data, LOSSES, lambda L: pl.COL[L], r"loss weight $\alpha_i$",
                   ylab, None, alpha_labels=alab)
        pl.save(fig, f"loss1_{key}")

    # ---------- 2) M vs threshold, one subplot per alpha (fixed titles) ----------
    for m in THR_METRICS:
        for pre, plabel in (("g", "Test set"), ("r", "Real case")):
            fig, axes = plt.subplots(1, 5, figsize=(17, 4.0), sharey=True)
            for ax, a in zip(axes, ALPHA_ORDER):
                xT = np.arange(len(pl.THR_ORDER))
                data = {L: [metric(sel(s1, group=L, alpha=a), f"{pre}_{m}_{t}")
                            for t in pl.THR_ORDER] for L in LOSSES}
                pl.band_ax(ax, xT, data, LOSSES, lambda L: pl.COL[L],
                           r"wet threshold $\tau$",
                           pl.ylab(m, "%", pre) if ax is axes[0] else "",
                           None,
                           alpha_labels=[pl.THR_LBL[t] for t in pl.THR_ORDER],
                           loc=("upper right" if m == "FAR" else "lower right"))
                # panel identification ABOVE the subplot (text, not a title:
                # the save() guard would wipe out any set_title)
                ax.text(0.5, 1.04, rf"$\alpha_i = {ALPHA_LBL[a]}$", transform=ax.transAxes,
                        ha="center", va="bottom", fontsize=plt.rcParams["axes.labelsize"])
            # y-axis numbers visible in ALL panels (sharey hides them)
            for ax in axes[1:]:
                ax.tick_params(labelleft=True)
            pl.save(fig, f"loss1_thr_{m}_{pre}")

    # ---------- 3) NEW: M vs alpha with marker per threshold ----------
    for m in THR_METRICS:
        for pre, plabel in (("g", "Test set"), ("r", "Real case")):
            fig, ax = plt.subplots(figsize=(9.4, 5.2))
            rows_sel = {L: [] for L in LOSSES}
            for L in LOSSES:
                for a_idx, a in enumerate(ALPHA_ORDER):
                    sub = sel(s1, group=L, alpha=a)
                    rows_sel[L].append({t: metric(sub, f"{pre}_{m}_{t}")
                                        for t in pl.THR_ORDER})
            pl.thr_alpha_ax(ax, rows_sel, x, alab, m, pre, lambda L: pl.COL[L])
            pl.save(fig, f"loss1_thralpha_{m}_{pre}")

    # ---------- 4) boxplots ----------
    cases = [(L, a) for L in LOSSES for a in ALPHA_ORDER]
    labels = [f"{pl.lbl(L)}\n{ALPHA_LBL[a]}" for L, a in cases]
    colors = [pl.COL[L] for L, a in cases]
    for key, ylab in keys_all:
        gdata = [metric(sel(s1, group=L, alpha=a), key) for L, a in cases]
        fig, ax = plt.subplots(figsize=(15, 5.2))
        ret = pl.grouped_boxplot(ax, gdata, labels, colors, ylab, None, rot=45)
        ax.set_xlabel(r"Loss / $\alpha_i$")
        pl.save_box(fig, f"loss1_{key}", ax, *ret)

    # ---------- 5) tables ----------
    def cell(sub, k, fmt):
        d = st.describe(metric(sub, k))
        return (fmt.format(d["mean"]) + "±{:.2g}".format(d["std"])) if "mean" in d else "n/a"

    for tag, tagname in (("test", "Test set (GLOBAL)"), ("real", "Real case")):
        pre = "g" if tag == "test" else "r"
        cols = ["Loss", r"$\alpha_i$"]; getk = []
        if tag == "test":
            cols += ["train (min)", "infer (s)"]; getk += ["train_min", "infer_real_s"]
        for k, yl in SCALARS:
            if k.startswith(pre):
                cols.append(yl); getk.append(k)
        for m in THR_METRICS:
            for t in pl.THR_ORDER:
                cols.append(f"{m} {pl.THR_LBL[t]}".replace("$", "").replace("\\,", " "))
                getk.append(f"{pre}_{m}_{t}")
        rowsT = []
        for L, a in cases:
            sub = sel(s1, group=L, alpha=a)
            r_ = [pl.lbl(L), ALPHA_LBL[a]]
            for k in getk:
                fmt = "{:.4g}" if any(s in k for s in ("MAE", "MSE (cm²)", "Bias", "train", "infer", "RMSE")) else "{:.2f}"
                r_.append(cell(sub, k, fmt))
            rowsT.append(r_)
        pl.write_table(f"loss1_table_{tag}", cols, rowsT,
                       f"Mean$\\pm$std over 25 runs — {tagname}.")

    # ---------- 6) statistics ----------
    rep = ["STUDY 1 — LOSS FUNCTION (25 runs/config, no top-50 selection)",
           "=" * 78, "",
           "(a) Description + normality (Shapiro) of key metrics per config", "-" * 70]
    for L, a in cases:
        sub = sel(s1, group=L, alpha=a)
        for k in ("r_MAE", "r_CSI_1cm", "train_min"):
            vals = metric(sub, k)
            nrm = st.normality(vals)
            rep.append(f"  {L:8s} a={ALPHA_LBL[a]:7s} {k:10s}: {st.fmt_d(st.describe(vals), 4):70s}"
                       f" Shapiro p={st.fmt_p(nrm['p'])}")
    rep += ["", "(b) Effect of alpha within each loss (Kruskal-Wallis / ANOVA)", "-" * 70]
    for L in LOSSES:
        for k in ("r_MAE", "r_CSI_1cm", "g_MAE", "g_CSI_1cm", "train_min"):
            groups = [metric(sel(s1, group=L, alpha=a), k) for a in ALPHA_ORDER]
            r = st.compare_k(groups)
            rep.append(f"  {L:8s} {k:10s}: KW H={r.get('kw_H', float('nan')):8.2f} "
                       f"p={st.fmt_p(r.get('kw_p'))} | ANOVA F={r.get('anova_F', float('nan')):8.2f} "
                       f"p={st.fmt_p(r.get('anova_p'))}")
    rep += ["", "(c) Between losses at each alpha (Mann-Whitney + Holm)", "-" * 70]
    for a in ALPHA_ORDER:
        for k in ("r_CSI_1cm", "r_MAE"):
            samples = [metric(sel(s1, group=L, alpha=a), k) for L in LOSSES]
            for p in st.pairwise_holm(samples, LOSSES):
                rep.append(f"  a={ALPHA_LBL[a]:7s} {k:10s} {p['a']:8s} vs {p['b']:8s}: "
                           f"Δ={p['diff']:+.4g}  p_holm={st.fmt_p(p['p_holm'])} {st.star(p['p_holm'])}")
    rep += ["", "(d) Selection of alpha by VALIDATION against real-case metrics  [R2-VIII]",
            "-" * 70]
    rowsV = []
    for L in LOSSES:
        bl, cs, ma = [], [], []
        for a in ALPHA_ORDER:
            sub = sel(s1, group=L, alpha=a)
            bl.append((st.describe(metric(sub, "best_val_loss")).get("mean", np.nan), a))
            cs.append((st.describe(metric(sub, "r_CSI_1cm")).get("mean", np.nan), a))
            ma.append((st.describe(metric(sub, "r_MAE")).get("mean", np.nan), a))
        b1, b2, b3 = (min(bl, key=lambda t: t[0])[1], max(cs, key=lambda t: t[0])[1],
                      min(ma, key=lambda t: t[0])[1])
        rowsV.append([pl.lbl(L), ALPHA_LBL[b1], ALPHA_LBL[b2], ALPHA_LBL[b3]])
        rep.append(f"  {L:8s}: alpha*(val loss)={ALPHA_LBL[b1]:7s} | alpha*(real CSI)={ALPHA_LBL[b2]:7s} "
                   f"| alpha*(real MAE)={ALPHA_LBL[b3]}")
    pl.write_table("loss1_val_selection",
                   ["Loss", r"$\alpha^*$ (val loss)", r"$\alpha^*$ (real CSI)",
                    r"$\alpha^*$ (real MAE)"], rowsV,
                   "Selection of $\\alpha$ by criterion (mean over 25 runs).")
    pl.write_stats("loss1_stats", "\n".join(rep) + "\n")
    print("study1_loss: OK")


if __name__ == "__main__":
    main()
