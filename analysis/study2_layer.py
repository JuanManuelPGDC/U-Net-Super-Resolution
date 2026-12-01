#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
study2_layer.py — Study of the initial layer: SG (subgrid) vs BI (bicubic).
Both with MAE_MSE_1e-2; SG = 1_loss_study, BI = 2_layer_study. 25 runs each.

Includes (answers R2-V): quality of the upscalers on their own (Subgrid and
Bicubic columns of the test set: MAE and CSI at all thresholds).

Outputs: study2_* figures, study2_table (+ upscalers), study2_stats stats.
"""
import os, sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load, sel, metric, THR, THR_LBL
import statlib as st
import plotlib as pl

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
pl.set_outdirs(OUT)

KEYS = [("train_min", "Training time (min)"), ("infer_real_s", "Real-case inference (s)"),
        ("g_Bias", pl.ylab("Bias", "cm", "g")), ("g_VolErr", pl.ylab("VolErr", "%", "g"))] + \
       [(f"{p}_{k}", pl.ylab(n, u, p))
        for p in ("g", "r") for k, n, u in (("MAE", "MAE", "cm"), ("MSE", "MSE", "cm²"),
                                            ("RMSE", "RMSE", "cm"))]
THRM = ["CSI", "F1", "HR", "FAR"]


def main():
    rows = load()
    s2 = sel(rows, study="study2")
    SG = sel(s2, group="SG"); BI = sel(s2, group="BI")
    print(f"study2: SG={len(SG)} BI={len(BI)}")

    # ---------- boxplots of the 2 groups ----------
    for key, ylab in KEYS + [(f"{p}_{m}_{t}", pl.ylab(m, "%", p, t))
                             for p in ("g", "r")
                             for m in ("CSI", "F1", "HR", "FAR") for t in THR]:
        a, b = metric(SG, key), metric(BI, key)
        if not a and not b:
            continue
        fig, ax = plt.subplots(figsize=(4.2, 4.2))
        ret = pl.grouped_boxplot(ax, [a, b], ["SG (subgrid)", "BI (bicubic)"],
                                 [pl.COL_GROUP["SG"], pl.COL_GROUP["BI"]], ylab, None)
        pl.save_box(fig, f"study2_{key}", ax, *ret)

    # ---------- Test set + Real case mixes (same color per category) ----------
    for base, unit in (("MAE", "cm"), ("MSE", "cm²"), ("RMSE", "cm")):
        vg = [metric(SG, f"g_{base}"), metric(BI, f"g_{base}")]
        vr = [metric(SG, f"r_{base}"), metric(BI, f"r_{base}")]
        if not (any(vg) and any(vr)):
            continue
        fig, ax = plt.subplots(figsize=(4.2, 4.2))
        ret = pl.mix_boxplot(ax, vg, vr, ["SG (subgrid)", "BI (bicubic)"],
                             [pl.COL_GROUP["SG"], pl.COL_GROUP["BI"]],
                             pl.ylab(base, unit, None))
        pl.save_mix_box(fig, f"study2_{base}_mix", ax, *ret)
    for m in ("CSI", "F1", "HR", "FAR"):
        for t in THR:
            vg = [metric(SG, f"g_{m}_{t}"), metric(BI, f"g_{m}_{t}")]
            vr = [metric(SG, f"r_{m}_{t}"), metric(BI, f"r_{m}_{t}")]
            if not (any(vg) and any(vr)):
                continue
            fig, ax = plt.subplots(figsize=(4.2, 4.2))
            ret = pl.mix_boxplot(ax, vg, vr, ["SG (subgrid)", "BI (bicubic)"],
                                 [pl.COL_GROUP["SG"], pl.COL_GROUP["BI"]],
                                 pl.ylab(m, "%", None, t))
            pl.save_mix_box(fig, f"study2_{m}_{t}_mix", ax, *ret)

    # ---------- NEW: threshold sensitivity (SG vs BI) ----------
    for m in ("CSI", "F1", "HR", "FAR"):
        for pre, plabel in (("g", "Test set"), ("r", "Real case")):
            groups = {g: {t: metric(sel(s2, group=g), f"{pre}_{m}_{t}")
                          for t in pl.THR_ORDER} for g in ("SG", "BI")}
            if not any(any(groups[g].values()) for g in groups):
                continue
            fig, ax = plt.subplots(figsize=(6.4, 4.8))
            pl.thr_curve_ax(ax, groups, pl.THR_ORDER, m,
                            lambda g: pl.COL_GROUP[g], ylabel=pl.ylab(m, "%", pre))
            ax.legend()
            pl.save(fig, f"study2_thr_{m}_{pre}")

    # ---------- main table ----------
    cols = ["Metric"] + ["SG (mean±std)", "SG CI95", "BI (mean±std)", "BI CI95",
                         "Δ (SG-BI) CI95", "p (Welch)", "p (MWU)", "Cohen d"]
    rowsT = []
    rep = ["STUDY 2 — INITIAL LAYER: SG vs BI (MAE_MSE_1e-2, 25 runs)", "=" * 78]
    allkeys = [k for k, _ in KEYS] + \
              [f"{p}_{m}_{t}" for p in ("g", "r") for m in THRM for t in THR]
    for key in allkeys:
        a, b = metric(SG, key), metric(BI, key)
        if not a or not b:
            continue
        da, db = st.describe(a), st.describe(b)
        cmp = st.compare2(a, b)
        fmt = "{:.4g}" if any(s in key for s in ("MAE", "MSE (cm²)", "Bias", "RMSE", "train", "infer")) else "{:.2f}"
        rowsT.append([key,
                      fmt.format(da["mean"]) + "±{:.2g}".format(da["std"]),
                      "[{:.3g},{:.3g}]".format(*da["ci95"]) if "ci95" in da else "",
                      fmt.format(db["mean"]) + "±{:.2g}".format(db["std"]),
                      "[{:.3g},{:.3g}]".format(*db["ci95"]) if "ci95" in db else "",
                      "[{:.3g},{:.3g}]".format(*cmp["diff_ci95"]) if "diff_ci95" in cmp else "",
                      st.fmt_p(cmp.get("welch_p")), st.fmt_p(cmp.get("mwu_p")),
                      "{:.2f}".format(cmp["cohens_d"]) if cmp.get("cohens_d") is not None else ""])
        rep.append(f"  {key:14s} SG={st.fmt_d(da, 4):64s}")
        rep.append(f"  {'':14s} BI={st.fmt_d(db, 4)}")
        rep.append(f"  {'':14s} Δ(SG-BI)={cmp.get('mean_diff', float('nan')):+.4g} "
                   f"CI95=[{cmp['diff_ci95'][0]:.4g},{cmp['diff_ci95'][1]:.4g}] "
                   f"Welch p={st.fmt_p(cmp.get('welch_p'))} MWU p={st.fmt_p(cmp.get('mwu_p'))} "
                   f"d={cmp.get('cohens_d')}")
    pl.write_table("study2_table", cols, rowsT,
                   "SG vs BI: mean$\\pm$std, bootstrap CI95, tests and effect size (25 runs).")

    # ---------- upscalers on their own (R2-V) ----------
    colsU = ["Metric", "Subgrid", "Bicubic"]
    rowsU = []
    repU = ["", "Upscalers on their own (test-set columns; validation of the SG hypotheses) [R2-V]",
            "-" * 70]
    for m in ("CSI",):
        for t in THR:
            for mod in ("sub", "bic"):
                pass
    for t in THR:
        for key_lab, mod in (("Subgrid", "sub"), ("Bicubic", "bic")):
            vals = metric(SG, f"g_CSI_{t}_{mod}")
            d = st.describe(vals)
            if "mean" in d:
                rowsU.append([f"CSI {THR_LBL[t]} (%) — {key_lab}", f"{d['mean']:.2f}±{d['std']:.2f}"])
                repU.append(f"  CSI {THR_LBL[t]:5s} {key_lab:8s}: {st.fmt_d(d, 3)}")
    # Upscaler MAE: only if the log separates the columns (none exist for MAE) -> CSI only
    pl.write_table("study2_upscalers", colsU + ["mean±std"], rowsU,
                   "Performance of the upscalers on their own (test set, identical in every run).")
    pl.write_stats("study2_stats", "\n".join(rep + repU) + "\n")
    print("study2_layer: OK")


if __name__ == "__main__":
    main()
