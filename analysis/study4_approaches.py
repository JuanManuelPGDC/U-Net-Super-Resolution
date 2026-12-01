#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
study4_approaches.py — Spatial strategies FS/PB/PT. v3

New in v3:
  - PT training time in THREE notions:
      * per-chunk model  : mean of the 42 models (min/model),
      * aggregate        : sum of the 42 times (equivalent to training them
                           sequentially on a single node; previously the only figure),
      * deployed         : NODE time actually spent per try
                           (7 packer rounds K=6 with MPS co-location,
                           parsed from logs/pilot_coubicacion/pilot-*.out).
    PT time statistics over tries 3-25 (uniform packer protocol;
    try 1 = 42 solo jobs, try 2 = experimental pilot with mixed K).

New in v2:
  - PT training time = TOTAL per domain (sum of the 42 models per try).
  - PT/PB inference = domain total (per-model x 42 for PT).
  - Temporal CSI(t)/MAE(t) curves: PB and PT with EXACT per-timestep
    aggregation summing TP/FP/FN from the detailed files (real domain), no
    new inference; FS direct (already at domain level).
  - New figures study4_thr_<M>_<g|r>: threshold sensitivity per approach
    (PT: chunk-mean curve per threshold, like FS and PB).

PT pooled: CSI/HR/FAR with TP+FP+FN summed; F1 = 2TP/(2TP+FP+FN); mean MAE.
"""
import os, sys, glob, re
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load, sel, metric, BASE
import statlib as st
import plotlib as pl

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outputs")
pl.set_outdirs(OUT)

GROUPS = ["FS", "PB", "PT"]
FULL = {"FS": "Full-scale", "PB": "Patch-based", "PT": "Partitioned"}   # in axes and legends
NCHUNK = 42
KEYS = [("infer_real_s", "Real-case inference (s, whole domain)"),
        ("g_Bias", pl.ylab("Bias", "cm", "g")), ("g_VolErr", pl.ylab("VolErr", "%", "g"))] + \
       [(f"{p}_{k}", pl.ylab(n, u, p))
        for p in ("g", "r") for k, n, u in (("MAE", "MAE", "cm"), ("MSE", "MSE", "cm²"),
                                            ("RMSE", "RMSE", "cm")) if not (p == "g" and k == "MSE")]
RE_DET = re.compile(r"^\s*(\d+)\s+([\d.eE+-]+)\s+([\d.eE+-]+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s*$")
RE_PACK_TRY = re.compile(r"\[packer\] MPS VERIFICADO\. Try (\d+) \| chunks: ([\d ]+)")
RE_PACK_MIN = re.compile(r"\[packer\] Terminado en (\d+) min")

# Tries with the uniform packer protocol (7 rounds x 6 chunks, MPS K=6).
# try 1 = 42 solo jobs (no co-location); try 2 = pilot (mixed naive/K12/K6).
PT_TIME_TRIES = list(range(3, 26))


def detailed_files(group, tryn):
    if group == "FS":
        return sorted(glob.glob(os.path.join(
            BASE, "results/1_loss_study",
            f"MAE_MSE_1e-2_{tryn}_RealCase_detailed_metrics_per_image.txt")))
    if group == "PB":
        return sorted(glob.glob(os.path.join(
            BASE, "results/4_partitioned_study/PB",
            f"MAE_MSE_1e-2_{tryn}_RealCase_detailed_metrics_per_image.txt")))
    files = []
    for ch in range(1, NCHUNK + 1):
        files.extend(sorted(glob.glob(os.path.join(
            BASE, "results/4_partitioned_study/PT", f"chunk_{ch}",
            f"MAE_MSE_1e-2_{tryn}_RealCase_detailed_metrics_per_image.txt"))))
    return files


def read_detailed(path):
    t, mae, csi, tp, fp, fn = [], [], [], [], [], []
    with open(path) as f:
        for line in f:
            m = RE_DET.match(line)
            if m:
                t.append(int(m.group(1))); mae.append(float(m.group(2)))
                csi.append(float(m.group(3)))
                tp.append(int(m.group(4))); fp.append(int(m.group(6))); fn.append(int(m.group(7)))
    return (np.array(t), np.array(mae), np.array(csi),
            np.array(tp), np.array(fp), np.array(fn))


def pt_pooled(tryn):
    TP = FP = FN = 0
    maes = []
    for ch in range(1, NCHUNK + 1):
        fs = [p for p in detailed_files("PT", tryn) if f"/chunk_{ch}/" in p]
        if not fs:
            return None
        _, mae, _, tp, fp, fn = read_detailed(fs[0])
        TP += int(tp.sum()); FP += int(fp.sum()); FN += int(fn.sum())
        maes.append(mae.mean())
    eps = 1e-12
    return {"r_CSI": 100.0 * TP / (TP + FP + FN + eps),
            "r_F1": 100.0 * 2 * TP / (2 * TP + FP + FN + eps),
            "r_HR": 100.0 * TP / (TP + FN + eps),
            "r_FAR": 100.0 * FP / (TP + FP + eps),
            "r_MAE": 100.0 * float(np.mean(maes))}


def temporal_series(group, tryn):
    """CSI(t)/MAE(t) EXACT at domain level (pooling of TP/FP/FN per timestep).
    PB: 10080 rows -> t = idx//42; PT: 42 files of 240 rows; FS: 240 rows."""
    if group == "FS":
        files = detailed_files("FS", tryn)
        if not files:
            return None
        t, mae, _, tp, fp, fn = read_detailed(files[0])
        if len(t) != 240:
            return None
        return mae, tp, fp, fn
    TP = np.zeros(240); FP = np.zeros(240); FN = np.zeros(240)
    MAE = np.zeros(240); CNT = np.zeros(240)
    if group == "PB":
        files = detailed_files("PB", tryn)
        if not files:
            return None
        t, mae, _, tp, fp, fn = read_detailed(files[0])
        n = len(t)
        if n != 240 * NCHUNK:
            return None
        idx = np.arange(n) // NCHUNK
        for k in range(240):
            sel_k = idx == k
            TP[k] += tp[sel_k].sum(); FP[k] += fp[sel_k].sum(); FN[k] += fn[sel_k].sum()
            MAE[k] += mae[sel_k].mean(); CNT[k] += 1
    else:  # PT
        files = detailed_files("PT", tryn)
        if len(files) != NCHUNK:
            return None
        for p in files:
            t, mae, _, tp, fp, fn = read_detailed(p)
            if len(t) != 240:
                return None
            TP += tp; FP += fp; FN += fn
            MAE += mae; CNT += 1
    mae = MAE / np.maximum(CNT, 1)
    return mae, TP, FP, FN


def pt_deployed():
    """Deployed node time per try (min): sum of the per-round completion lines
    (matched by RE_PACK_MIN) over complete packer rounds (7 rounds covering
    the 42 chunks). Returns {try: min}. By construction it excludes
    incomplete/pilot tries."""
    acc = {}
    for f in sorted(glob.glob(os.path.join(BASE, "logs/pilot_coubicacion/pilot-*.out"))):
        try:
            txt = open(f, errors="ignore").read()
        except OSError:
            continue
        m = RE_PACK_TRY.search(txt)
        if not m:
            continue
        mm = RE_PACK_MIN.search(txt)
        if not mm:
            continue
        t = int(m.group(1))
        d = acc.setdefault(t, {"min": 0.0, "rondas": 0, "chunks": set()})
        d["min"] += float(mm.group(1))
        d["rondas"] += 1
        d["chunks"].update(int(c) for c in m.group(2).split())
    return {t: d["min"] for t, d in acc.items()
            if d["rondas"] == 7 and len(d["chunks"]) == NCHUNK}


def main():
    rows = load()
    s4 = sel(rows, study="study4")
    G = {g: sel(s4, group=g) for g in GROUPS}
    print({g: len(v) for g, v in G.items()})

    print("  computing PT pooled (domain level)...")
    pt_pool = {}
    for t in range(1, 26):
        r = pt_pooled(t)
        if r:
            pt_pool[t] = r
    print(f"  PT pooled: {len(pt_pool)}/25 tries")

    def per_try(group, key):
        """List with one value per try (1..25)."""
        out = []
        for t in range(1, 26):
            sub = sel(G[group], **{"try": t})
            vv = metric(sub, key)
            out.append(np.mean(vv) if vv else np.nan)
        return [v for v in out if np.isfinite(v)]

    def vals(group, key):
        """Series per try with domain-level aggregation for times."""
        if group in ("FS", "PB"):
            return metric(G[group], key)
        # PT: domain total; train_min only with packer-protocol tries
        tries = PT_TIME_TRIES if key == "train_min" else range(1, 26)
        per = []
        for t in tries:
            sub = sel(G["PT"], **{"try": t})
            vv = metric(sub, key)
            if vv:
                per.append(np.mean(vv) * NCHUNK if key in ("train_min", "infer_real_s")
                           else np.mean(vv))
        return per

    # ---------- tabla comparativa ----------
    hdr = ["Quantity", "FS", "PB", "PT (chunk-mean)", "PT (domain pooled)", "KW p", "Holm pairwise"]
    rowsT, rep = [], ["STUDY 4 — SPATIAL STRATEGIES (FS/PB/PT; 25 tries)", "=" * 78,
                      "PT: 'chunk-mean' = mean of the metrics of the 42 models (paper criterion);",
                      "    'domain pooled' = CSI/HR/FAR with TP+FP+FN summed and mean MAE (exact).",
                      "    PT TRAIN/INFER = DOMAIN total (per-model x 42).", ""]
    samples_by_key, ylab_by_key = {}, {}
    for key, ylab in KEYS + [(f"r_{m}", pl.ylab(m, "%", "r", "1cm")) for m in ("CSI", "F1", "HR", "FAR")]:
        if key in ("r_CSI", "r_F1", "r_HR", "r_FAR"):
            base = key[2:]
            sf = metric(G["FS"], f"r_{base}_1cm")
            sp = metric(G["PB"], f"r_{base}_1cm")
            spt = per_try("PT", f"r_{base}_1cm")
            pooled = [pt_pool[t][f"r_{base}"] for t in sorted(pt_pool)] if pt_pool else []
            lbl = ylab
        else:
            sf, sp = vals("FS", key), vals("PB", key)
            spt = vals("PT", key)
            pooled = []
            lbl = ylab
        samples_by_key[key] = (sf, sp, spt); ylab_by_key[key] = lbl
        kw = st.compare_k([sf, sp, spt])
        pairs = st.pairwise_holm([sf, sp, spt], GROUPS)
        ptxt = "; ".join(f"{p['a']}-{p['b']}: {st.fmt_p(p['p_holm'])}{st.star(p['p_holm'])}" for p in pairs)

        def c(v):
            d = st.describe(v)
            return "{:.4g}±{:.2g}".format(d["mean"], d["std"]) if "mean" in d else "n/a"
        pool_str = c(pooled) if pooled else "—"
        rowsT.append([lbl, c(sf), c(sp), c(spt), pool_str, st.fmt_p(kw.get("kw_p")), ptxt])
        rep.append(f"  {lbl:34s} FS={c(sf):26s} PB={c(sp):26s} PT={c(spt):26s} pooled={pool_str}")
        rep.append(f"  {'':36s}KW p={st.fmt_p(kw.get('kw_p'))} | {ptxt}")
    # ---------- NEW v3: PT training time in three notions ----------
    # deployed = node minutes actually used per try (7 packer rounds K=6 + MPS)
    dep = pt_deployed()
    dep_tries = sorted(dep)
    dep_v = [dep[t] for t in dep_tries]
    # aggregate = sum of the 42 training times (packer protocol)
    agg_v = []
    for t in dep_tries:
        vv = metric(sel(G["PT"], **{"try": t}), "train_min")
        if vv:
            agg_v.append(np.mean(vv) * NCHUNK)
    chunk_v = [a / NCHUNK for a in agg_v]
    # reference: try 1 (42 solo jobs, no co-location)
    v1 = metric(sel(G["PT"], **{"try": 1}), "train_min")
    solo1 = np.mean(v1) * NCHUNK if v1 else float("nan")
    sf_t, sp_t = metric(G["FS"], "train_min"), metric(G["PB"], "train_min")

    def _c(v):
        d = st.describe(v)
        return "{:.4g}±{:.2g}".format(d["mean"], d["std"]) if "mean" in d else "n/a"

    kw_t = st.compare_k([sf_t, sp_t, dep_v])
    pairs_t = st.pairwise_holm([sf_t, sp_t, dep_v], GROUPS)
    pt_t = "; ".join(f"{p['a']}-{p['b']}: {st.fmt_p(p['p_holm'])}{st.star(p['p_holm'])}" for p in pairs_t)
    rowsT.append(["Training time (min/try, node wall-clock)", _c(sf_t), _c(sp_t), _c(dep_v), "—",
                  st.fmt_p(kw_t.get("kw_p")), pt_t])
    rowsT.append(["PT train time (min, aggregate Σ42 chunk models)", "—", "—", _c(agg_v), "—", "", ""])
    rowsT.append(["PT train time (min, per chunk model)", "—", "—", _c(chunk_v), "—", "", ""])
    samples_by_key["train_min"] = (sf_t, sp_t, dep_v)
    ylab_by_key["train_min"] = "Training time (min)"
    rep += ["", "PT TRAINING TIME — three notions "
            f"(tries {dep_tries[0]}-{dep_tries[-1]}, n={len(dep_tries)}, packer protocol K=6+MPS):",
            f"  PT per-chunk model : {_c(chunk_v)} min   (cost of training 1 chunk model)",
            f"  PT aggregate Σ42   : {_c(agg_v)} min   (sum of the 42 times; sequential on 1 node)",
            f"  PT deployed        : {_c(dep_v)} min = {_c([v/60 for v in dep_v])} node-h "
            "(7 rounds x ~21 min, 6 chunks co-located per node)",
            f"  Reference try 1 (42 solo jobs, no co-location): {solo1:.0f} min "
            f"({solo1/60:.1f} node-h) -> saving from co-location: {solo1/np.mean(dep_v):.1f}x",
            "  (Verified with sacct: 2.58±0.12 node-h/try billed incl. startup; the 'deployed'",
            "   minutes come from the logs and exclude ~1 min/round of setup.)",
            f"  try 2 excluded from the time statistics (pilot: mixed naive/K12/K6).",
            ""]
    rep.append(f"  Training time wall-clock  FS={_c(sf_t):24s} PB={_c(sp_t):24s} "
               f"PT(deployed)={_c(dep_v)}  KW p={st.fmt_p(kw_t.get('kw_p'))} | {pt_t}")

    # figure: (a) wall-clock per try FS/PB/PT-deployed; (b) PT cost notions
    fig, (axa, axb) = plt.subplots(1, 2, figsize=(12.2, 4.9))
    ret_a = pl.grouped_boxplot(axa, [sf_t, sp_t, dep_v],
                               [FULL["FS"], FULL["PB"], FULL["PT"] + "\n(deployed)"],
                               [pl.COL_GROUP[g] for g in GROUPS],
                               "Node wall-clock per try (min)", None)
    names = ["Per chunk\nmodel", "Deployed\n(MPS)", "Aggregate\n(Σ 42 models)"]
    means = [np.mean(chunk_v), np.mean(dep_v), np.mean(agg_v)]
    errs = [np.std(chunk_v, ddof=1), np.std(dep_v, ddof=1), np.std(agg_v, ddof=1)]
    bars = axb.bar(names, means, yerr=errs, capsize=5,
                   color=pl.COL_GROUP["PT"], edgecolor=pl.COL_GROUP["PT"], width=0.62)
    for b, a in zip(bars, (0.35, 0.85, 0.55)):
        b.set_alpha(a)
    for b, m, e in zip(bars, means, errs):
        axb.text(b.get_x() + b.get_width() / 2, m + e + 12, f"{m:.0f}",
                 ha="center", fontsize=plt.rcParams["xtick.labelsize"])
    if np.isfinite(solo1):
        axb.axhline(solo1, ls="--", lw=1.6, color="0.35")
        axb.text(0.03, solo1 + 10, f"try 1, no co-location: {solo1:.0f}",
                 transform=axb.get_yaxis_transform(), ha="left", va="bottom",
                 fontsize=plt.rcParams["legend.fontsize"], color="0.25")
    axb.set_ylabel("Training time (min)")
    axb.set_ylim(0, max(max(agg_v), solo1) * 1.14)
    axb.grid(axis="y", alpha=0.3)
    pl.box_dots(axa, *ret_a, on=True)
    pl.save(fig, "study4_train_time")
    pl.save_box(fig, "study4_train_time", axa, *ret_a)
    rowsT.append(["Parameters", "8,049,161", "8,049,161", "8,049,161 x 42", "—", "", ""])
    pl.write_table("study4_table", hdr, rowsT,
                   "FS/PB/PT: mean$\\pm$std over 25 tries. PT in both aggregations; "
                   "PT train/infer as domain totals. PT training times: "
                   "tries 3-25 (packer protocol K=6 with MPS co-location): "
                   "'node wall-clock' = node minutes actually spent per try; "
                   "'aggregate' = sum of the 42 training times; "
                   "'per chunk model' = mean per model. try 2 excluded from times "
                   "(pilot with mixed protocol).")
    pl.write_stats("study4_stats", "\n".join(rep) + "\n")

    # ---------- boxplots ----------
    for key, (sf, sp, spt) in samples_by_key.items():
        fig, ax = plt.subplots(figsize=(5.6, 4.8))
        ret = pl.grouped_boxplot(ax, [sf, sp, spt], [FULL[g] for g in GROUPS],
                                 [pl.COL_GROUP[g] for g in GROUPS], ylab_by_key[key], None)
        # as in the other studies: the threshold goes in the name only for the extent metrics
        suf = "_1cm" if key in ("r_CSI", "r_F1", "r_HR", "r_FAR") else ""
        pl.save_box(fig, "study4_" + key + suf, ax, *ret)

    # ---------- Test set + Real case mixes (same color per approach) ----------
    def mix(base, unit, thr=None):
        sfx = f"_{thr}" if thr else ""
        vg = [vals(g, f"g_{base}{sfx}") for g in GROUPS]
        vr = [vals(g, f"r_{base}{sfx}") for g in GROUPS]
        if not (any(vg) and any(vr)):
            return
        fig, ax = plt.subplots(figsize=(5.6, 4.8))     # same size as the standard boxplots
        ret = pl.mix_boxplot(ax, vg, vr, [FULL[g] for g in GROUPS],
                             [pl.COL_GROUP[g] for g in GROUPS],
                             pl.ylab(base, unit, None, thr))
        pl.save_mix_box(fig, f"study4_{base}{sfx}_mix", ax, *ret)

    for base, unit in (("MAE", "cm"), ("MSE", "cm²"), ("RMSE", "cm")):
        mix(base, unit)
    for m in ("CSI", "F1", "HR", "FAR"):
        mix(m, "%", "1cm")

    # ---------- NEW: threshold sensitivity ----------
    for m in ("CSI", "F1", "HR", "FAR"):
        for pre, plabel in (("g", "Test set"), ("r", "Real case")):
            groups = {}
            for g in ("FS", "PB"):
                groups[g] = {t: metric(G[g], f"{pre}_{m}_{t}") for t in pl.THR_ORDER}
            # PT: chunk-mean per threshold (per-try mean of the mean of the 42 chunks)
            ptg = {t: per_try("PT", f"{pre}_{m}_{t}") for t in pl.THR_ORDER}
            if any(ptg.values()):
                groups["PT"] = ptg
            if not groups:
                continue
            fig, ax = plt.subplots(figsize=(6.6, 4.9))
            pl.thr_curve_ax(ax, groups, pl.THR_ORDER, m, lambda g: pl.COL_GROUP.get(g, "0.4"),
                            ylabel=pl.ylab(m, "%", pre), names=FULL)
            ax.legend()
            pl.save(fig, f"study4_thr_{m}_{pre}")

    # ---------- temporal curves (exact pooling) ----------
    print("  temporal curves with exact TP/FP/FN pooling (reads the detailed files)...")
    pooled = {}
    for g in GROUPS:
        for tt in range(1, 26):
            s = temporal_series(g, tt)
            if s is not None:
                pooled[(g, tt)] = s

    def pct(s, kind):
        _, tp, fp, fn = s
        eps = 1e-12
        if kind == "CSI":
            return 100.0 * tp / (tp + fp + fn + eps)
        if kind == "HR":
            return 100.0 * tp / (tp + fn + eps)
        if kind == "FAR":
            return 100.0 * fp / (tp + fp + eps)
        return 100.0 * 2 * tp / (2 * tp + fp + fn + eps)   # F1

    def plot_temporal(name, ylabel, get, is_pct):
        fig, ax = plt.subplots(figsize=(11.0, 4.0))   # height 4.0: the 19.5 pt y-label needs more room
        lo, hi = np.inf, -np.inf
        for g in GROUPS:
            curves = [c for c in (get(g, tt) for tt in range(1, 26)) if c is not None]
            if not curves:
                continue
            M = np.vstack(curves)
            mc, sd = M.mean(axis=0), M.std(axis=0)
            xh = np.arange(1, M.shape[1] + 1) / 2.0
            ax.fill_between(xh, mc - sd, mc + sd, color=pl.COL_GROUP[g], alpha=0.25, lw=0)
            ax.plot(xh, mc, color=pl.COL_GROUP[g], lw=2, marker="o", ms=3,
                    markevery=2, label=FULL[g])
            lo = min(lo, float(np.min(mc - sd))); hi = max(hi, float(np.max(mc + sd)))
        if not np.isfinite(lo):
            plt.close(fig); return
        ax.set_xlabel("Simulation time (h)"); ax.set_ylabel(ylabel)
        ax.set_xlim(0, 120)
        ax.set_xticks(np.arange(0, 121, 10))
        ax.minorticks_on()
        if is_pct:
            # % axis: numbers ONLY every 10 (10 to 90; 100 only if the data get close)
            y0 = lo - 1.0
            top = max(hi + 1.0, 91.0)
            if hi >= 95.0:
                top = max(hi + 1.0, 100.5)
            ax.set_ylim(y0, top)
            ax.set_yticks([v for v in range(10, 101, 10) if y0 <= v <= top])
            ax.yaxis.set_minor_locator(MultipleLocator(5))   # ticks every 5, unlabeled
            fine = np.arange(np.ceil(y0), top, 1.0)           # fine grid every 1 unit
            ax.hlines(fine[fine % 5 != 0], 0, 120, colors=plt.rcParams["grid.color"],
                      linestyles=":", lw=0.5, alpha=0.25, zorder=0.5)
            print(f"  [temporal] {name}: band [{lo:.1f}, {hi:.1f}] -> axis [{y0:.1f}, {top:.1f}]")
        ax.grid(which="major", alpha=0.55, lw=0.6)
        ax.grid(which="minor", alpha=0.25, ls=":", lw=0.5)
        if is_pct:
            ax.grid(which="minor", axis="y", alpha=0.40, ls=":", lw=0.5)
        ax.legend()
        pl.save(fig, f"study4_temporal_{name}")

    for kind in ("CSI", "HR", "F1", "FAR"):
        plot_temporal(kind, pl.ylab(kind, "%", "r", "1cm"),
                      lambda g, tt, k=kind: (pct(pooled[(g, tt)], k) if (g, tt) in pooled else None),
                      is_pct=True)
    plot_temporal("MAE", pl.ylab("MAE", "cm", "r"),
                  lambda g, tt: (100.0 * pooled[(g, tt)][0] if (g, tt) in pooled else None),
                  is_pct=False)

    print("study4_approaches: OK")


if __name__ == "__main__":
    main()
