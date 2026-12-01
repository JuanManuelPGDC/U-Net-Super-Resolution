#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
extract_results.py — parses ALL JUPITER logs and produces results.csv
(one row per run) + missing_runs.txt (expected runs without data).

Usage (on JUPITER, after loading Python/matplotlib):
    python3 extract_results.py [BASE_DIR]

Data source per study:
  study1  (loss)   : logs/1_loss_study/<CASE>_<try>-<jobid>.o        15 cases x 25
  study2  (layer)  : logs/2_layer_study/MAE_MSE_1e-2_<try>-*.o        BI
  study3  (datasz) : logs/3_data_size_study/{data_doubled,data_halved}
  study4  (PB)     : logs/4_partitioned_study/PB/MAE_MSE_1e-2_<try>-*.o
  study4  (PT)     : logs/4_partitioned_study/PT/chunk_N/... (try1) and
                     logs/pilot_coubicacion/chunk_N_try<T>_j*.log (T>=2)

Metrics extracted per run (prefix g_ = GLOBAL/test, r_ = REAL case):
  MAE, MSE, RMSE, Bias, MaskedMAE, MaskedMSE, VolErr  (UNet)
  CSI/F1/HR/FAR at 1mm, 1cm, 5cm, 10cm
  Subgrid and Bicubic (test only): MAE and CSI 1cm
Times: train_min (Total training time), infer_real_s (Real-case inference),
  ES_epoch, best_val_loss.
Multi-log rules (try with separate train + inference): metrics from the
newest log with >=2 MSE blocks; train/ES from the log that has them.
"""
import os, re, sys, csv, glob

BASE = sys.argv[1] if len(sys.argv) > 1 else \
    "/e/project1/ehrtas/perezgarcadecarellan1/revision1"

ALPHAS = ["0", "1e-4", "1e-3", "1e-2", "1e-1"]
ALPHA_VAL = {"0": 0.0, "1e-4": 1e-4, "1e-3": 1e-3, "1e-2": 1e-2, "1e-1": 1e-1}
THR_KEYS = {"0.001": "1mm", "0.01": "1cm", "0.05": "5cm", "0.1": "10cm"}
THR_ORDER = ["1mm", "1cm", "5cm", "10cm"]

RE_MSE   = re.compile(r"^(MSE):\s+(-?[\d.eE+-]+)", re.M)
RE_RMSE  = re.compile(r"^(RMSE):\s+(-?[\d.eE+-]+)", re.M)
RE_MAE   = re.compile(r"^(MAE):\s+(-?[\d.eE+-]+)", re.M)
RE_PIPE  = re.compile(
    r"^\s*(Loss \(Model Only\)|MSE|RMSE|MAE|Bias \(m\)|Masked MSE|Masked MAE|"
    r"Volume Rel Err \(%\))\s*\|\s*(-?[\d.eE+-]+)", re.M)
RE_THR   = re.compile(
    r"Threshold ([\d.]+)\s*m:\s*FAR=([\d.]+)%,\s*HIT=([\d.]+)%,\s*CSI=([\d.]+)%(?:,\s*F1=([\d.]+)%)?")
RE_TABROW = re.compile(
    r"^\s*(1 mm|1 cm|5 cm|10 cm)\s*\|\s*CSI:\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|"
    r"\s*F1:\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*HIT:\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|"
    r"\s*FAR:\s*([\d.]+)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)", re.M)
RE_TRAIN = re.compile(r"Total training time: ([\d.]+) seconds")
RE_ES    = re.compile(r"Early stopping triggered at epoch (\d+)")
RE_BESTV = re.compile(r"Best Val Loss: ([\d.eE+-]+)")
RE_INF   = re.compile(r"Real-case inference: ([\d.]+) s in total \(([0-9.eE-]+) s per instant, (\d+) instants\)")
REAL_MARK = "Making predictions for real case"


def parse_log(path):
    """Returns the dict of metrics from ONE log (None if there are no blocks)."""
    try:
        with open(path, errors="replace") as f:
            txt = f.read()
    except OSError:
        return None
    if RE_MSE.search(txt) is None and RE_PIPE.search(txt) is None:
        return None
    d = {}
    # ---- times ----
    m = RE_TRAIN.search(txt)
    if m: d["train_min"] = float(m.group(1)) / 60.0
    m = RE_ES.search(txt)
    if m: d["ES_epoch"] = int(m.group(1))
    bvs = RE_BESTV.findall(txt)
    if bvs: d["best_val_loss"] = float(bvs[-1])
    m = RE_INF.search(txt)
    if m:
        d["infer_real_s"] = float(m.group(1))
        d["infer_s_per_inst"] = float(m.group(2))
        d["infer_n_inst"] = int(m.group(3))
    # ---- split global / real ----
    i_real = txt.find(REAL_MARK)
    parts = {"g": txt[:i_real] if i_real > 0 else txt, "r": txt[i_real:] if i_real > 0 else ""}
    nblocks = len(RE_MSE.findall(txt)) + sum(1 for _ in RE_PIPE.finditer(txt)
                                             if True)  # approximate; the actual split decides
    d["_has_real"] = i_real > 0 and (RE_MSE.search(parts["r"]) or RE_PIPE.search(parts["r"]))
    for pre, seg in parts.items():
        if not seg:
            continue
        # scalars in pipe-table format (UNet = 1st column)
        for m in RE_PIPE.finditer(seg):
            key, val = m.group(1), float(m.group(2))
            kmap = {"Loss (Model Only)": "Loss", "Bias (m)": "Bias",
                    "Masked MSE": "MaskedMSE", "Masked MAE": "MaskedMAE",
                    "Volume Rel Err (%)": "VolErr"}
            d[f"{pre}_{kmap.get(key, key)}"] = val
        # colon-format scalars (REAL block)
        for rx, name in ((RE_MSE, "MSE"), (RE_RMSE, "RMSE"), (RE_MAE, "MAE")):
            mm = rx.search(seg)
            if mm:
                d[f"{pre}_{name}"] = float(mm.group(2))
        # per-threshold table (test format): columns UNet | Subgrid | Bicubic
        # groups: 2-4 CSI(unet,sub,bic), 5-7 F1, 8-10 HIT, 11-13 FAR
        for m in RE_TABROW.finditer(seg):
            thr = {"1 mm": "1mm", "1 cm": "1cm", "5 cm": "5cm", "10 cm": "10cm"}[m.group(1)]
            d[f"{pre}_CSI_{thr}"] = float(m.group(2))
            d[f"{pre}_F1_{thr}"]  = float(m.group(5))
            d[f"{pre}_HR_{thr}"]  = float(m.group(8))
            d[f"{pre}_FAR_{thr}"] = float(m.group(11))
            if pre == "g":  # Subgrid/Bicubic columns
                d[f"{pre}_CSI_{thr}_sub"] = float(m.group(3))
                d[f"{pre}_CSI_{thr}_bic"] = float(m.group(4))
                d[f"{pre}_F1_{thr}_sub"]  = float(m.group(6))
                d[f"{pre}_F1_{thr}_bic"]  = float(m.group(7))
                d[f"{pre}_HR_{thr}_sub"]  = float(m.group(9))
                d[f"{pre}_HR_{thr}_bic"]  = float(m.group(10))
                d[f"{pre}_FAR_{thr}_sub"] = float(m.group(12))
                d[f"{pre}_FAR_{thr}_bic"] = float(m.group(13))
        # Threshold lines (REAL format): FAR, HIT, CSI, F1
        for m in RE_THR.finditer(seg):
            thr = THR_KEYS.get(m.group(1))
            if not thr:
                continue
            d[f"{pre}_CSI_{thr}"] = float(m.group(4))
            d[f"{pre}_HR_{thr}"]  = float(m.group(3))
            d[f"{pre}_FAR_{thr}"] = float(m.group(2))
            if m.group(5):
                d[f"{pre}_F1_{thr}"] = float(m.group(5))
    # MAE/RMSE/MSE in pipe format already covered above; fill in the colon format of the GLOBAL block
    return d


def merge_logs(logs):
    """Multi-log run: metrics from the best log (the one with the real block), times from any."""
    parsed = [(p, parse_log(p)) for p in logs]
    parsed = [(p, d) for p, d in parsed if d]
    if not parsed:
        return None
    # prefer logs with a real block and more metrics
    def score(pd):
        p, d = pd
        return (1 if d.get("_has_real") else 0, len(d), os.path.getmtime(p))
    parsed.sort(key=score, reverse=True)
    out = dict(parsed[0][1])
    for p, d in parsed[1:]:
        for k in ("train_min", "ES_epoch", "best_val_loss"):
            if k not in out and k in d:
                out[k] = d[k]
    out.pop("_has_real", None)
    return out


def logs_for(study_dir, case, tryn):
    pats = [os.path.join(BASE, "logs", study_dir, f"{case}_{tryn}-*.o"),
            os.path.join(BASE, "logs", study_dir, f"{case}_{tryn}_*-*.o")]
    files = []
    for p in pats:
        files.extend(glob.glob(p))
    return sorted(set(files))


def pt_logs(chunk, tryn):
    files = []
    if tryn == 1:
        d = os.path.join(BASE, "logs", "4_partitioned_study", "PT", f"chunk_{chunk}")
        files.extend(glob.glob(os.path.join(d, f"chunk_{chunk}_MAE_MSE_1e-2_1-*.o")))
        files.extend(glob.glob(os.path.join(d, f"MAE_MSE_1e-2_1-*.o")))
        files.extend(glob.glob(os.path.join(d, f"*MAE_MSE_1e-2_1*.o")))
    else:
        files.extend(glob.glob(os.path.join(BASE, "logs", "pilot_coubicacion",
                                            f"chunk_{chunk}_try{tryn}_j*.log")))
    return sorted(set(files))


def main():
    rows, missing = [], []
    ntry = 25

    def add(study, group, case, alpha, tryn, chunk, logs):
        if not logs:
            missing.append((study, case, tryn, chunk))
            return
        d = merge_logs(logs)
        if not d or ("g_MSE" not in d and "g_MAE" not in d):
            missing.append((study, case, tryn, chunk))
            return
        row = {"study": study, "group": group, "case": case,
               "alpha": alpha, "try": tryn, "chunk": chunk}
        row.update(d)
        rows.append(row)

    # ---- study1: loss (15 configs) ----
    for loss in ("MAE_CSI", "MAE_MSE", "MSE_CSI"):
        for a in ALPHAS:
            case = f"{loss}_{a}"
            for t in range(1, ntry + 1):
                add("study1", loss, case, ALPHA_VAL[a], t, "",
                    logs_for("1_loss_study", case, t))
    # ---- study2: layer BI ----
    for t in range(1, ntry + 1):
        add("study2", "BI", "MAE_MSE_1e-2", 1e-2, t, "",
            logs_for("2_layer_study", "MAE_MSE_1e-2", t))
    # FS reference = study1 MAE_MSE_1e-2 (SG) -> study2 group SG
    for t in range(1, ntry + 1):
        add("study2", "SG", "MAE_MSE_1e-2", 1e-2, t, "",
            logs_for("1_loss_study", "MAE_MSE_1e-2", t))
    # ---- study3: data size ----
    for lbl, sd in (("Many", "3_data_size_study/data_doubled"),
                    ("Few", "3_data_size_study/data_halved")):
        for t in range(1, ntry + 1):
            add("study3", lbl, "MAE_MSE_1e-2", 1e-2, t, "", logs_for(sd, "MAE_MSE_1e-2", t))
    for t in range(1, ntry + 1):
        add("study3", "Medium", "MAE_MSE_1e-2", 1e-2, t, "",
            logs_for("1_loss_study", "MAE_MSE_1e-2", t))
    # ---- study4: approaches ----
    for t in range(1, ntry + 1):
        add("study4", "FS", "MAE_MSE_1e-2", 1e-2, t, "",
            logs_for("1_loss_study", "MAE_MSE_1e-2", t))
    for t in range(1, ntry + 1):
        add("study4", "PB", "MAE_MSE_1e-2", 1e-2, t, "",
            logs_for("4_partitioned_study/PB", "MAE_MSE_1e-2", t))
    for ch in range(1, 43):
        for t in range(1, ntry + 1):
            add("study4", "PT", "MAE_MSE_1e-2", 1e-2, t, ch, pt_logs(ch, t))

    # ---- CSV ----
    allkeys = set()
    for r in rows:
        allkeys.update(r.keys())
    base_cols = ["study", "group", "case", "alpha", "try", "chunk",
                 "train_min", "infer_real_s", "infer_s_per_inst", "infer_n_inst",
                 "ES_epoch", "best_val_loss"]
    metrc = sorted(k for k in allkeys if k not in base_cols)
    cols = base_cols + metrc
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"results.csv: {len(rows)} runs, {len(cols)} columns -> {out}")

    # ---- missing ----
    rep = os.path.join(os.path.dirname(os.path.abspath(__file__)), "missing_runs.txt")
    with open(rep, "w") as f:
        if not missing:
            f.write("No missing runs: all expected configurations have data.\n")
        else:
            f.write("Expected runs WITHOUT data (review/re-run them):\n")
            for m in missing:
                f.write(f"  study={m[0]} case={m[1]} try={m[2]} chunk={m[3]}\n")
    print(f"missing_runs.txt: {len(missing)} missing")
    # summary by group
    from collections import Counter
    cnt = Counter((r["study"], r["group"]) for r in rows)
    for k in sorted(cnt):
        print(f"  {k[0]:8s} {k[1]:8s}: {cnt[k]} runs")


if __name__ == "__main__":
    main()
