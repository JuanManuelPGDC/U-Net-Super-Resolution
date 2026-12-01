#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
common.py — loads results.csv and provides grouping helpers (no pandas).
"""
import csv, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BASE = "/e/project1/ehrtas/perezgarcadecarellan1/revision1"

ALPHA_ORDER = [0.0, 1e-4, 1e-3, 1e-2, 1e-1]
ALPHA_LBL = {0.0: "0.0", 1e-4: "0.0001", 1e-3: "0.001", 1e-2: "0.01", 1e-1: "0.1"}
LOSSES = ["MAE_CSI", "MAE_MSE", "MSE_CSI"]
THR = ["1mm", "1cm", "5cm", "10cm"]
THR_LBL = {"1mm": "1 mm", "1cm": "1 cm", "5cm": "5 cm", "10cm": "10 cm"}


def load():
    with open(os.path.join(HERE, "results.csv")) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, cast in (("alpha", float), ("try", int), ("chunk", int)):
            if r.get(k) not in (None, ""):
                try:
                    r[k] = cast(r[k])
                except ValueError:
                    pass
    return rows


def fnum(r, k):
    v = r.get(k, "")
    try:
        x = float(v)
        return x if np.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def sel(rows, **kw):
    out = rows
    for k, v in kw.items():
        if callable(v):
            out = [r for r in out if v(r.get(k))]
        elif isinstance(v, (list, tuple, set)):
            out = [r for r in out if r.get(k) in v]
        else:
            out = [r for r in out if r.get(k) == v]
    return out


def metric(rows, key):
    if any(t in key for t in ("_MAE", "_RMSE", "_Bias")):
        s = 100.0            # m -> cm
    elif "_MSE" in key:
        s = 1.0e4            # m^2 -> cm^2
    else:
        s = 1.0
    return [x * s for x in (fnum(r, key) for r in rows) if x is not None]


def by_alpha(rows, loss, key):
    """dict alpha -> list of values (for bands)."""
    sub = sel(rows, study=lambda s: s.startswith("study1"), group=loss)
    return {a: metric(sel(sub, alpha=a), key) for a in ALPHA_ORDER}
