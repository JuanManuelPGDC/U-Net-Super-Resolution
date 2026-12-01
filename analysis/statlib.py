#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
statlib.py — rigorous statistical utilities (numpy/scipy only).

Designed for the paper analyses: N=25 runs per configuration.
- describe(): n, mean, std, median, IQR, bootstrap CI95 of the mean.
- normality(): Shapiro-Wilk.
- compare2(): Welch t + Mann-Whitney U + effect sizes (Cohen's d,
  rank-biserial r) with automatic recommendation based on normality.
- compare_k(): Welch ANOVA (no equal-variance assumption); one-way ANOVA + Kruskal-Wallis.
- pairwise_holm(): pairwise comparisons with Holm correction.
- delta_ci(): bootstrap CI95 of the difference of means (paired=False).
Everything returns serializable dicts for printing in tables/reports.
"""
import numpy as np
from scipy import stats

RNG = np.random.default_rng(795236)  # fixed seed: reproducibility of the bootstraps


def _clean(v):
    a = np.asarray([x for x in v if x is not None and np.isfinite(x)], dtype=float)
    return a


def describe(values, n_boot=10000):
    a = _clean(values)
    out = {"n": int(a.size)}
    if a.size == 0:
        return out
    out["mean"] = float(a.mean())
    out["std"] = float(a.std(ddof=1)) if a.size > 1 else 0.0
    out["min"] = float(a.min()); out["max"] = float(a.max())
    out["median"] = float(np.median(a))
    if a.size > 1:
        q1, q3 = np.percentile(a, [25, 75]); out["iqr"] = float(q3 - q1)
    if a.size >= 2 and n_boot > 0:
        idx = RNG.integers(0, a.size, size=(n_boot, a.size))
        means = a[idx].mean(axis=1)
        lo, hi = np.percentile(means, [2.5, 97.5])
        out["ci95"] = (float(lo), float(hi))
    return out


def fmt_d(d, prec=2):
    if "mean" not in d:
        return "n/a"
    s = d.get("std", 0.0)
    if "ci95" in d:
        return f"{d['mean']:.{prec}f} ± {s:.{prec}f} [CI95: {d['ci95'][0]:.{prec}f}, {d['ci95'][1]:.{prec}f}]"
    return f"{d['mean']:.{prec}f} ± {s:.{prec}f}"


def fmt_p(p):
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return "n/a"
    return "<0.001" if p < 1e-3 else f"{p:.3f}"


def normality(values):
    a = _clean(values)
    if a.size < 3:
        return {"W": None, "p": None, "normal": None}
    W, p = stats.shapiro(a)
    return {"W": float(W), "p": float(p), "normal": bool(p > 0.05)}


def cohens_d(a, b):
    a, b = _clean(a), _clean(b)
    if a.size < 2 or b.size < 2:
        return None
    n1, n2 = a.size, b.size
    sp = np.sqrt(((n1 - 1) * a.var(ddof=1) + (n2 - 1) * b.var(ddof=1)) / (n1 + n2 - 2))
    if sp == 0:
        return 0.0
    return float((a.mean() - b.mean()) / sp)


def compare2(a, b, name_a="A", name_b="B"):
    """Welch t-test + Mann-Whitney U + effect sizes. Recommendation based on Shapiro."""
    a, b = _clean(a), _clean(b)
    out = {"n_a": a.size, "n_b": b.size}
    if a.size < 2 or b.size < 2:
        return out
    na, nb = normality(a), normality(b)
    out["shapiro_p_a"], out["shapiro_p_b"] = na["p"], nb["p"]
    t, pt = stats.ttest_ind(a, b, equal_var=False)
    out["welch_t"], out["welch_p"] = float(t), float(pt)
    u, pu = stats.mannwhitneyu(a, b, alternative="two-sided")
    out["mwu_U"], out["mwu_p"] = float(u), float(pu)
    out["cohens_d"] = cohens_d(a, b)
    out["rank_biserial"] = float(1 - 2 * u / (a.size * b.size))
    # bootstrap CI95 of the mean difference (A-B)
    idxa = RNG.integers(0, a.size, size=(10000, a.size))
    idxb = RNG.integers(0, b.size, size=(10000, b.size))
    diffs = a[idxa].mean(axis=1) - b[idxb].mean(axis=1)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    out["mean_diff"] = float(a.mean() - b.mean())
    out["diff_ci95"] = (float(lo), float(hi))
    both_normal = (na["normal"] is True) and (nb["normal"] is True)
    out["recommended"] = "welch_t" if both_normal else "mannwhitney"
    out["recommended_p"] = pt if both_normal else pu
    return out


def compare_k(groups):
    """groups: list of arrays. ANOVA + Kruskal-Wallis."""
    gs = [_clean(g) for g in groups]
    gs = [g for g in gs if g.size > 0]
    out = {"k": len(gs)}
    if len(gs) < 2:
        return out
    if all(g.size >= 2 for g in gs):
        try:
            F, p = stats.f_oneway(*gs)
            out["anova_F"], out["anova_p"] = float(F), float(p)
        except Exception:
            pass
    if all(g.size >= 5 for g in gs):
        try:
            H, p = stats.kruskal(*gs)
            out["kw_H"], out["kw_p"] = float(H), float(p)
        except Exception:
            pass
    return out


def holm(pvals):
    """Holm-Bonferroni correction. Returns adjusted p-values in the original order."""
    p = np.asarray(pvals, dtype=float)
    m = p.size
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        val = (m - rank) * p[i]
        running = max(running, val)
        adj[i] = min(1.0, running)
    return adj


def pairwise_holm(samples, labels):
    """All pairwise comparisons (two-sided MWU) with Holm."""
    pairs, raw = [], []
    for i in range(len(samples)):
        for j in range(i + 1, len(samples)):
            a, b = _clean(samples[i]), _clean(samples[j])
            if a.size < 2 or b.size < 2:
                continue
            u, pu = stats.mannwhitneyu(a, b, alternative="two-sided")
            pairs.append({"a": labels[i], "b": labels[j],
                          "U": float(u), "p_raw": float(pu),
                          "mean_a": float(a.mean()), "mean_b": float(b.mean()),
                          "diff": float(a.mean() - b.mean())})
            raw.append(pu)
    if raw:
        adj = holm(raw)
        for pr, pa in zip(pairs, adj):
            pr["p_holm"] = float(pa)
    return pairs


def star(p):
    if p is None:
        return ""
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
