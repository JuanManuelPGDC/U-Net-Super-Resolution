# Analysis package — revised manuscript (AI in Geosciences)

Full statistical analysis of the four studies of the paper, using **all runs**
(no "top-50" selection), 95% bootstrap confidence intervals, hypothesis tests
with Holm correction and effect sizes.

`results.csv` — one row per training run with every metric — is included in
this deposit, so the studies can be run **without** the training logs.

## How to run it

```bash
cd analysis
bash run_all.sh          # everything (~10–20 min; study4 is the slowest)
bash run_all.sh 1        # a single study: 1..4, or "extract"
```

`run_all.sh` loads the JSC modules it needs (Stages/2026, GCCcore/14.3.0,
Python/3.13.5, matplotlib/3.10.5) — no venv required. The campaign base
directory defaults to the original JUPITER path and can be overridden with the
`REVISION1_BASE` environment variable. Without a `logs/` tree, run
`python3 study1_loss.py <base>` etc. directly on the included `results.csv`.

## Layout

| Script | What it does |
|---|---|
| `extract_results.py` | Parses **all** training logs → `results.csv` (1 row/run) + `missing_runs.txt` |
| `study1_loss.py` | Loss study: curves vs α (3 losses, min–max and ±std bands), CSI/F1/HR/FAR vs threshold (per α), boxplots, test+real tables, Shapiro/KW/Holm, validation-based α selection |
| `study2_layer.py` | SG vs BI: boxplots, table with the 95% CI of the difference + Welch/MWU + Cohen's d; Subgrid/Bicubic upscalers evaluated standalone |
| `study3_datasize.py` | Few/Medium/Many: curves vs size, boxplots, KW + Holm |
| `study4_approaches.py` | FS/PB/PT: table with **both** PT aggregations (paper-style chunk mean and exact domain pooling with TP+FP+FN), training/inference times, parameter counts, CSI(t)/MAE(t) temporal curves with 25-run bands, threshold sensitivity |

Outputs → `outputs/figures` (300 dpi PNG + PDF), `outputs/tables` (LaTeX + CSV),
`outputs/stats` (test reports).

## Conventions and rigour

- **n = 25 runs per configuration, all reported** (no "top 50 of 75" selection).
- Bands: min–max (light) and mean ± std (dark). 95% bootstrap CIs (10k
  resamples) in the tables.
- Tests: Shapiro–Wilk → if normal, Welch's t; otherwise Mann–Whitney U;
  multi-group comparisons with Kruskal–Wallis + pairwise Holm–Bonferroni.
  Effect sizes (Cohen's d, rank-biserial r).
- CSI thresholds: 1 mm / 1 cm / 5 cm / 10 cm in all figures and tables.
- α on the x axis in increasing order 0.0, 0.0001, 0.001, 0.01, 0.1 (categorical).

## Notes / known caveats

1. **Inference time**: extracted from the `⏱️ Real-case inference: X s in
   total` marker (full real-case inference, 240 instants for FS/PT, 10,080 for
   PB). For PT it is summed/reported per model (42 models ≈ sum ×42 for the
   domain).
2. **PT try 2**: its models and metrics are valid, but its training time is not
   comparable (it was the co-location calibration round, comparing twelve
   versus the finally adopted six models per node). The training-time table
   therefore uses tries 1/3–25.
3. **FS try 26** exists in the logs (a CUDA-graphs experiment) and is **not**
   included in the analysis (runtime differs from the 25 runs of the series).
4. If `missing_runs.txt` reports anything, relaunch that run and re-run
   `extract_results.py` + the affected study.
5. PB try 1 carries its correct value in `train_min` (B128); the node-hours of
   the summary table use per-run means — the exact billing is in the sacct
   history.
