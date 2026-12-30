# Ceramic UF Low-Resolution PLC Diagnostics, State-Anchored ML Boundaries & Pure-Process Water-Energy-Carbon Phase Map (v1.1.0)

Standalone, portable reproducible analysis scripts, de-identified pilot datasets, and CSV result tables accompanying:

> **Operational diagnostics from low-resolution PLC telemetry, state-anchored forecasting boundaries, and pure-process water-energy-carbon trade-offs in ceramic ultrafiltration**
> Submitted to *Journal of Environmental Sciences* (Elsevier / RCEES-CAS).

## Repository Contents

- `data/`: De-identified 1-min dual-channel PLC series (`plc_25998_clean.csv`, 25,998 rows), cycle-level hydraulic summaries (`cycles_168_master.csv`, *n* = 168), backwash transition records (`backwash_148_master.csv`, *n* = 148), quality-controlled auxiliary 3D-EEM/UV-Vis tables (`eem_29_master.csv`, `uv_30_master.csv`, `eem_bw_contours.npz`), out-of-fold ML & complete 6-learner OOD predictions (`oof_taskA_cycles.csv`, `oof_taskB_backwash.csv`, `oof_multih_158.csv`, `oof_ood_predictions.csv`, `shap_oof_results.npz`), and Pareto/replay phase-map outputs (`nsga2_pareto_front.csv`, `closed_loop_158_decisions.csv`, `phase_diagram_ebw_etap.npz`).
- `tables/`: Publication summary and audit tables (`Table_1` through `Table_4`, `Table_S1`–`Table_S2`, and `Table_S5`–`Table_S12`, strictly ordered by manuscript citation; `Table S3` and `Table S4` correspond to `data/eem_29_master.csv` and `data/uv_30_master.csv`, respectively) generated directly by the pipeline with English run identifiers.
- `figures/`: Output directory created when running plotting scripts (`04` and `05`) to regenerate 600 DPI canonical PNGs (`Figure_1.png`–`Figure_6.png`, `Figure_S1.png`) plus vector PDF/SVG files.
- `scripts/`: Fully portable Python scripts (zero local paths):
  - `01_run_spectra_and_hydraulics.py` (Stage 1: raw PLC/EEM/UV ingestion, uncensored full-cycle NLS fitting, chronological late-autumn O₃ sorting; set `PILOT_RAW_DIR` if re-parsing raw instrument exports)
  - `02_run_pgml_and_shap.py` (Stage 2: 13-feature Task A / 12-feature Task B 6-learner $\times$ 4-paradigm benchmark, fold-internal curvature winsorization, inner-CV Ridge tuning, 25-min linear-slope baselines, complete 6-learner Leave-Hardened-Regime-Out OOD, short-cycle sensitivity, Cross-Conformal UQ, VIF, and clean 13-feature OOF TreeSHAP)
  - `03_run_nsga2_and_closed_loop.py` (Stage 3: mass/time-conserving replay incl. SA-MRML-ET and SA-MRML-Ridge, OOF Run-CV NSGA-II, dual-coordinate [10, 55] Wh / [0.88, 4.82] Wh m$^{-2}$ analytical break-even phase map, PACl+sPAC 2$\times$ high-head 90 Wh audit, Scope 2/3 carbon, and posterior extreme-hardening ROC bounds)
  - `04_plot_figures_1_to_3.py` (Figures 1, 2, and Supplementary Figure S1 at 600 DPI + vector PDF/SVG)
  - `05_plot_figures_4_to_6.py` (Figures 3, 4 [True OOD & Multi-Horizon], 5 [Clean 13-feature SHAP], and 6 [Pareto, Dual-Axis Phase Map, Scope 2/3 Carbon, Posterior Bound] at 600 DPI + vector PDF/SVG)

## Quick Reproduction (Stages 2–5 Standalone)

Tested with Python 3.14 (`requirements.txt`):
```bash
pip install -r requirements.txt
python scripts/02_run_pgml_and_shap.py
python scripts/03_run_nsga2_and_closed_loop.py
python scripts/04_plot_figures_1_to_3.py
python scripts/05_plot_figures_4_to_6.py
```

## License

MIT License (see `LICENSE`).
