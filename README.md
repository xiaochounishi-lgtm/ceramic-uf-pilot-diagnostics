# Ceramic UF Pilot Diagnostics, State-Anchored Residual ML & Pure-Process Water-Energy Phase Map

Standalone, portable reproducible analysis scripts, de-identified pilot datasets, and CSV result tables accompanying:

> **Dual-channel hydraulic diagnostics, state-anchored resistance forecasting, and pure-process water-energy trade-offs in ceramic ultrafiltration of surface water**
> Submitted to *Journal of Environmental Sciences* (Elsevier / RCEES-CAS).

## Repository Contents

- `data/`: De-identified 1-min dual-channel PLC series (`plc_25998_clean.csv`, 25,998 rows), cycle-level hydraulic summaries (`cycles_168_master.csv`, *n* = 168), backwash transition records (`backwash_148_master.csv`, *n* = 148), quality-controlled auxiliary 3D-EEM/UV-Vis tables (`eem_29_master.csv`, `uv_30_master.csv`, `eem_bw_contours.npz`), out-of-fold ML predictions (`oof_taskA_cycles.csv`, `oof_taskB_backwash.csv`, `oof_multih_158.csv`, `shap_oof_results.npz`), and Pareto/replay phase-map outputs (`nsga2_pareto_front.csv`, `closed_loop_158_decisions.csv`, `phase_diagram_ebw_etap.npz`).
- `tables/`: Publication summary and audit tables (`Table_1` through `Table_4`, `Table_S1`–`Table_S2`, and `Table_S5`–`Table_S12`, strictly ordered by manuscript citation; `Table S3` and `Table S4` correspond to `data/uv_30_master.csv` and `data/eem_29_master.csv`, respectively) generated directly by the pipeline with English run identifiers.
- `figures/`: Output directory created when running plotting scripts (`04` and `05`) to regenerate 600 DPI PNGs plus vector PDF/SVG files.
- `scripts/`: Fully portable Python scripts (zero local paths):
  - `01_run_spectra_and_hydraulics.py` (Stage 1: raw PLC/EEM/UV ingestion; set `PILOT_RAW_DIR` if re-parsing raw instrument exports)
  - `02_run_pgml_and_shap.py` (Stage 2: 6-learner $\times$ 4-paradigm SA-MRML/SA-ARML benchmark, Leave-Hardened-Regime-Out OOD, Cross-Conformal UQ, VIF, and 15/13-feature OOF TreeSHAP)
  - `03_run_nsga2_and_closed_loop.py` (Stage 3: mass/time-conserving replay, OOF Run-CV NSGA-II, extended [10, 55] Wh 2D $(E_{bw}, \eta_p)$ analytical break-even phase map, and stripping-anchored ROC)
  - `04_plot_figures_1_to_3.py` & `05_plot_figures_4_to_6.py` (Figures 1–6 and Graphical Abstract at 600 DPI + vector PDF/SVG)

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
