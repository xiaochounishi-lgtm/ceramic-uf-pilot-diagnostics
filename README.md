# Ceramic UF Low-Resolution PLC Diagnostics, State-Anchored ML Boundaries & Pure-Process Water-Energy-Carbon Phase Map (v1.2.0)

Standalone, portable reproducible analysis scripts, de-identified pilot datasets, and CSV result tables accompanying:

> **Operational diagnostics from low-resolution PLC telemetry, state-anchored forecasting boundaries, and pure-process water-energy-carbon trade-offs in ceramic ultrafiltration**
> Submitted to *Journal of Environmental Sciences* (Elsevier / RCEES-CAS).

## Repository Contents & Manuscript Table Mapping

- `data/`: De-identified 1-min dual-channel PLC series (`plc_25998_clean.csv`, 25,998 rows), cycle-level hydraulic summaries (`cycles_168_master.csv`, *n* = 168), backwash transition records (`backwash_148_master.csv`, *n* = 148), quality-controlled auxiliary 3D-EEM/UV-Vis tables (`eem_29_master.csv` = Table S5, `uv_30_master.csv` = Table S6, `eem_bw_contours.npz`), out-of-fold ML & dual-OOD predictions (`oof_taskA_cycles.csv`, `oof_taskB_backwash.csv`, `oof_multih_158.csv`, `oof_ood_predictions.csv`, `shap_oof_results.npz`), and Pareto/replay phase-map outputs (`nsga2_pareto_front.csv`, `closed_loop_158_decisions.csv`, `phase_diagram_ebw_etap.npz`).
- `tables/`: All publication and supplementary audit tables generated directly by the pipeline (English identifiers throughout, zero CJK):
  - Main manuscript: `Table_1_CrossSeasonal_WQ_and_Hydraulics.csv` (Table 1), `Table_2_Backwash_Hydraulics_and_EEM_Desorption.csv` (Table 2), `Table_3_LeakFree_PGML_Performance.csv` (Table 3), `Table_4_ClosedLoop_LowCarbon_Optimization.csv` (Table 4).
  - Supplementary Material (`Tables S1–S16`):
    - `Table_S1_QA_QC_Forensic_Audit.csv` -> **Table S1**
    - `Table_S1b_Short_Cycles_10_Disposition.csv` -> **Table S2**
    - `Table_S2_CV_Fold_Assignment.csv` -> **Table S3**
    - `Table_S1c_NLS_DePulsing_and_Viscosity_Audit.csv` -> **Table S4**
    - `data/eem_29_master.csv` / `data/uv_30_master.csv` -> **Tables S5–S6**
    - `Table_S5_Feature_VIF_and_Collinearity.csv` -> **Table S7**
    - `Table_S6_Full_ML_Benchmark_Matrix.csv` -> **Table S8**
    - `Table_S7_MultiHorizon_and_OOD_Audit.csv` -> **Table S9**
    - `Table_S7b_CV_Stratified_Clustered_and_PerRegime_Audit.csv` -> **Table S10**
    - `Table_S8_Wilcoxon_Significance_Tests.csv` -> **Table S11**
    - `Table_S9_SHAP_DoseOnly_Sensitivity.csv` -> **Table S12**
    - `Table_S10_Carbon_Sensitivity_Municipal_Scaleup.csv` -> **Table S13**
    - `Table_S10b_Optimization_Utility_and_Boundary_Sensitivity.csv` -> **Table S14**
    - `Table_S11_Scope2_Scope3_OrderOfMagnitude.csv` -> **Table S15**
    - `Table_S12_StrippingAnchored_ROC_Thresholds.csv` -> **Table S16**
- `figures/`: Output directory created when running plotting scripts (`04` and `05`) to regenerate 600 DPI canonical PNGs (`Figure_1.png`–`Figure_6.png`, `Figure_S1.png`) plus vector PDF/SVG files.
- `scripts/`: Fully portable Python scripts (zero local paths, verified end-to-end against English-sanitized `data/`):
  - `01_run_spectra_and_hydraulics.py` (Stage 1: raw PLC/EEM/UV ingestion, per-block WQ reconciliation, uncensored + zero-origin aligned + 5-min de-pulsed NLS, Foshan seasonal viscosity envelope, 10 short-cycle disposition)
  - `02_run_pgml_and_shap.py` (Stage 2: 13-feature Task A / 12-feature Task B 6-learner $\times$ 4-paradigm benchmark, fold-internal winsorization, inner-CV Ridge tuning, unified 3–25 min linear-slope & Early-O₃ additive/ratio baselines, StratifiedGroupKFold & Episode-Clustered CV, per-regime/Chrono/OOD Cross-Conformal UQ, dual OOD [Late-O₃ + 20-seed sweep + ET vs. RF leaf-routing audit, and Leave-2-High-Load-PACl+sPAC-Out], 10-feature dose-free & 9-feature low-VIF ablations, and exact additive Group SHAP)
  - `03_run_nsga2_and_closed_loop.py` (Stage 3: mass/time-conserving replay under unified linear relative utility Eq. (S5) across all 7 strategies, closed-loop re-optimization at $E_{bw} \in \{15, 30, 45, 60, 90\}$ Wh, water-weighted/waste-capped utilities, 0.6/0.4 scaling, off-BEP $\eta_p(Q)$, energized O₃ 9-min hold, Scope 2/3 LCA [2021–2024], and stripping-anchored ROC bounds)
  - `04_plot_figures_1_to_3.py` (Figures 1, 2, and Supplementary Figure S1 at 600 DPI + vector PDF/SVG)
  - `05_plot_figures_4_to_6.py` (Figures 3, 4, 5, and 6 at 600 DPI + vector PDF/SVG)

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
