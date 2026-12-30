"""
05_plot_figures_4_to_6.py (v5 — Canonical Main Figures 3, 4, 5 & 6)
===================================================================
Publication-grade (600 DPI PNG + Vector PDF & SVG) plotting script:
  - Figure_3: Leak-Free Fixed-Horizon Task A & Pre-BW Task B Forecasting (13 Pure Features,
    Fold-Clipped GPR curing wide curvature-outlier error bars, SA-MRML-ET + Own Cross-Conformal
    UQ, 25-min Linear-Slope baseline, and paired n=148 vs n=145 Task B1 evaluation).
  - Figure_4 (NEW HERO FIGURE!): True Leave-Hardened-Regime-Out OOD Extrapolation & Multi-Horizon
    Sensitivity (6-learner Task A2 OOD bars incl. Ridge alpha=20 vs inner-CV alpha=50, Oct 18-21
    cycle-by-cycle hardened trajectory showing Direct-ET flat ceiling vs SA-MRML-ET & Ridge,
    Task B1 True OOD showing Zero-Drift 0.910 beating all 18 ML models, and H=60/90/110 core vs
    eligible short-cycle sensitivity).
  - Figure_5: Clean 13-Feature Dose-Only OOF TreeSHAP Attribution (eliminating collinear
    sPAC Dose x Regime: PACl pseudo-interaction; top off-diagonal = Early dLp/dt x O3 Dose).
  - Figure_6:
      (a) 4-regime conserving Pareto fronts comparing Fixed 90-min, OOF NSGA-II Knee,
          SA-MRML-ET, and SA-MRML-Ridge (simple hydraulic rules match complex ML!).
      (b) Dual-axis 2D (E_bw [Wh event^-1 & Wh m^-2 event^-1], eta_p) pure-process energy
          phase map with unambiguous 'SA-MRML-ET Delta SEC (%)' colorbar + PACl+sPAC high-head note.
      (c) Upgraded Scope 2 / Scope 3 Order-of-Magnitude Carbon Footprint Comparison (Table S11)
          contrasting hydraulic scheduling delta, +0.12 kW dilution artifact, O3 Scope 2, PACl & sPAC Scope 3.
      (d) Converged Posterior Extreme-Hardening Bound (7.05 R_base,ref) with Run-Cluster 95% CI
          [2.70-7.10x], horizontal eta_R = 30% ROC label line, and Oct 15-18 gap context.
"""

import os
import warnings
from decimal import Decimal, ROUND_HALF_UP
warnings.filterwarnings("ignore")

def fmt_hu(val, dec=2, signed=False):
    q = Decimal("1." + "0" * dec) if dec > 0 else Decimal("1")
    d = Decimal(str(float(val))).quantize(q, rounding=ROUND_HALF_UP)
    s = f"{d}"
    if signed and d > 0:
        return "+" + s
    return s

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.ticker import ScalarFormatter, NullFormatter
from sklearn.metrics import r2_score, mean_absolute_error

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica"],
    "mathtext.fontset": "dejavusans",
    "mathtext.default": "regular",
    "axes.unicode_minus": False,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "font.size": 8.0,
    "axes.titlesize": 8.2,
    "axes.labelsize": 8.1,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "legend.fontsize": 6.3,
    "axes.linewidth": 0.85,
    "xtick.major.width": 0.75,
    "ytick.major.width": 0.75,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
})

PROJ_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJ_DIR, "data")
TBL_DIR  = os.path.join(PROJ_DIR, "tables")
FIG_DIR  = os.path.join(PROJ_DIR, "figures")
VEC_DIR  = os.path.join(FIG_DIR, "Vector_PDF_SVG")
os.makedirs(VEC_DIR, exist_ok=True)

PAL = {
    "PAC":      "#1F5A96",
    "PAC+sPAC": "#1A8F73",
    "O3":       "#D55E00",
    "O3_Early": "#E69F00",
    "O3_Late":  "#C0392B",
    "PGML":     "#7A287B",
}
PROC_ORDER = ["PAC", "PAC+sPAC", "O3"]
PROC_LABELS = {"PAC": "PACl", "PAC+sPAC": "PACl+sPAC", "O3": r"O$_3$-only"}
RGRP_ORDER = ["PAC", "PAC+sPAC", "O3_Early", "O3_Late"]


def save_fig(fig, stem):
    fig.savefig(os.path.join(FIG_DIR, f"{stem}.png"), dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(os.path.join(VEC_DIR, f"{stem}.pdf"), bbox_inches="tight", facecolor="white")
    fig.savefig(os.path.join(VEC_DIR, f"{stem}.svg"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {stem} (PNG 600 DPI + PDF + SVG)")


def add_panel_label(ax, label, x=-0.18, y=1.08):
    ax.text(x, y, label, transform=ax.transAxes, fontsize=10.5, fontweight="bold", va="bottom", ha="left")


def format_clean_log(ax, axis="both", ticks=(2, 5, 10, 20, 30)):
    fmt = ScalarFormatter()
    fmt.set_scientific(False)
    if axis in ("x", "both"):
        ax.set_xscale("log")
        ax.set_xticks(ticks)
        ax.xaxis.set_major_formatter(fmt)
        ax.xaxis.set_minor_formatter(NullFormatter())
    if axis in ("y", "both"):
        ax.set_yscale("log")
        ax.set_yticks(ticks)
        ax.yaxis.set_major_formatter(fmt)
        ax.yaxis.set_minor_formatter(NullFormatter())


# ==============================================================================
# FIGURE 3: LEAK-FREE FIXED-HORIZON TASK A & PRE-BW TASK B (13 PURE FEATURES)
# ==============================================================================
def plot_figure_3():
    oa = pd.read_csv(os.path.join(DATA_DIR, "oof_taskA_cycles.csv"))
    ob = pd.read_csv(os.path.join(DATA_DIR, "oof_taskB_backwash.csv"))
    w_df = pd.read_csv(os.path.join(TBL_DIR, "Table_S8_Wilcoxon_Significance_Tests.csv"))

    fig, axes = plt.subplots(2, 2, figsize=(8.1, 6.5))
    plt.subplots_adjust(hspace=0.46, wspace=0.37)

    # --- Panel a: Task A1 V_110 (Fold-Clipped SA-ARML-GPR — cured curvature outlier blowup!) ---
    ax = axes[0, 0]
    add_panel_label(ax, "a", x=-0.16, y=1.08)
    yt  = oa["V_110_true"].values
    yp  = oa["V_SA-ARML-GPR"].values
    ylo = oa["V_SA-ARML-GPR_lo"].values
    yhi = oa["V_SA-ARML-GPR_hi"].values
    r2_ag = r2_score(yt, yp); mae_ag = mean_absolute_error(yt, yp)
    r2_ae = r2_score(yt, oa["V_SA-ARML-ET"].values)
    r2_rg = r2_score(yt, oa["V_SA-ARML-Ridge"].values)
    r2_de = r2_score(yt, oa["V_Direct-ET"].values)
    cov_v = 100.0 * np.mean((yt >= ylo) & (yt <= yhi))
    nmpiw_v = 100.0 * np.mean(yhi - ylo) / (yt.max() - yt.min())

    for p in PROC_ORDER:
        m = oa["proc"] == p
        yerr = np.vstack([np.clip(yp[m] - ylo[m], 0, None), np.clip(yhi[m] - yp[m], 0, None)])
        ax.errorbar(yt[m], yp[m], yerr=yerr, fmt="o", ms=3.8, color=PAL[p], ecolor=PAL[p],
                    elinewidth=0.55, alpha=0.68, capsize=0, label=PROC_LABELS[p])
    lims = [0.7, 3.6]
    ax.plot(lims, lims, "k--", lw=1.0)
    ax.fill_between(lims, [l * 0.85 for l in lims], [l * 1.15 for l in lims], color="#9CA3AF", alpha=0.14, label=r"$\pm$15% band")
    ax.text(0.03, 0.96,
            f"13 Physical+Dose Feat., Fold-Clipped (n={len(oa)})\n"
            + rf"SA-ARML-GPR: $R^2$={r2_ag:.3f}, MAE={mae_ag:.3f} m$^3$" + "\n"
            + f"95% UQ: PICP={cov_v:.1f}% | NMPIW={nmpiw_v:.1f}%\n"
            + rf"SA-ARML-Ridge: {r2_rg:.3f} | ET: {r2_ae:.3f}" + "\n"
            + rf"Direct-ET: {r2_de:.3f}",
            transform=ax.transAxes, va="top", ha="left", fontsize=5.45,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#D1D5DB", lw=0.7, alpha=0.92))
    ax.set_xlim(lims); ax.set_ylim(lims)
    ax.set_xlabel(r"Observed Fixed-Horizon Volume $V_{110}$ (m$^3$)")
    ax.set_ylabel(r"Predicted $V_{110}$ from First 25 min (m$^3$)")
    ax.legend(loc="lower right", fontsize=6.0)
    ax.set_title(r"Task A1: Leak-Free $V_{110}$ (Fold-Clipped SA-ARML-GPR)", pad=8)

    # --- Panel b: Task A2 Rt_110 (13-Feature SA-MRML-ET + Own Cross-Conformal 95% UQ) ---
    ax = axes[0, 1]
    add_panel_label(ax, "b", x=-0.18, y=1.08)
    rt_t  = oa["rt_110_true"].values
    rt_et = oa["Rt_SA-MRML-ET"].values
    rt_lo = oa["Rt_SA-MRML-ET_cp_lo"].values
    rt_hi = oa["Rt_SA-MRML-ET_cp_hi"].values
    r2_et_r = r2_score(rt_t, rt_et); mae_et_r = mean_absolute_error(rt_t, rt_et)
    r2_det  = r2_score(rt_t, oa["Rt_Direct-Log-ET"].values)
    r2_gpr  = r2_score(rt_t, oa["Rt_SA-MRML-GPR"].values)
    r2_lin  = r2_score(rt_t, oa["rt_base_lin_dv"].values)
    cov_r   = 100.0 * np.mean((rt_t >= rt_lo) & (rt_t <= rt_hi))
    nmpiw_r = 100.0 * np.mean(rt_hi - rt_lo) / (rt_t.max() - rt_t.min())
    medw_r  = 100.0 * np.median((rt_hi - rt_lo) / rt_t)
    w_a2_dl = w_df[(w_df.Task == "A2_Horizon_Rt110") & (w_df.Model_B == "Direct-Log-ET")].iloc[0]

    for p in PROC_ORDER:
        m = oa["proc"] == p
        yerr = np.vstack([np.clip(rt_et[m] - rt_lo[m], 0, None), np.clip(rt_hi[m] - rt_et[m], 0, None)])
        ax.errorbar(rt_t[m], rt_et[m], yerr=yerr, fmt="o", ms=3.8, color=PAL[p], ecolor=PAL[p],
                    elinewidth=0.48, alpha=0.55, capsize=0, label=PROC_LABELS[p])
    lims_r = [2.5, 68]
    ax.plot(lims_r, lims_r, "k--", lw=1.0)
    format_clean_log(ax, axis="both", ticks=(3, 5, 10, 20, 40, 60))
    ax.set_xlim(lims_r); ax.set_ylim(lims_r)
    ax.text(0.03, 0.96,
            rf"SA-MRML-ET (13-feat): $R^2$={r2_et_r:.3f}, MAE={mae_et_r:.3f}" + "\n"
            + rf"Own CP 95%: PICP={cov_r:.1f}%, NMPIW={nmpiw_r:.1f}%, MedW={medw_r:.0f}%" + "\n"
            + rf"vs Direct-Log-ET ({r2_det:.3f}; run $p_{{\mathrm{{Holm}}}}$={w_a2_dl.RunCluster_p_Holm:.3f})" + "\n"
            + rf"25m Lin-Slope $dR_t/dv$: $R^2$={r2_lin:.3f} | GPR: {r2_gpr:.3f}",
            transform=ax.transAxes, va="top", ha="left", fontsize=5.15,
            bbox=dict(boxstyle="round,pad=0.24", fc="white", ec="#D1D5DB", lw=0.7, alpha=0.92))
    ax.set_xlabel(r"Observed $R_{t,110}$ (10$^{12}$ m$^{-1}$)")
    ax.set_ylabel(r"Predicted $R_{t,110}$ from 25 min (10$^{12}$ m$^{-1}$)")
    ax.legend(loc="lower right", fontsize=6.0)
    ax.set_title(r"Task A2: 13-Feat SA-MRML-ET $R_{t,110}$ (+Conformal UQ)", pad=8)

    # --- Panel c: Task B1 Pre-BW MAE Comparison ---
    ax = axes[1, 0]
    add_panel_label(ax, "c", x=-0.16, y=1.08)
    rt2_t = ob["rt2_true"].values
    comp_models = [
        ("Dir-Log\nGPR",   ob["Rt2_Direct-Log-GPR"].values,   "#B0B7C0"),
        ("Dir-Log\nHGBR",  ob["Rt2_Direct-Log-HGBR"].values,  "#9CA3AF"),
        ("Dir-Log\nRF",    ob["Rt2_Direct-Log-RF"].values,    "#6B7280"),
        ("Dir-Log\nHuber", ob["Rt2_Direct-Log-Huber"].values, "#4B5563"),
        ("MRML\nGPR",      ob["Rt2_SA-MRML-GPR"].values,      "#C4B5FD"),
        ("MRML\nHuber",    ob["Rt2_SA-MRML-Huber"].values,    "#9D5FB0"),
        ("MRML\nRF",       ob["Rt2_SA-MRML-RF"].values,       "#7A287B"),
        ("ARML\nRF",       ob["Rt2_SA-ARML-RF"].values,       "#1A8F73"),
        ("Zero-\nDrift",   ob["rt1_init"].values,             "#4C8CC8"),
    ]
    maes = [mean_absolute_error(rt2_t, m[1]) for m in comp_models]
    r2s  = [r2_score(rt2_t, m[1]) for m in comp_models]
    x_m = np.arange(len(comp_models))
    bars = ax.bar(x_m, maes, width=0.64, color=[m[2] for m in comp_models], edgecolor="#1F2937", lw=0.6)
    for bar, mval, rv in zip(bars, maes, r2s):
        ax.text(bar.get_x() + bar.get_width() / 2, mval + 0.06, f"{mval:.3f}\n({rv:.2f})",
                ha="center", va="bottom", fontsize=4.55, color="#111827")
    w_rf = w_df[(w_df.Task == "B1_PostBW_Rt2") & (w_df.Model_B == "Direct-Log-RF")].iloc[0]
    w_zd = w_df[(w_df.Task == "B1_PostBW_Rt2") & (w_df.Model_A == "SA-MRML-RF") & (w_df.Model_B == "Zero-Drift Baseline")].iloc[0]
    ax.plot([2, 2, 6, 6], [2.42, 2.54, 2.54, 2.42], color="#7A287B", lw=0.95)
    c_exp = int(np.floor(np.log10(w_rf.Cycle_p_Holm)))
    c_man = w_rf.Cycle_p_Holm / (10.0 ** c_exp)
    ax.text(4.0, 2.58, rf"{w_rf.Delta_MAE_pct:+.1f}% vs Dir-Log-RF" + "\n"
            + rf"(cycle $p = {c_man:.1f}\times 10^{{{c_exp}}}$, run $p = {w_rf.RunCluster_p_Holm:.2f}$)",
            ha="center", va="bottom", fontsize=5.05, fontweight="bold", color="#7A287B")
    ax.text(7.45, 1.88, f"vs Zero-Drift:\nrun $p$={w_zd.RunCluster_p_Holm:.2f} (n.s.)",
            ha="center", va="bottom", fontsize=4.95, color="#1F5A96", style="italic")
    ax.text(0.98, 0.96, "Bar labels: MAE ($R^2$)", transform=ax.transAxes, ha="right", va="top",
            fontsize=5.2, color="#4B5563", bbox=dict(boxstyle="round,pad=0.14", fc="#F9FAFB", ec="#E5E7EB", lw=0.5))
    ax.set_xticks(x_m); ax.set_xticklabels([m[0] for m in comp_models], fontsize=5.15)
    ax.set_ylabel(r"Pre-BW $R_{t2,\mathrm{init}}$ MAE (10$^{12}$ m$^{-1}$)")
    ax.set_ylim(0, 3.72)
    ax.set_title("Task B1: Pre-BW Models vs Zero-Drift (12 Features)", pad=8)

    # --- Panel d: Task B1 Paired Same-Sample Evaluation ---
    ax = axes[1, 1]
    add_panel_label(ax, "d", x=-0.18, y=1.08)
    p_drf = ob["Rt2_Direct-Log-RF"].values
    p_mrf = ob["Rt2_SA-MRML-RF"].values
    p_zd  = ob["rt1_init"].values
    jump_mag = np.abs(rt2_t - p_zd)
    no_ext = jump_mag < np.sort(jump_mag)[-3]

    ax.scatter(rt2_t, p_drf, s=15, marker="x", color="#9CA3AF", alpha=0.65, lw=0.9, label=rf"Direct-Log-RF ($R^2$={r2_score(rt2_t, p_drf):.3f})")
    for p in PROC_ORDER:
        m = ob["proc"] == p
        ax.scatter(rt2_t[m], p_mrf[m], s=20, alpha=0.78, color=PAL[p],
                   edgecolors="white", lw=0.35, label=f"SA-MRML-RF: {PROC_LABELS[p]}")
    lims_b = [1.5, 36]
    ax.plot(lims_b, lims_b, "k--", lw=1.0)
    format_clean_log(ax, axis="both", ticks=(2, 5, 10, 20, 30))
    ax.set_xlim(lims_b); ax.set_ylim(lims_b)
    ax.annotate("Direct-Log-RF\nhigh-$R_t$ bias", xy=(20.5, 12.2), xytext=(11.5, 5.8),
                fontsize=5.7, color="#4B5563", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.88),
                arrowprops=dict(arrowstyle="->", color="#6B7280", lw=0.9))
    ax.text(0.03, 0.96,
            "Paired Same-Sample ($R^2$ / MAE):\n"
            + rf"All 148: MRML-RF {r2_score(rt2_t, p_mrf):.3f} / {mean_absolute_error(rt2_t, p_mrf):.3f}" + "\n"
            + rf"  vs Zero-Drift {r2_score(rt2_t, p_zd):.3f} / {mean_absolute_error(rt2_t, p_zd):.3f}" + "\n"
            + rf"n=145: MRML-RF {r2_score(rt2_t[no_ext], p_mrf[no_ext]):.3f} / {mean_absolute_error(rt2_t[no_ext], p_mrf[no_ext]):.3f}" + "\n"
            + rf"  vs Zero-Drift {r2_score(rt2_t[no_ext], p_zd[no_ext]):.3f} / {mean_absolute_error(rt2_t[no_ext], p_zd[no_ext]):.3f}",
            transform=ax.transAxes, va="top", ha="left", fontsize=5.3,
            bbox=dict(boxstyle="round,pad=0.24", fc="white", ec="#D1D5DB", lw=0.7, alpha=0.93))
    ax.set_xlabel(r"Observed Post-BW $R_{t2,\mathrm{init}}$ (10$^{12}$ m$^{-1}$)")
    ax.set_ylabel(r"Predicted $R_{t2,\mathrm{init}}$ (10$^{12}$ m$^{-1}$)")
    ax.legend(loc="lower right", fontsize=5.6)
    ax.set_title("State Anchoring vs Zero-Drift (Paired Evaluation)", pad=8)

    save_fig(fig, "Figure_3")


# ==============================================================================
# FIGURE 4 (NEW HERO FIGURE!): TRUE OOD 6-LEARNER EXTRAPOLATION & MULTI-HORIZON
# ==============================================================================
def plot_figure_4():
    s7 = pd.read_csv(os.path.join(TBL_DIR, "Table_S7_MultiHorizon_and_OOD_Audit.csv"))
    ood_p = pd.read_csv(os.path.join(DATA_DIR, "oof_ood_predictions.csv"))

    fig, axes = plt.subplots(2, 2, figsize=(8.4, 6.7))
    plt.subplots_adjust(hspace=0.47, wspace=0.40)

    # --- Panel a: Task A2 True OOD R^2 across ALL 6 Learners + Baselines + Ridge Alpha Sensitivity ---
    ax = axes[0, 0]
    add_panel_label(ax, "a", x=-0.24, y=1.08)
    a2_ood = s7[s7["Audit_Block"].str.startswith("True OOD Task A2")].copy()

    def get_r2(pattern):
        m = a2_ood[a2_ood["Target_Model"].str.contains(pattern, regex=False)]
        return float(m.iloc[0]["R2"])

    entries_a = [
        ("Early-O3 Add (+2.12)",      get_r2("Early-O3 Const-Additive"),   "#0F766E"),
        ("SA-MRML-ET (20s med)",      get_r2("13f pure dose"),             "#7A287B"),
        ("SA-ARML-Huber",             get_r2("SA-ARML-Huber"),             "#1A8F73"),
        ("SA-MRML-Ridge (CV α=50)",   get_r2("inner-CV alpha=50"),         "#1F5A96"),
        ("Direct-Log-RF",             get_r2("Direct-Log-RF"),             "#6B7280"),
        ("SA-MRML-Ridge (α=20,8 neg)",get_r2("fixed alpha=20, neg_z"),     "#F59E0B"),
        ("Persistence (25 min)",      get_r2("Persistence at 25 min"),     "#4C8CC8"),
        ("Lin-Slope (dRt/dv)",        get_r2("Linear-Slope 25 min (dRt/dv)"), "#9CA3AF"),
        ("Lin-Slope (dRt/dt)",        get_r2("Linear-Slope 25 min (dRt/dt)"), "#9CA3AF"),
        ("SA-MRML-RF",                get_r2("SA-MRML-RF"),                "#C0392B"),
        ("Direct-Log-ET",             get_r2("Direct-Log-ET"),             "#6B7280"),
        ("SA-MRML-GPR",               get_r2("SA-MRML-GPR"),               "#C0392B"),
    ]
    entries_a = entries_a[::-1]  # top performer at top
    y_pos = np.arange(len(entries_a))
    raw_vals = [e[1] for e in entries_a]
    plot_vals = [max(v, -2.2) for v in raw_vals]
    bars = ax.barh(y_pos, plot_vals, height=0.68, color=[e[2] for e in entries_a], edgecolor="#1F2937", lw=0.5, alpha=0.88)
    ax.axvline(0, color="#111827", lw=0.85)
    ax.axvline(get_r2("Persistence at 25 min"), color="#4C8CC8", ls="--", lw=0.95)
    for yp_i, rv, pv in zip(y_pos, raw_vals, plot_vals):
        if rv >= 0:
            ax.text(pv + 0.04, yp_i, f"{rv:+.3f}", va="center", ha="left", fontsize=5.4, fontweight="bold", color="#111827")
        else:
            lbl_s = f"{rv:.2f} (clipped)" if rv < -2.2 else f"{rv:.3f}"
            ax.text(pv + 0.05 if rv < -2.2 else pv - 0.04, yp_i, lbl_s, va="center",
                    ha="left" if rv < -2.2 else "right", fontsize=5.15,
                    color="white" if rv < -2.2 else "#7F1D1D", fontweight="bold")
    ax.set_yticks(y_pos)
    ax.set_yticklabels([e[0] for e in entries_a], fontsize=5.8)
    ax.set_xlim(-2.35, 1.38)
    ax.set_xlabel(r"True OOD $R^2$ on Unseen Late-Autumn O$_3$ (n=23)")
    ax.set_title(r"Task A2 True OOD: Representative Learners & $\alpha$ Shrinkage", pad=8)

    # --- Panel b: Cycle-by-Cycle Hardened OOD Trajectory (Oct 18-21, n=23) ---
    ax = axes[0, 1]
    add_panel_label(ax, "b", x=-0.16, y=1.08)
    idx_c = np.arange(1, len(ood_p) + 1)
    ax.plot(idx_c, ood_p["rt_110_true"], "ko-", ms=3.8, lw=1.6, label=r"Observed $R_{t,110}$", zorder=6)
    ax.plot(idx_c, ood_p["SA-MRML-ET"], "s-", color="#7A287B", ms=3.3, lw=1.35,
            label=rf"SA-MRML-ET (seed 42: {r2_score(ood_p['rt_110_true'], ood_p['SA-MRML-ET']):.3f})")
    ax.plot(idx_c, ood_p["SA-MRML-Ridge"], "^-", color="#1F5A96", ms=3.3, lw=1.35,
            label=rf"SA-MRML-Ridge $\alpha$=50 ({r2_score(ood_p['rt_110_true'], ood_p['SA-MRML-Ridge']):.3f})")
    ax.plot(idx_c, ood_p["Persistence"], ":", color="#4C8CC8", lw=1.3,
            label=rf"Persistence 25m ({r2_score(ood_p['rt_110_true'], ood_p['Persistence']):.3f})")
    ax.plot(idx_c, ood_p["Direct-Log-ET"], "x--", color="#C0392B", ms=3.8, lw=1.1,
            label=rf"Direct-Log-ET ({r2_score(ood_p['rt_110_true'], ood_p['Direct-Log-ET']):.2f})")
    # Run boundary vertical lines (30+30: 8 cycles, 15+30: 8 cycles, 15+15: 7 cycles)
    ax.axvline(8.5, color="#9CA3AF", ls=":", lw=0.8)
    ax.axvline(16.5, color="#9CA3AF", ls=":", lw=0.8)
    ax.text(4.5, 29.2, "Oct 18–19\n(30+30)", ha="center", va="top", fontsize=5.3, color="#4B5563")
    ax.text(12.5, 29.2, "Oct 19–20\n(15+30)", ha="center", va="top", fontsize=5.3, color="#4B5563")
    ax.text(20.0, 29.2, "Oct 20–21\n(15+15)", ha="center", va="top", fontsize=5.3, color="#4B5563")
    ax.annotate("Direct-Log-ET hits\ntraining-leaf ceiling", xy=(10, ood_p["Direct-Log-ET"].iloc[9]), xytext=(1.4, 11.4),
                fontsize=5.4, color="#C0392B", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.90),
                arrowprops=dict(arrowstyle="->", color="#C0392B", lw=0.85))
    ax.set_xlabel("Chronological Late-Autumn Hardened Cycle Index")
    ax.set_ylabel(r"110-min Resistance $R_{t,110}$ (10$^{12}$ m$^{-1}$)")
    ax.set_xlim(0.5, 23.5); ax.set_ylim(9.5, 30.2)
    ax.legend(loc="lower right", fontsize=5.35, framealpha=0.92, frameon=True, edgecolor="#E5E7EB")
    ax.set_title("Unseen Oct 18–21 Hardening Trajectories (True OOD)", pad=8)

    # --- Panel c: Task B1 True OOD (Zero-Drift 0.910 Crushes ALL 18 ML Models!) ---
    ax = axes[1, 0]
    add_panel_label(ax, "c", x=-0.24, y=1.08)
    b1_ood = s7[s7["Audit_Block"].str.startswith("True OOD Task B1")].copy()

    def get_b1(name):
        m = b1_ood[b1_ood["Target_Model"] == name]
        return float(m.iloc[0]["R2"]), float(m.iloc[0]["MAE"])

    entries_b = [
        ("Zero-Drift Baseline", *get_b1("Physics Zero-Drift Baseline"), "#1F5A96"),
        ("SA-ARML-Huber",       *get_b1("SA-ARML-Huber"),               "#1A8F73"),
        ("SA-ARML-Ridge",       *get_b1("SA-ARML-Ridge"),               "#56B4E9"),
        ("SA-ARML-ET",          *get_b1("SA-ARML-ET"),                  "#9D5FB0"),
        ("SA-ARML-RF",          *get_b1("SA-ARML-RF"),                  "#7A287B"),
        ("SA-MRML-Ridge",       *get_b1("SA-MRML-Ridge"),               "#D55E00"),
        ("SA-MRML-RF",          *get_b1("SA-MRML-RF"),                  "#C0392B"),
        ("SA-MRML-ET",          *get_b1("SA-MRML-ET"),                  "#C0392B"),
        ("Direct-Log-RF",       *get_b1("Direct-Log-RF"),               "#6B7280"),
        ("Direct-Log-ET",       *get_b1("Direct-Log-ET"),               "#4B5563"),
    ][::-1]
    yb = np.arange(len(entries_b))
    maes_b = [e[2] for e in entries_b]
    r2s_b  = [e[1] for e in entries_b]
    ax.barh(yb, maes_b, height=0.65, color=[e[3] for e in entries_b], edgecolor="#1F2937", lw=0.5, alpha=0.88)
    for yi, mv, rv in zip(yb, maes_b, r2s_b):
        ax.text(mv + 0.22, yi, f"MAE={fmt_hu(mv, 2)} ($R^2$={fmt_hu(rv, 2, signed=True)})", va="center", ha="left",
                fontsize=5.2, fontweight="bold" if yi == len(entries_b) - 1 else "normal",
                color="#1F5A96" if yi == len(entries_b) - 1 else "#1F2937")
    ax.set_yticks(yb)
    ax.set_yticklabels([e[0] for e in entries_b], fontsize=5.9)
    ax.set_xlim(0, 19.8)
    ax.set_xlabel(r"True OOD Pre-BW $R_{t2,\mathrm{init}}$ MAE (10$^{12}$ m$^{-1}$, n=21)")
    ax.set_title("Task B1 True OOD: Zero-Drift Beats All 18 ML (9 Shown)", pad=8)

    # --- Panel d: Multi-Horizon H = 60/90/110 min + Short-Cycle Inclusion Sensitivity ---
    ax = axes[1, 1]
    add_panel_label(ax, "d", x=-0.16, y=1.08)
    def get_mh(block_sub, model_sub):
        m = s7[s7["Audit_Block"].str.contains(block_sub, regex=False) & s7["Target_Model"].str.contains(model_sub, regex=False)]
        return float(m.iloc[0]["R2"])

    horizons = ["H = 60 min", "H = 90 min", "H = 110 min"]
    x_h = np.arange(3); wh = 0.19
    v_core  = [get_mh(f"H={H} min (6-Fold", f"V_{H} (m3) [SA-ARML-ET]") for H in (60, 90, 110)]
    v_all   = [get_mh("H=60 min (all dur", "V_60"), get_mh("H=90 min (all dur", "V_90"), v_core[2]]
    r_core  = [get_mh(f"H={H} min (6-Fold", f"Rt_{H} (10^12 m-1) [SA-MRML-ET]") for H in (60, 90, 110)]
    r_all   = [get_mh("H=60 min (all dur", "Rt_60"), get_mh("H=90 min (all dur", "Rt_90"), r_core[2]]
    r_ridge = [get_mh(f"H={H} min (6-Fold", f"Rt_{H} (10^12 m-1) [SA-MRML-Ridge]") for H in (60, 90, 110)]

    x_pos1 = np.array([0 - 1.5*wh, 1 - 1.5*wh, 2 - 1.0*wh])
    x_pos2 = np.array([0 - 0.5*wh, 1 - 0.5*wh, 2 + 0.0*wh])
    x_pos3 = np.array([0 + 0.5*wh, 1 + 0.5*wh])
    x_pos4 = np.array([0 + 1.5*wh, 1 + 1.5*wh, 2 + 1.0*wh])
    b1 = ax.bar(x_pos1, v_core,  width=wh, color="#1F5A96", edgecolor="#111827", lw=0.5, label=r"$V_H$ SA-ARML-ET (n=158)")
    b2 = ax.bar(x_pos2, r_core,  width=wh, color="#7A287B", edgecolor="#111827", lw=0.5, label=r"$R_{t,H}$ SA-MRML-ET (n=158)")
    b3 = ax.bar(x_pos3, r_all[:2], width=wh, color="#1A8F73", edgecolor="#111827", lw=0.5, hatch="///", label=r"$R_{t,H}$ incl. short (n=164/160)")
    b4 = ax.bar(x_pos4, r_ridge, width=wh, color="#E69F00", edgecolor="#111827", lw=0.5, label=r"$R_{t,H}$ SA-MRML-Ridge")
    for bars in [b1, b2, b3, b4]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.009, f"{h:.3f}", ha="center", va="bottom", fontsize=4.8, rotation=90)
    ax.set_xticks(x_h); ax.set_xticklabels(horizons, fontsize=7.0)
    ax.set_ylim(0.65, 1.09)
    ax.set_ylabel(r"6-Fold Run-Grouped CV $R^2$")
    ax.legend(loc="lower left", fontsize=5.35, frameon=True, facecolor="white", edgecolor="#E5E7EB", framealpha=0.92)
    ax.set_title("Multi-Horizon Accuracy & Short-Cycle Sensitivity", pad=8)

    save_fig(fig, "Figure_4")


# ==============================================================================
# FIGURE 5: CLEAN 13-FEATURE DOSE-ONLY OOF TREESHAP (ZERO DUMMY PSEUDO-INTERACTION!)
# ==============================================================================
def plot_figure_5():
    npz = np.load(os.path.join(DATA_DIR, "shap_oof_results.npz"), allow_pickle=True)
    Xa = npz["Xa"]
    sv_v = npz["shap_a_v"]
    sv_r = npz["shap_a_r"]
    inter_r = npz["shap_a_r_inter_mean"]
    proc_a = npz["proc_a"]
    stage_a = npz["stage_a"]
    fa_lbl = [str(x) for x in npz["feat_a_names"]]

    PRETTY_TEX = {
        "ln(Rt,25m)":       r"$\ln(R_{t,25\mathrm{m}})$",
        "Early Δln(Rt)":    r"Early $\Delta\ln(R_t)$",
        "Early dRt/dv":     r"Early $dR_t/dv$",
        "Early dLp/dt":     r"Early $dL_p/dt$",
        "Flow Q,25m":       r"Flow $Q_{25\mathrm{m}}$",
        "Early dQ/dt":      r"Early $dQ/dt$",
        "TMP,25m":          r"$\mathrm{TMP}_{25\mathrm{m}}$",
        "Early dTMP/dt":    r"Early $d\mathrm{TMP}/dt$",
        "Early Load v25":   r"Early Load $v_{25}$",
        "Early Curvature":  "Early Curvature",
        "PACl Dose":        "PACl Dose",
        "sPAC Dose":        "sPAC Dose",
        "O3 Dose":          r"O$_3$ Dose",
    }
    fa_tex = [PRETTY_TEX.get(k, k) for k in fa_lbl]

    fig, axes = plt.subplots(2, 2, figsize=(8.2, 6.7))
    plt.subplots_adjust(hspace=0.47, wspace=0.48)

    def plot_beeswarm(ax, X_mat, shap_mat, feat_names, top_k=9, title="", xlabel="OOF SHAP Attribution"):
        mean_abs = np.mean(np.abs(shap_mat), axis=0)
        order = np.argsort(mean_abs)[-top_k:]
        rng = np.random.default_rng(7)
        cmap = plt.cm.coolwarm
        for row_i, f_idx in enumerate(order):
            vals = shap_mat[:, f_idx]
            fvals = X_mat[:, f_idx]
            lo, hi = np.percentile(fvals, 5), np.percentile(fvals, 95)
            norm_f = np.clip((fvals - lo) / max(hi - lo, 1e-8), 0, 1)
            y_jit = row_i + rng.normal(0, 0.14, size=len(vals))
            ax.scatter(vals, y_jit, c=cmap(norm_f), s=11, alpha=0.80, edgecolors="none")
        ax.axvline(0, color="#374151", lw=0.85, ls="--")
        ax.set_yticks(range(top_k))
        ax.set_yticklabels([feat_names[i] for i in order], fontsize=7.0)
        ax.set_xlabel(xlabel)
        ax.set_title(title, pad=8)
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=mpl.colors.Normalize(0, 1))
        cb = plt.colorbar(sm, ax=ax, fraction=0.042, pad=0.02, aspect=18)
        cb.set_ticks([0.05, 0.95]); cb.set_ticklabels(["Low", "High"])
        cb.ax.tick_params(labelsize=6.2, length=0)
        cb.set_label("Feature", fontsize=6.2, labelpad=-6)

    add_panel_label(axes[0, 0], "a", x=-0.34, y=1.08)
    plot_beeswarm(axes[0, 0], Xa, sv_v, fa_tex, top_k=9,
                  title="Task A1 Mult. Degradation Diagnostic (13-Feat ET)",
                  xlabel="OOF SHAP on Remaining Flow Ratio")
    axes[0, 0].annotate("Low-TMP/low-$Q_{25}$ startup\ntransients ($q_{\\mathrm{rat}}$ up to 2.9$\\times$)",
                        xy=(0.75, 8.0), xytext=(0.16, 4.1),
                        fontsize=5.4, color="#1F5A96", fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="#D1D5DB", lw=0.5, alpha=0.92),
                        arrowprops=dict(arrowstyle="->", color="#1F5A96", lw=0.85))

    add_panel_label(axes[0, 1], "b", x=-0.36, y=1.08)
    plot_beeswarm(axes[0, 1], Xa, sv_r, fa_tex, top_k=9,
                  title=r"Task A2 Attribution: 13-Feat SA-MRML-ET ($z_{110}$)",
                  xlabel=r"OOF SHAP on $\ln(R_{t,110}/R_{t,25})$")

    ax_c = axes[1, 0]
    add_panel_label(ax_c, "c", x=-0.20, y=1.08)
    idx_dlp = fa_lbl.index("Early dLp/dt")
    x_dlp = Xa[:, idx_dlp]
    y_sh  = sv_r[:, idx_dlp]
    for p, stg_f, lbl, clr, mk in [
        ("PAC",      None,    "PACl (Flood)",      PAL["PAC"],      "o"),
        ("PAC+sPAC", None,    "PACl+sPAC (Flood)", PAL["PAC+sPAC"], "o"),
        ("O3",       "Early", r"O$_3$ Early",      PAL["O3_Early"], "s"),
        ("O3",       "Late",  r"O$_3$ Late Hard.", PAL["O3_Late"],  "^"),
    ]:
        m = (proc_a == p) if stg_f is None else ((proc_a == p) & (stage_a == stg_f))
        ax_c.scatter(x_dlp[m], y_sh[m], s=21, alpha=0.80, marker=mk, color=clr, edgecolors="white", lw=0.35, label=lbl)
    q_edges = np.percentile(x_dlp, np.linspace(2, 98, 9))
    bx, by = [], []
    for i in range(len(q_edges) - 1):
        m = (x_dlp >= q_edges[i]) & (x_dlp <= q_edges[i + 1])
        if m.sum() >= 4:
            bx.append(np.median(x_dlp[m])); by.append(np.median(y_sh[m]))
    ax_c.plot(bx, by, color="#111827", lw=1.6, marker="s", ms=3.5, label="Median trend")
    ax_c.axhline(0, color="#6B7280", ls="--", lw=0.8)
    ax_c.axvline(0, color="#9CA3AF", ls=":", lw=0.8)
    ax_c.axvspan(-0.25, 0.25, color="#FCE4D4", alpha=0.45, zorder=0)
    ax_c.annotate("Near-zero slope deadband\n(23/30 Late-O$_3$)", xy=(-0.05, -0.025), xytext=(-2.35, -0.105),
                  fontsize=5.4, color=PAL["O3_Late"], fontweight="bold",
                  bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.88),
                  arrowprops=dict(arrowstyle="->", color=PAL["O3_Late"], lw=0.85))
    ax_c.set_xlim(np.percentile(x_dlp, 1) - 0.35, 0.25)
    ax_c.set_xlabel(r"Early Permeability Slope $dL_p/dt$ (LMH bar$^{-1}$ min$^{-1}$)")
    ax_c.set_ylabel(r"OOF SHAP Attribution for $z_{110}$")
    ax_c.legend(loc="lower left", fontsize=5.6)
    ax_c.set_title(r"Early-Slope Dependence & Late-O$_3$ Deadband", pad=8)

    ax_d = axes[1, 1]
    add_panel_label(ax_d, "d", x=-0.34, y=1.08)
    top7 = np.argsort(np.mean(np.abs(sv_r), axis=0))[-7:][::-1]
    mat7 = inter_r[np.ix_(top7, top7)] * 1000.0
    im = ax_d.imshow(np.sqrt(np.maximum(mat7, 0)), cmap="YlGnBu", aspect="auto")
    lbl7 = [fa_tex[i] for i in top7]
    ax_d.set_xticks(range(7)); ax_d.set_xticklabels(lbl7, rotation=36, ha="right", fontsize=6.4)
    ax_d.set_yticks(range(7)); ax_d.set_yticklabels(lbl7, fontsize=6.4)
    vmax_s = np.sqrt(mat7.max())
    for r in range(7):
        for c in range(7):
            v = mat7[r, c]
            ax_d.text(c, r, f"{v:.1f}", ha="center", va="center", fontsize=5.9,
                      color="white" if np.sqrt(max(v, 0)) > vmax_s * 0.58 else "#111827")
    cb = plt.colorbar(im, ax=ax_d, fraction=0.046, pad=0.03)
    vmax_orig = mat7.max()
    cb_ticks_orig = [t for t in [0, 5, 15, 35, 60, 100] if t <= vmax_orig * 1.05]
    cb.set_ticks([np.sqrt(t) for t in cb_ticks_orig])
    cb.set_ticklabels([str(t) for t in cb_ticks_orig])
    cb.set_label(r"Mean |SHAP Inter.| ($\times 10^{-3}$, $\sqrt{\cdot}$ scale)", fontsize=6.1)
    cb.ax.tick_params(labelsize=6.1)
    ax_d.set_title("Top 7 of 13 Physical–Dose Interactions", pad=8)

    save_fig(fig, "Figure_5")


# ==============================================================================
# FIGURE 6: PARETO (+RIDGE), DUAL-AXIS PHASE MAP, SCOPE 2/3 CARBON & POSTERIOR BOUND
# ==============================================================================
def plot_figure_6():
    pf   = pd.read_csv(os.path.join(DATA_DIR, "nsga2_pareto_front.csv"))
    t4   = pd.read_csv(os.path.join(TBL_DIR, "Table_4_ClosedLoop_LowCarbon_Optimization.csv"))
    sens = pd.read_csv(os.path.join(TBL_DIR, "Table_S10_Carbon_Sensitivity_Municipal_Scaleup.csv"))
    bw   = pd.read_csv(os.path.join(DATA_DIR, "backwash_148_master.csv"))
    ph   = np.load(os.path.join(DATA_DIR, "phase_diagram_ebw_etap.npz"))

    fig, axes = plt.subplots(2, 2, figsize=(8.5, 7.0))
    plt.subplots_adjust(hspace=0.52, wspace=0.40)

    # --- Panel a: 4-Regime Conserving Pareto + Simple Rule vs SA-MRML-ET vs SA-MRML-Ridge ---
    ax = axes[0, 0]
    add_panel_label(ax, "a", x=-0.16, y=1.10)
    for rgrp, mk in [("PAC", "o"), ("PAC+sPAC", "^"), ("O3_Early", "s"), ("O3_Late", "v")]:
        sub = pf[pf["RegimeGroup"] == rgrp].sort_values("CO2_Nat_g_m3")
        sc = ax.scatter(sub["CO2_Nat_g_m3"], sub["NetProd_m3_d"], c=sub["PeakRt_1e12"],
                        cmap="viridis_r", vmin=6, vmax=23, s=13, marker=mk, alpha=0.80, edgecolors="none")
        ax.plot(sub["CO2_Nat_g_m3"], sub["NetProd_m3_d"], color=PAL[rgrp], lw=0.8, alpha=0.55)
        r_fix = t4[(t4.RegimeGroup == rgrp) & (t4.Strategy.str.startswith("Actual"))].iloc[0]
        r_90  = t4[(t4.RegimeGroup == rgrp) & (t4.Strategy.str.startswith("Fixed 90"))].iloc[0]
        r_kn  = t4[(t4.RegimeGroup == rgrp) & (t4.Strategy.str.startswith("NSGA"))].iloc[0]
        r_et  = t4[(t4.RegimeGroup == rgrp) & (t4.Strategy.str.startswith("SA-MRML-ET"))].iloc[0]
        r_rg  = t4[(t4.RegimeGroup == rgrp) & (t4.Strategy.str.startswith("SA-MRML-Ridge"))].iloc[0]
        ax.scatter(r_fix["CO2_Nat_g_m3"], r_fix["NetProd_m3_d"], marker="s", s=38, color="white", edgecolors="#111827", lw=1.0, zorder=6)
        ax.scatter(r_90["CO2_Nat_g_m3"],  r_90["NetProd_m3_d"],  marker="o", s=24, color="#E5E7EB", edgecolors="#374151", lw=0.75, zorder=6)
        ax.scatter(r_kn["CO2_Nat_g_m3"],  r_kn["NetProd_m3_d"],  marker="*", s=110, color="#F59E0B", edgecolors="#111827", lw=0.65, zorder=7)
        ax.scatter(r_et["CO2_Nat_g_m3"],  r_et["NetProd_m3_d"],  marker="D", s=28, color="#7A287B", edgecolors="white", lw=0.65, zorder=8)
        ax.scatter(r_rg["CO2_Nat_g_m3"],  r_rg["NetProd_m3_d"],  marker="^", s=28, color="#0284C7", edgecolors="white", lw=0.55, zorder=8)
        ax.annotate("", xy=(r_et["CO2_Nat_g_m3"], r_et["NetProd_m3_d"]),
                    xytext=(r_fix["CO2_Nat_g_m3"], r_fix["NetProd_m3_d"]),
                    arrowprops=dict(arrowstyle="-|>", color=PAL[rgrp], lw=0.95, ls="--"))

    h_fix = ax.scatter([], [], marker="s", s=30, color="white", edgecolors="#111827", lw=0.95, label="Actual Fixed")
    h_90  = ax.scatter([], [], marker="o", s=22, color="#E5E7EB", edgecolors="#374151", lw=0.75, label="Fixed 90-min")
    h_kn  = ax.scatter([], [], marker="*", s=65, color="#F59E0B", edgecolors="#111827", lw=0.55, label="NSGA-II Knee (OOF)")
    h_et  = ax.scatter([], [], marker="D", s=26, color="#7A287B", edgecolors="white", lw=0.55, label="SA-MRML-ET (+Keep)")
    h_rg  = ax.scatter([], [], marker="^", s=26, color="#0284C7", edgecolors="white", lw=0.55, label="SA-MRML-Ridge (+Keep)")
    ax.legend(handles=[h_fix, h_90, h_kn, h_et, h_rg], loc="upper right", fontsize=5.2)

    ax.text(55.5, 29.5, "PACl: Knee +18.7%\nET/Ridge +12.3%", fontsize=5.4, fontweight="bold", color=PAL["PAC"])
    ax.text(60.5, 24.8, r"O$_3$ Early (+0.2–1.5%)", fontsize=5.4, fontweight="bold", color=PAL["O3_Early"])
    ax.text(78.2, 22.8, "PACl+sPAC:\nKnee +10.6%\nET +6.8%/Rg +8.7%", fontsize=5.25, fontweight="bold", color=PAL["PAC+sPAC"])
    ax.text(75.5, 13.7, r"O$_3$ Late Hardened" + "\n(ET 78% Keep;\nOracle 100% Keep)", fontsize=5.3, fontweight="bold", color=PAL["O3_Late"])

    cb = plt.colorbar(sc, ax=ax, fraction=0.044, pad=0.02)
    cb.set_label(r"Peak $R_t$ (10$^{12}$ m$^{-1}$)", fontsize=6.4)
    cb.ax.tick_params(labelsize=6.1)
    ax.set_xlabel(r"Pure-Process Carbon (g CO$_2$-eq m$^{-3}$, 2022 Nat.)")
    ax.set_ylabel(r"Conserving Net Productivity (m$^3$ d$^{-1}$)")
    ax.set_xlim(48, 102); ax.set_ylim(10.8, 32.4)
    ax.set_title("Conserving Pareto Fronts (Rules Match ML)", pad=10)

    # --- Panel b: DUAL-AXIS 2D (E_bw [Wh & Wh m^-2], eta_p) Phase Map (UNAMBIGUOUS COLORBAR!) ---
    ax = axes[0, 1]
    add_panel_label(ax, "b", x=-0.16, y=1.18)
    ebg = ph["ebw_grid"] * 1000.0
    epg = ph["etap_grid"] * 100.0
    Z_pg = ph["Z_pgml_dsec"]
    Z_90 = ph["Z_f90_dsec"]
    eb_c_pg = float(ph["ebw_crit_pgml_060"]) * 1000.0
    eb_c_90 = float(ph["ebw_crit_f90_060"]) * 1000.0
    eb_c_pg_m2 = float(ph["ebw_crit_pgml_060_m2"])
    eb_c_90_m2 = float(ph["ebw_crit_f90_060_m2"])

    EB, EP = np.meshgrid(ebg, epg)
    cf = ax.contourf(EB, EP, Z_pg, levels=np.linspace(-12, 8, 21), cmap="RdBu_r", extend="both")
    cs0 = ax.contour(EB, EP, Z_pg, levels=[0.0], colors=["#111827"], linewidths=1.8)
    ax.clabel(cs0, fmt={0.0: "SA-MRML-ET 0%"}, inline=True, fontsize=5.35, manual=[(35.0, 62.5)])
    ax.contour(EB, EP, Z_90, levels=[0.0], colors=["#0F5C49"], linestyles="--", linewidths=1.6)
    ax.annotate(f"Fixed 90m 0%\n({eb_c_90:.1f} Wh | {eb_c_90_m2:.2f} Wh m$^{{-2}}$)", xy=(eb_c_90, 60.0), xytext=(31.5, 72.0),
                ha="left", va="center", fontsize=4.8, fontweight="bold", color="#0F5C49",
                bbox=dict(boxstyle="round,pad=0.11", fc="white", ec="none", alpha=0.90),
                arrowprops=dict(arrowstyle="->", color="#0F5C49", lw=0.85))

    ax.scatter([15.0, 45.0, eb_c_90], [60.0, 60.0, 60.0], s=[40, 40, 32],
               color=["#1F5A96", "#B91C1C", "#0F5C49"], edgecolors="white", lw=0.85, zorder=7)
    ax.text(11.0, 62.5, "Lower bound (15 Wh)\nFrozen $-$8.8% | Re-Opt $-$9.7%", fontsize=4.8, fontweight="bold", color="#0F2C59",
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.88))
    ax.annotate("45 Wh: ET +3.0%\n(90m $-$1.2%)", xy=(45.0, 59.5), xytext=(28.5, 49.5),
                ha="left", va="center", fontsize=4.95, fontweight="bold", color="#991B1B",
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.88),
                arrowprops=dict(arrowstyle="->", color="#991B1B", lw=0.8))
    ax.text(11.0, 46.5, "PACl+sPAC 90 Wh:\n+8.4% frozen | +4.7% re-opt", fontsize=4.75, color="#111827",
            bbox=dict(boxstyle="round,pad=0.12", fc="#F9FAFB", ec="#9CA3AF", lw=0.5, alpha=0.90))

    cb2 = plt.colorbar(cf, ax=ax, fraction=0.044, pad=0.02)
    cb2.set_label(r"SA-MRML-ET $\Delta\mathrm{SEC}_{\mathrm{proc}}$ (% vs Fixed)", fontsize=6.1)
    cb2.ax.tick_params(labelsize=6.0)
    ax.set_xlim(10, 55)
    ax.set_xlabel(r"Standard 15s+30s Backwash Energy $E_{\mathrm{bw}}$ (Wh event$^{-1}$)")
    ax.set_ylabel(r"Feed Pump Wire-to-Water Efficiency $\eta_p$ (%)")
    # Secondary TOP x-axis: Membrane-Area-Normalized Energy (Wh m^-2 event^-1)!
    ax_top = ax.twiny()
    ax_top.spines["top"].set_visible(True)
    ax_top.spines["right"].set_visible(False)
    ax_top.set_xlim(10.0 / 11.4, 55.0 / 11.4)
    ax_top.set_xlabel(r"Area-Normalized $E_{\mathrm{bw}}/A$ (Wh m$^{-2}$ event$^{-1}$, $A=11.4$ m$^2$)", fontsize=6.6, labelpad=4)
    ax_top.tick_params(labelsize=6.4)
    ax.set_title(rf"PACl Phase Map ($E_{{\mathrm{{bw}}}}^*$: {eb_c_pg:.1f} / {eb_c_90:.1f} Wh)", pad=22)

    # --- Panel c: UPGRADED TO SCOPE 2 / SCOPE 3 CARBON FOOTPRINT COMPARISON (Table S11!) ---
    ax = axes[1, 0]
    add_panel_label(ax, "c", x=-0.24, y=1.08)
    # Tiered horizontal ranges contrasting scheduling delta, skid dilution artifact, Scope 2, and Scope 3!
    items = [
        ("sPAC + Milling\n(Scope 3, Lit.)",         26.5, 120.0, "#B91C1C", "26.5–120 (dominates)"),
        ("UF Hydraulic Base\n(Scope 2, Obs. Pilot)", 42.7, 101.8, "#1F5A96", "42.7–101.8"),
        ("PACl Coagulant\n(Scope 3, Form Span)",     2.0,  18.0, "#1A8F73", "2.0–18.0"),
        (r"On-site O$_3$ Gen." + "\n(Scope 2, Lit.)", 2.2,  10.2, "#E69F00", "2.2–10.2"),
        ("SA-MRML-ET ΔCO$_2$\n(Nat., 15–90 Wh)",    -4.1,   7.7, "#7A287B", "−4.1 to +7.7 (F60 Late-O$_3$: +30.6)"),
        ("+0.12 kW Aux. Bias\n(PACl Artifact)",     -5.2,   0.0, "#F59E0B", "−5.2 (dilution artifact)"),
    ][::-1]
    y_c = np.arange(len(items))
    for yi, (lbl, lo, hi, clr, txt) in enumerate(items):
        if lo < 0 and hi > 0:
            ax.barh(yi, hi - lo, left=lo, height=0.56, color=clr, edgecolor="#111827", lw=0.6, alpha=0.85)
        elif lo < 0:
            ax.barh(yi, hi - lo, left=lo, height=0.56, color=clr, edgecolor="#92400E", lw=0.6, hatch="///", alpha=0.88)
        else:
            ax.barh(yi, hi - lo, left=lo, height=0.56, color=clr, edgecolor="#111827", lw=0.6, alpha=0.85)
        x_txt = max(hi, 0) + 2.2
        ax.text(x_txt, yi, txt, va="center", ha="left", fontsize=5.2, fontweight="bold",
                color="#991B1B" if "dominates" in txt else ("#92400E" if "artifact" in txt else "#1F2937"))
    ax.axvline(0, color="#111827", lw=0.9)
    ax.set_yticks(y_c)
    ax.set_yticklabels([x[0] for x in items], fontsize=5.9)
    ax.set_xlim(-10, 178)
    ax.set_xlabel(r"Carbon Intensity / Marginal $\Delta$CO$_2$-eq (g CO$_2$-eq m$^{-3}$)")
    ax.set_title("Scope 2/3 Carbon Context vs Scheduling & Dilution Bias", pad=8)

    # --- Panel d: CONVERGED POSTERIOR HARDENED BOUND (Run-Cluster 95% CI 2.70-7.10x + eta_R = 30%!) ---
    ax = axes[1, 1]
    add_panel_label(ax, "d", x=-0.16, y=1.08)
    rel_thr = 7.05
    rci_lo, rci_hi = 2.70, 7.10

    ax.axvspan(0.85, rel_thr, ymin=0.469, ymax=1.0,   color="#DCE8F4", alpha=0.35)
    ax.axvspan(0.85, rel_thr, ymin=0.0,   ymax=0.469, color="#D9EFE9", alpha=0.35)
    # Run-cluster bootstrap 95% CI band [2.70, 7.10]
    ax.axvspan(rci_lo, rci_hi, ymin=0.0, ymax=1.0, color="#FCA5A5", alpha=0.18, label="Run-Cluster 95% CI (2.70–7.10$\\times$)")
    ax.axvspan(rel_thr, 23.0,  ymin=0.0, ymax=1.0, color="#FCE4D4", alpha=0.52)

    for p, stg_f, lbl, clr, mk in [
        ("PAC",      None,    "PACl",          PAL["PAC"],      "o"),
        ("PAC+sPAC", None,    "PACl+sPAC",     PAL["PAC+sPAC"], "o"),
        ("O3",       "Early", r"O$_3$ Early",  PAL["O3_Early"], "s"),
        ("O3",       "Late",  r"O$_3$ Late",   PAL["O3_Late"],  "^"),
    ]:
        sub = bw[bw.proc == p] if stg_f is None else bw[(bw.proc == p) & (bw.stage == stg_f)]
        ax.scatter(sub["rt1_init_rel"], 100.0 * sub["Res_drop_frac"], s=18, alpha=0.80,
                   marker=mk, color=clr, edgecolors="white", lw=0.35, label=lbl)

    ax.axvline(rel_thr, color="#B91C1C", ls="--", lw=1.2)
    xfrac = (np.log10(rel_thr) - np.log10(0.9)) / (np.log10(23.0) - np.log10(0.9))
    ax.axhline(46.9, xmax=xfrac, color="#0F5C49", ls=":", lw=0.95)
    ax.axhline(30.0, color="#374151", ls="-.", lw=1.0)
    ax.text(6.65, 48.2, r"$Q_{25}$=47%", ha="right", va="bottom", fontsize=5.0, fontweight="bold", color="#0F5C49",
            bbox=dict(boxstyle="round,pad=0.07", fc="white", ec="none", alpha=0.86))
    ax.text(0.96, 31.3, r"ROC label $\eta_R = 30\%$", ha="left", va="bottom", fontsize=5.1, fontweight="bold", color="#374151",
            bbox=dict(boxstyle="round,pad=0.07", fc="white", ec="none", alpha=0.88))
    ax.text(0.96, 97, "Zone I (n=94)\nResponsive", va="top", ha="left", fontsize=5.0, fontweight="bold", color="#1F5A96",
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.88))
    ax.text(0.96, 3.0, "Zone II (n=32)\nModerate Stripping", va="bottom", ha="left", fontsize=5.0, fontweight="bold", color="#0F5C49",
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.88))
    ax.text(7.55, 76, "Zone III (n=22): Hardened\n7.05$\\times$ [Run CI 2.70–7.10]\n(21 Late-O$_3$; posterior\nbound, not preventive CIP;\nOct 15–18 unlogged gap)",
            va="top", ha="left", fontsize=4.85, fontweight="bold", color="#B91C1C",
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.88))
    ax.annotate("Post-overload\nflush (88%)", xy=(19.3, 88.4), xytext=(11.2, 92.0),
                fontsize=5.0, color=PAL["PAC+sPAC"], fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=PAL["PAC+sPAC"], lw=0.75))
    format_clean_log(ax, axis="x", ticks=(1, 2, 4, 7, 12, 20))
    ax.set_xlim(0.9, 23.0); ax.set_ylim(0, 102)
    ax.set_xlabel(r"Relative Resistance $R_{t1,\mathrm{init}} / R_{\mathrm{base,ref}}$ ($R_{\mathrm{base,ref}}=1.74\times 10^{12}$ m$^{-1}$)")
    ax.set_ylabel("Backwash Resistance Stripping (%)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, -0.25), ncol=3, fontsize=5.35, handletextpad=0.25, columnspacing=0.65)
    ax.set_title(r"Posterior Extreme-Hardening Bound (Run-Cluster 95% CI)", pad=8)

    save_fig(fig, "Figure_6")


if __name__ == "__main__":
    plot_figure_3()
    plot_figure_4()
    plot_figure_5()
    plot_figure_6()
    print("v5 Main Figures 3-6 COMPLETED cleanly.")
