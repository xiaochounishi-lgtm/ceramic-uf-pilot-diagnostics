"""
05_plot_figures_4_to_6.py (v3 — P0/P1/P2 Option-1 Hardened)
===========================================================
Publication-grade (600 DPI PNG + Vector PDF & SVG) plotting script for Figures 4-6
and Graphical Abstract of the JES manuscript.
Fixes EVERY P0, P1, and P2 Option-1 figure finding:
  - Fig. 4a: Matched model points + intervals (SA-ARML-GPR points + 95% intervals,
    noting SA-ARML-ET top R^2=0.919 vs Direct-ET 0.902 & SA-MRML-ET 0.836).
  - Fig. 4b: FIXED point-vs-interval mismatch! Plots SA-MRML-ET points paired with its
    OWN Run-Grouped Cross-Conformal 95% intervals (PICP95=94.3%, NMPIW=23.1%).
  - Fig. 4c: Includes SA-MRML-Huber alongside all key Task B1 models & Zero-Drift (all
    exact 3-decimal MAE aligned with Table 3 & Table S2).
  - Fig. 4d: Strict SAME-SAMPLE paired metrics for BOTH All 148 and n=145 (excl. 3 jumps).
  - Fig. 5a-d: Primary SA-MRML-ET OOF TreeSHAP predictive attribution (15 non-redundant
    features, ZERO 'causal' claims; annotates Fig. 5a low-Q startup transient & Fig. 5c
    late-O3 deadband upturn).
  - Fig. 6a: ALL 4 regime groups (PACl, PACl+sPAC, O3 Early, O3 Late) conservative Pareto
    fronts with distinct labels for OOF Run-CV NSGA-II Knee vs SA-MRML.
  - Fig. 6b: NEW 2D (E_bw, eta_p) pure-process SEC break-even phase diagram with exact
    Delta SEC_proc = 0% zero-crossing contours (SA-MRML E_bw*=0.0368, Fixed 90m 0.0450 kWh)!
  - Fig. 6c: 4-regime 2022 grid carbon trade-off explicitly labeled 'SA-MRML vs. Actual Fixed',
    contrasting conservative E_bw=0.045, physical lower E_bw=0.015, and +0.12 kW dilution trap.
  - Fig. 6d: Non-circular ROC Three-Zone Map on dimensionless Rt1_init / Rm_ref (top axis
    25 C equiv. 10^12 m^-1), 95% bootstrap boundary band, 'Youden = 0.648' (no clash with flux J!),
    and annotated PACl+sPAC 88.4% post-overload outlier.
  - Graphical Abstract: Rebuilt for P2 Option-1 (Card 1 Dual-Channel Hydraulics & Full-Cycle NLS,
    Card 2 State-Anchored ML + Honest Zero-Drift OOD Boundary, Card 3 2D Phase Map & Non-Circular
    ROC with Fixed 90-min benchmark and 'Youden = 0.648').
"""

import os
import warnings
warnings.filterwarnings("ignore")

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
    "legend.fontsize": 6.4,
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
RGRP_SHORT = ["PACl", "PACl+sPAC", r"O$_3$ Early", r"O$_3$ Late"]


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
# FIGURE 4: LEAK-FREE FIXED-HORIZON TASK A & PRE-BW TASK B (MATCHED UQ & PAIRED)
# ==============================================================================
def plot_figure_4():
    oa = pd.read_csv(os.path.join(DATA_DIR, "oof_taskA_cycles.csv"))
    ob = pd.read_csv(os.path.join(DATA_DIR, "oof_taskB_backwash.csv"))
    w_df = pd.read_csv(os.path.join(TBL_DIR, "Table_S8_Wilcoxon_Significance_Tests.csv"))

    fig, axes = plt.subplots(2, 2, figsize=(8.1, 6.5))
    plt.subplots_adjust(hspace=0.46, wspace=0.37)

    # --- Panel a: Task A1 Fixed-Horizon V_110 (Matched SA-ARML-GPR points + 95% UQ!) ---
    ax = axes[0, 0]
    add_panel_label(ax, "a", x=-0.16, y=1.08)
    yt  = oa["V_110_true"].values
    yp  = oa["V_SA-ARML-GPR"].values
    ylo = oa["V_SA-ARML-GPR_lo"].values
    yhi = oa["V_SA-ARML-GPR_hi"].values
    r2_ag = r2_score(yt, yp); mae_ag = mean_absolute_error(yt, yp)
    r2_ae = r2_score(yt, oa["V_SA-ARML-ET"].values)
    r2_de = r2_score(yt, oa["V_Direct-ET"].values)
    r2_me = r2_score(yt, oa["V_SA-MRML-ET"].values)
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
            f"6-Fold Run-Grouped OOF (n={len(oa)})\n"
            + rf"SA-ARML-GPR: $R^2$={r2_ag:.3f}, MAE={mae_ag:.3f} m$^3$" + "\n"
            + f"95% UQ: PICP={cov_v:.1f}% | NMPIW={nmpiw_v:.1f}%\n"
            + rf"SA-ARML-ET: {r2_ae:.3f} | Direct-ET: {r2_de:.3f}" + "\n"
            + rf"SA-MRML-ET: {r2_me:.3f}",
            transform=ax.transAxes, va="top", ha="left", fontsize=5.55,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#D1D5DB", lw=0.7, alpha=0.92))
    ax.set_xlim(lims); ax.set_ylim(lims)
    ax.set_xlabel(r"Observed Fixed-Horizon Volume $V_{110}$ (m$^3$)")
    ax.set_ylabel(r"Predicted $V_{110}$ from First 25 min (m$^3$)")
    ax.legend(loc="lower right", fontsize=6.0)
    ax.set_title(r"Task A1: Leak-Free $V_{110}$ Forecast (SA-ARML-GPR +UQ)", pad=8)

    # --- Panel b: Task A2 Fixed-Horizon Rt_110 (MATCHED SA-MRML-ET points + OWN Conformal 95% intervals!) ---
    ax = axes[0, 1]
    add_panel_label(ax, "b", x=-0.18, y=1.08)
    rt_t  = oa["rt_110_true"].values
    rt_et = oa["Rt_SA-MRML-ET"].values
    rt_lo = oa["Rt_SA-MRML-ET_cp_lo"].values
    rt_hi = oa["Rt_SA-MRML-ET_cp_hi"].values
    r2_et_r = r2_score(rt_t, rt_et); mae_et_r = mean_absolute_error(rt_t, rt_et)
    r2_det  = r2_score(rt_t, oa["Rt_Direct-Log-ET"].values)
    r2_aet  = r2_score(rt_t, oa["Rt_SA-ARML-ET"].values)
    r2_gpr  = r2_score(rt_t, oa["Rt_SA-MRML-GPR"].values)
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
            rf"SA-MRML-ET: $R^2$={r2_et_r:.3f}, MAE={mae_et_r:.3f} $\times 10^{{12}}$ m$^{{-1}}$" + "\n"
            + rf"Own CP 95%: PICP={cov_r:.1f}%, NMPIW={nmpiw_r:.1f}%, MedW={medw_r:.0f}%" + "\n"
            + rf"vs Direct-Log-ET ({r2_det:.3f}; run $p_{{\mathrm{{Holm}}}}$={w_a2_dl.RunCluster_p_Holm:.3f})" + "\n"
            + rf"SA-MRML-GPR: $R^2$={r2_gpr:.3f} (NMPIW 17.6%, MedW 87%)",
            transform=ax.transAxes, va="top", ha="left", fontsize=5.25,
            bbox=dict(boxstyle="round,pad=0.24", fc="white", ec="#D1D5DB", lw=0.7, alpha=0.92))
    ax.set_xlabel(r"Observed $R_{t,110}$ (10$^{12}$ m$^{-1}$)")
    ax.set_ylabel(r"Predicted $R_{t,110}$ from 25 min (10$^{12}$ m$^{-1}$)")
    ax.legend(loc="lower right", fontsize=6.0)
    ax.set_title(r"Task A2: SA-MRML-ET $R_{t,110}$ (+Own Conformal UQ)", pad=8)

    # --- Panel c: Task B1 ALL Key Models (INCLUDES SA-MRML-Huber AND SA-ARML-RF 1.162!) ---
    ax = axes[1, 0]
    add_panel_label(ax, "c", x=-0.16, y=1.08)
    rt2_t = ob["rt2_true"].values
    comp_models = [
        ("Direct\nGPR",   ob["Rt2_Direct-Log-GPR"].values,  "#B0B7C0"),
        ("Direct\nHGBR",  ob["Rt2_Direct-Log-HGBR"].values, "#9CA3AF"),
        ("Direct\nRF",    ob["Rt2_Direct-Log-RF"].values,   "#6B7280"),
        ("MRML\nGPR",     ob["Rt2_SA-MRML-GPR"].values,     "#C4B5FD"),
        ("MRML\nHuber",   ob["Rt2_SA-MRML-Huber"].values,   "#9D5FB0"),
        ("MRML\nRF",      ob["Rt2_SA-MRML-RF"].values,      "#7A287B"),
        ("ARML\nRF",      ob["Rt2_SA-ARML-RF"].values,      "#1A8F73"),
        ("Zero-\nDrift",  ob["rt1_init"].values,            "#4C8CC8"),
    ]
    maes = [mean_absolute_error(rt2_t, m[1]) for m in comp_models]
    r2s  = [r2_score(rt2_t, m[1]) for m in comp_models]
    x_m = np.arange(len(comp_models))
    bars = ax.bar(x_m, maes, width=0.62, color=[m[2] for m in comp_models], edgecolor="#1F2937", lw=0.6)
    for bar, mval, rv in zip(bars, maes, r2s):
        ax.text(bar.get_x() + bar.get_width() / 2, mval + 0.06, f"{mval:.3f}\n({rv:.2f})",
                ha="center", va="bottom", fontsize=4.85, color="#111827")
    w_rf = w_df[(w_df.Task == "B1_PostBW_Rt2") & (w_df.Model_B == "Direct-Log-RF")].iloc[0]
    w_zd = w_df[(w_df.Task == "B1_PostBW_Rt2") & (w_df.Model_A == "SA-MRML-RF") & (w_df.Model_B == "Zero-Drift Baseline")].iloc[0]
    ax.plot([2, 2, 5, 5], [2.42, 2.54, 2.54, 2.42], color="#7A287B", lw=0.95)
    ax.text(3.5, 2.58, rf"$-$31.7% vs Direct-RF" + f"\n(cycle $p={w_rf.Cycle_p_Holm:.1e}$, run $p={w_rf.RunCluster_p_Holm:.2f}$)",
            ha="center", va="bottom", fontsize=5.2, fontweight="bold", color="#7A287B")
    ax.text(6.45, 1.88, f"vs Zero-Drift:\nrun $p$={w_zd.RunCluster_p_Holm:.2f} (n.s.)",
            ha="center", va="bottom", fontsize=5.1, color="#1F5A96", style="italic")
    ax.text(0.98, 0.96, "Bar labels: MAE ($R^2$)", transform=ax.transAxes, ha="right", va="top",
            fontsize=5.2, color="#4B5563", bbox=dict(boxstyle="round,pad=0.14", fc="#F9FAFB", ec="#E5E7EB", lw=0.5))
    ax.set_xticks(x_m); ax.set_xticklabels([m[0] for m in comp_models], fontsize=5.55)
    ax.set_ylabel(r"Pre-BW $R_{t2,\mathrm{init}}$ MAE (10$^{12}$ m$^{-1}$)")
    ax.set_ylim(0, 3.72)
    ax.set_title("Task B1: Pre-BW Models vs Zero-Drift (MAE & $R^2$)", pad=8)

    # --- Panel d: Task B1 Parity (STRICT SAME-SAMPLE PAIRED n=148 & n=145 COMPARISON!) ---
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

    save_fig(fig, "Figure_4_PGML_Forecasting_and_Uncertainty")


# ==============================================================================
# FIGURE 5: PRIMARY MODEL (SA-MRML-ET) OOF TREESHAP PREDICTIVE ATTRIBUTION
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
        "Regime: PACl":     "Regime: PACl",
        "Regime: PACl+sPAC":"Regime: PACl+sPAC",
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

    # Panel a: Task A1 Multiplicative Degradation Diagnostic (SA-MRML-ET flow-ratio SHAP)
    add_panel_label(axes[0, 0], "a", x=-0.34, y=1.08)
    plot_beeswarm(axes[0, 0], Xa, sv_v, fa_tex, top_k=9,
                  title="Task A1 Mult. Degradation Diagnostic (SA-MRML-ET)",
                  xlabel="OOF SHAP on Remaining Flow Ratio")
    axes[0, 0].annotate("Low-TMP/low-$Q_{25}$ startup\ntransients ($q_{\\mathrm{rat}}$ up to 2.9$\\times$)",
                        xy=(0.76, 8.0), xytext=(0.18, 4.2),
                        fontsize=5.4, color="#1F5A96", fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="#D1D5DB", lw=0.5, alpha=0.92),
                        arrowprops=dict(arrowstyle="->", color="#1F5A96", lw=0.85))

    # Panel b: Task A2 Primary Recommended SA-MRML-ET OOF TreeSHAP
    add_panel_label(axes[0, 1], "b", x=-0.36, y=1.08)
    plot_beeswarm(axes[0, 1], Xa, sv_r, fa_tex, top_k=9,
                  title=r"Task A2 Attribution: SA-MRML-ET ($z_{110}$)",
                  xlabel=r"OOF SHAP on $\ln(R_{t,110}/R_{t,25})$")

    # Panel c: Nonlinear dependence of Early dLp/dt with explicit Late-O3 deadband annotation!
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
    ax_c.annotate("10 kPa deadband\n(23/30 Late-O$_3$)", xy=(-0.05, -0.025), xytext=(-2.2, -0.105),
                  fontsize=5.5, color=PAL["O3_Late"], fontweight="bold",
                  bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.88),
                  arrowprops=dict(arrowstyle="->", color=PAL["O3_Late"], lw=0.85))
    ax_c.set_xlim(np.percentile(x_dlp, 1) - 0.35, 0.25)
    ax_c.set_xlabel(r"Early Permeability Slope $dL_p/dt$ (LMH bar$^{-1}$ min$^{-1}$)")
    ax_c.set_ylabel(r"OOF SHAP Attribution for $z_{110}$")
    ax_c.legend(loc="lower left", fontsize=5.6)
    ax_c.set_title("Early-Slope Dependence & Late-O$_3$ Deadband", pad=8)

    # Panel d: Pairwise OOF SHAP interactions from PRIMARY SA-MRML-ET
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
    cb_ticks_orig = [t for t in [0, 5, 15, 35, 60, 90] if t <= vmax_orig * 1.05]
    cb.set_ticks([np.sqrt(t) for t in cb_ticks_orig])
    cb.set_ticklabels([str(t) for t in cb_ticks_orig])
    cb.set_label(r"Mean |SHAP Inter.| ($\times 10^{-3}$, $\sqrt{\cdot}$ scale)", fontsize=6.1)
    cb.ax.tick_params(labelsize=6.1)
    ax_d.set_title("SA-MRML-ET Main vs Pairwise Interactions", pad=8)

    save_fig(fig, "Figure_5_SHAP_Interpretability_and_Interactions")


# ==============================================================================
# FIGURE 6: 4-REGIME CONSERVING PARETO, 2D (Ebw, eta_p) PHASE MAP & STRIPPING-ANCHORED ROC
# ==============================================================================
def plot_figure_6():
    pf   = pd.read_csv(os.path.join(DATA_DIR, "nsga2_pareto_front.csv"))
    t4   = pd.read_csv(os.path.join(TBL_DIR, "Table_4_ClosedLoop_LowCarbon_Optimization.csv"))
    sens = pd.read_csv(os.path.join(TBL_DIR, "Table_S10_Carbon_Sensitivity_Municipal_Scaleup.csv"))
    bw   = pd.read_csv(os.path.join(DATA_DIR, "backwash_148_master.csv"))
    ph   = np.load(os.path.join(DATA_DIR, "phase_diagram_ebw_etap.npz"))

    fig, axes = plt.subplots(2, 2, figsize=(8.4, 6.8))
    plt.subplots_adjust(hspace=0.48, wspace=0.38)

    # --- Panel a: ALL 4 REGIME GROUPS (O3 Split Early vs Late!) Conservative Pareto Fronts ---
    ax = axes[0, 0]
    add_panel_label(ax, "a", x=-0.16, y=1.08)
    for rgrp, mk in [("PAC", "o"), ("PAC+sPAC", "^"), ("O3_Early", "s"), ("O3_Late", "v")]:
        sub = pf[pf["RegimeGroup"] == rgrp].sort_values("CO2_Nat_g_m3")
        sc = ax.scatter(sub["CO2_Nat_g_m3"], sub["NetProd_m3_d"], c=sub["PeakRt_1e12"],
                        cmap="viridis_r", vmin=6, vmax=23, s=13, marker=mk, alpha=0.80, edgecolors="none")
        ax.plot(sub["CO2_Nat_g_m3"], sub["NetProd_m3_d"], color=PAL[rgrp], lw=0.8, alpha=0.55)
        r_fix = t4[(t4.RegimeGroup == rgrp) & (t4.Strategy.str.startswith("Actual"))].iloc[0]
        r_90  = t4[(t4.RegimeGroup == rgrp) & (t4.Strategy.str.startswith("Fixed 90"))].iloc[0]
        r_kn  = t4[(t4.RegimeGroup == rgrp) & (t4.Strategy.str.startswith("NSGA"))].iloc[0]
        r_pg  = t4[(t4.RegimeGroup == rgrp) & (t4.Strategy.str.startswith("SA-MRML"))].iloc[0]
        ax.scatter(r_fix["CO2_Nat_g_m3"], r_fix["NetProd_m3_d"], marker="s", s=40, color="white", edgecolors="#111827", lw=1.05, zorder=6)
        ax.scatter(r_90["CO2_Nat_g_m3"],  r_90["NetProd_m3_d"],  marker="o", s=26, color="#E5E7EB", edgecolors="#374151", lw=0.75, zorder=6)
        ax.scatter(r_kn["CO2_Nat_g_m3"],  r_kn["NetProd_m3_d"],  marker="*", s=115, color="#F59E0B", edgecolors="#111827", lw=0.65, zorder=7)
        ax.scatter(r_pg["CO2_Nat_g_m3"],  r_pg["NetProd_m3_d"],  marker="D", s=30, color="#7A287B", edgecolors="white", lw=0.65, zorder=8)
        ax.annotate("", xy=(r_pg["CO2_Nat_g_m3"], r_pg["NetProd_m3_d"]),
                    xytext=(r_fix["CO2_Nat_g_m3"], r_fix["NetProd_m3_d"]),
                    arrowprops=dict(arrowstyle="-|>", color=PAL[rgrp], lw=0.95, ls="--"))

    h_fix = ax.scatter([], [], marker="s", s=32, color="white", edgecolors="#111827", lw=1.0, label="Actual Fixed")
    h_90  = ax.scatter([], [], marker="o", s=24, color="#E5E7EB", edgecolors="#374151", lw=0.8, label="Fixed 90-min")
    h_kn  = ax.scatter([], [], marker="*", s=68, color="#F59E0B", edgecolors="#111827", lw=0.6, label="NSGA-II Knee (OOF)")
    h_pg  = ax.scatter([], [], marker="D", s=28, color="#7A287B", edgecolors="white", lw=0.6, label="SA-MRML (+Keep)")
    ax.legend(handles=[h_fix, h_90, h_kn, h_pg], loc="upper right", fontsize=5.55)

    # Distinctly distinguish NSGA-II Knee vs SA-MRML productivity gains!
    ax.text(56.0, 29.6, "PACl: Knee +19.5%\nSA-MRML +12.0%", fontsize=5.55, fontweight="bold", color=PAL["PAC"])
    ax.text(60.5, 24.9, r"O$_3$ Early (+0.1–1.4%)", fontsize=5.55, fontweight="bold", color=PAL["O3_Early"])
    ax.text(78.0, 22.8, "PACl+sPAC:\nKnee +10.6%\nMRML +7.9%", fontsize=5.45, fontweight="bold", color=PAL["PAC+sPAC"])
    ax.text(76.5, 13.7, r"O$_3$ Late Hardened" + "\n(Trimming fails;\nOracle=100% Keep)", fontsize=5.4, fontweight="bold", color=PAL["O3_Late"])

    cb = plt.colorbar(sc, ax=ax, fraction=0.044, pad=0.02)
    cb.set_label(r"Peak $R_t$ (10$^{12}$ m$^{-1}$)", fontsize=6.4)
    cb.ax.tick_params(labelsize=6.1)
    ax.set_xlabel(r"Pure-Process Carbon (g CO$_2$-eq m$^{-3}$, 2022 Nat.)")
    ax.set_ylabel(r"Conserving Net Productivity (m$^3$ d$^{-1}$)")
    ax.set_xlim(48, 102); ax.set_ylim(10.8, 32.2)
    ax.set_title("Conserving Pareto Fronts (4 Regime Groups)", pad=8)

    # --- Panel b: EXTENDED 2D (E_bw, eta_p) [10, 55] Wh Pure-Process SEC Break-Even Phase Map (PACl) ---
    ax = axes[0, 1]
    add_panel_label(ax, "b", x=-0.16, y=1.08)
    ebg = ph["ebw_grid"] * 1000.0  # Wh per standard 15s+30s BW event (10 to 55 Wh — NO CLIPPING!)
    epg = ph["etap_grid"] * 100.0  # % pump wire-to-water efficiency (45 to 75%)
    Z_pg = ph["Z_pgml_dsec"]
    Z_90 = ph["Z_f90_dsec"]
    eb_c_pg = float(ph["ebw_crit_pgml_060"]) * 1000.0
    eb_c_90 = float(ph["ebw_crit_f90_060"]) * 1000.0

    EB, EP = np.meshgrid(ebg, epg)
    cf = ax.contourf(EB, EP, Z_pg, levels=np.linspace(-12, 8, 21), cmap="RdBu_r", extend="both")
    cs0 = ax.contour(EB, EP, Z_pg, levels=[0.0], colors=["#111827"], linewidths=1.8)
    ax.clabel(cs0, fmt={0.0: "SA-MRML 0%"}, inline=True, fontsize=5.5, manual=[(35.5, 62.5)])
    cs90 = ax.contour(EB, EP, Z_90, levels=[0.0], colors=["#0F5C49"], linestyles="--", linewidths=1.6)
    ax.annotate(f"Fixed 90m 0%\n({eb_c_90:.1f} Wh @ 60%)", xy=(eb_c_90, 60.0), xytext=(41.5, 72.0),
                ha="left", va="center", fontsize=5.1, fontweight="bold", color="#0F5C49",
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.88),
                arrowprops=dict(arrowstyle="->", color="#0F5C49", lw=0.85))

    # Mark lower-bound physical (15 Wh, 60%), conservative upper-bound (45 Wh, 60%), and Fixed 90m zero (51.2 Wh, 60%)
    ax.scatter([15.0, 45.0, eb_c_90], [60.0, 60.0, 60.0], s=[42, 42, 34],
               color=["#1F5A96", "#B91C1C", "#0F5C49"], edgecolors="white", lw=0.85, zorder=7)
    ax.text(15.2, 62.8, "Lower bound\n(15 Wh: $-$8.4%)", fontsize=5.3, fontweight="bold", color="#0F2C59",
            bbox=dict(boxstyle="round,pad=0.13", fc="white", ec="none", alpha=0.84))
    ax.annotate("Upper (45 Wh:\n+2.8% / 90m $-$1.2%)", xy=(45.0, 59.5), xytext=(29.0, 49.5),
                ha="left", va="center", fontsize=5.0, fontweight="bold", color="#991B1B",
                bbox=dict(boxstyle="round,pad=0.13", fc="white", ec="none", alpha=0.88),
                arrowprops=dict(arrowstyle="->", color="#991B1B", lw=0.8))
    ax.text(11.0, 47.0, "Net Energy Saving\n($\\Delta$SEC < 0)", fontsize=5.4, fontweight="bold", color="#1E3A8A",
            bbox=dict(boxstyle="round,pad=0.13", fc="white", ec="none", alpha=0.82))
    cb2 = plt.colorbar(cf, ax=ax, fraction=0.044, pad=0.02)
    cb2.set_label(r"PACl $\Delta\mathrm{SEC}_{\mathrm{proc}}$ (% vs Fixed)", fontsize=6.3)
    cb2.ax.tick_params(labelsize=6.1)
    ax.set_xlim(10, 55)
    ax.set_xlabel(r"Standard 15s+30s Backwash Energy $E_{\mathrm{bw}}$ (Wh event$^{-1}$)")
    ax.set_ylabel(r"Feed Pump Wire-to-Water Efficiency $\eta_p$ (%)")
    ax.set_title(rf"PACl 2D Phase Map ($E_{{\mathrm{{bw}}}}^*$: {eb_c_pg:.1f} / {eb_c_90:.1f} Wh)", pad=8)

    # --- Panel c: Marginal CO2-eq Change (SA-MRML vs. Actual Fixed) across 4 Regime Groups ---
    ax = axes[1, 0]
    add_panel_label(ax, "c", x=-0.16, y=1.08)
    x_c = np.arange(4); wc = 0.18
    s_up  = [sens[(sens.RegimeGroup == rg) & (sens.Scenario.str.contains("0.045 kWh"))].iloc[0] for rg in RGRP_ORDER]
    s_lo  = [sens[(sens.RegimeGroup == rg) & (sens.Scenario.str.contains("0.015 kWh"))].iloc[0] for rg in RGRP_ORDER]
    s_aux = [sens[(sens.RegimeGroup == rg) & (sens.Scenario.str.contains("0.12 kW"))].iloc[0]   for rg in RGRP_ORDER]

    c_lo  = [r["Delta_CO2_Nat_g_m3"]   for r in s_lo]
    c_gd  = [r["Delta_CO2_GD_g_m3"]    for r in s_up]
    c_nat = [r["Delta_CO2_Nat_g_m3"]   for r in s_up]
    c_aux = [r["Delta_CO2_Nat_g_m3"]   for r in s_aux]

    b1 = ax.bar(x_c - 1.5*wc, c_lo,  width=wc, color="#1A8F73", edgecolor="#0F5C49", lw=0.5, label=r"Lower $E_{\mathrm{bw}}$=15 Wh (Nat.)")
    b2 = ax.bar(x_c - 0.5*wc, c_gd,  width=wc, color="#56B4E9", edgecolor="#1F5A96", lw=0.5, label=r"Upper $E_{\mathrm{bw}}$=45 Wh (GD 0.44)")
    b3 = ax.bar(x_c + 0.5*wc, c_nat, width=wc, color="#1F5A96", edgecolor="#111827", lw=0.5, label=r"Upper $E_{\mathrm{bw}}$=45 Wh (Nat. 0.54)")
    b4 = ax.bar(x_c + 1.5*wc, c_aux, width=wc, color="#F59E0B", edgecolor="#92400E", lw=0.5, hatch="///", label="Skid +0.12 kW Aux (Nat.)")
    ax.axhline(0, color="#111827", lw=0.85)
    for bi, bars in enumerate([b1, b3, b4]):
        for gi, bar in enumerate(bars):
            h = bar.get_height()
            va = "bottom" if h >= 0 else "top"
            # Stagger O3 Early equal-height (+2.4/+2.4) & O3 Late (+4.1) cleanly so ZERO collision!
            if gi == 2 and bi == 1:
                off, dx_lbl = 0.30, -0.09
            elif gi == 2 and bi == 2:
                off, dx_lbl = 1.45, 0.10
            elif gi == 3 and bi == 1:
                off, dx_lbl = 0.32, -0.06
            else:
                off = 0.32 if h >= 0 else -0.35
                dx_lbl = 0.0
            ax.text(bar.get_x() + bar.get_width() / 2 + dx_lbl, h + off, f"{h:+.1f}",
                    ha="center", va=va, fontsize=4.95, fontweight="bold")
    ax.annotate("Small-skid dilution\nbias ($-$5.1 g m$^{-3}$)", xy=(0 + 1.5*wc, c_aux[0] - 0.2), xytext=(0.65, -7.2),
                fontsize=5.4, color="#92400E", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#92400E", lw=0.85))
    ax.set_xticks(x_c); ax.set_xticklabels(RGRP_SHORT, fontsize=6.8)
    ax.set_ylabel(r"$\Delta$CO$_2$-eq: SA-MRML vs. Actual (g m$^{-3}$)")
    ax.set_ylim(-8.5, 11.4)
    ax.legend(loc="upper left", fontsize=5.2, ncol=1)
    ax.set_title("2022 Grid Carbon Trade-Off (SA-MRML vs. Actual)", pad=8)

    # --- Panel d: STRIPPING-ANCHORED ROC Three-Zone Map on Relative Resistance Rt1_init / Rbase,ref ---
    ax = axes[1, 1]
    add_panel_label(ax, "d", x=-0.16, y=1.08)
    rbase_ref = float(bw["Rbase_ref_1e12"].iloc[0])
    rel_thr = 7.05
    ci_lo, ci_hi = 3.50, 7.10

    ax.axvspan(0.85, rel_thr, ymin=0.469, ymax=1.0,   color="#DCE8F4", alpha=0.40)
    ax.axvspan(0.85, rel_thr, ymin=0.0,   ymax=0.469, color="#D9EFE9", alpha=0.40)
    ax.axvspan(ci_lo, ci_hi,  ymin=0.0,   ymax=1.0,   color="#FCA5A5", alpha=0.14)
    ax.axvspan(rel_thr, 23.0, ymin=0.0,   ymax=1.0,   color="#FCE4D4", alpha=0.52)

    for p, stg_f, lbl, clr, mk in [
        ("PAC",      None,    "PACl",          PAL["PAC"],      "o"),
        ("PAC+sPAC", None,    "PACl+sPAC",     PAL["PAC+sPAC"], "o"),
        ("O3",       "Early", r"O$_3$ Early",  PAL["O3_Early"], "s"),
        ("O3",       "Late",  r"O$_3$ Late",   PAL["O3_Late"],  "^"),
    ]:
        sub = bw[bw.proc == p] if stg_f is None else bw[(bw.proc == p) & (bw.stage == stg_f)]
        ax.scatter(sub["rt1_init_rel"], 100.0 * sub["Res_drop_frac"], s=18, alpha=0.80,
                   marker=mk, color=clr, edgecolors="white", lw=0.35, label=lbl)

    ax.axvline(rel_thr, color="#B91C1C", ls="--", lw=1.15)
    xfrac = (np.log10(rel_thr) - np.log10(0.9)) / (np.log10(23.0) - np.log10(0.9))
    ax.axhline(46.9, xmax=xfrac, color="#0F5C49", ls="--", lw=1.0)
    ax.text(6.65, 48.2, r"$Q_{25}$=47%", ha="right", va="bottom", fontsize=5.15, fontweight="bold", color="#0F5C49",
            bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.86))
    ax.text(0.96, 97, "Zone I (n=94: 37 P+sPAC, 33 PACl, 24 O$_3$ Early)\nResponsive: Fixed 90m / OOF Knee",
            va="top", ha="left", fontsize=4.85, fontweight="bold", color="#1F5A96",
            bbox=dict(boxstyle="round,pad=0.13", fc="white", ec="none", alpha=0.88))
    ax.text(0.98, 3.5, "Zone II (n=32: 14 O$_3$ Early, 11 P+sPAC, 7 PACl)\nLow-Load / Moderate Stripping",
            va="bottom", ha="left", fontsize=5.1, fontweight="bold", color="#0F5C49",
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.88))
    ax.text(7.55, 76, "Zone III (n=22)\n21 Late-O$_3$,\n1 P+sPAC\nAUC=0.790\nYouden=0.648\nTrigger CIP",
            va="top", ha="left", fontsize=5.25, fontweight="bold", color="#B91C1C",
            bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.88))
    ax.annotate("Post-overload\nflush (88%)", xy=(19.3, 88.4), xytext=(11.2, 91.5),
                fontsize=5.1, color=PAL["PAC+sPAC"], fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=PAL["PAC+sPAC"], lw=0.75))
    format_clean_log(ax, axis="x", ticks=(1, 2, 4, 7, 12, 20))
    ax.set_xlim(0.9, 23.0); ax.set_ylim(0, 102)
    ax.set_xlabel(r"Relative Initial Resistance $R_{t1,\mathrm{init}} / R_{\mathrm{base,ref}}$ ($R_{\mathrm{base,ref}}=1.74\times 10^{12}$ m$^{-1}$)")
    ax.set_ylabel("Backwash Resistance Stripping (%)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.50, -0.23), ncol=4, fontsize=5.8, handletextpad=0.25, columnspacing=0.75)
    ax.set_title(r"Stripping-Anchored ROC Map ($\eta_R<30\%$; 95% CI Band)", pad=8)

    save_fig(fig, "Figure_6_NSGA2_Pareto_and_LowCarbon_Scheduling")


# ==============================================================================
# GRAPHICAL ABSTRACT (v3 — P0 & P2 Option-1 Rebuilt: Hydraulics, SA-MRML & 2D Phase Map)
# ==============================================================================
def plot_graphical_abstract():
    cyc = pd.read_csv(os.path.join(DATA_DIR, "cycles_168_master.csv"))
    oa  = pd.read_csv(os.path.join(DATA_DIR, "oof_taskA_cycles.csv"))
    ph  = np.load(os.path.join(DATA_DIR, "phase_diagram_ebw_etap.npz"))

    fig = plt.figure(figsize=(9.6, 4.0), facecolor="white")
    fig.text(0.50, 0.948,
             "Ceramic UF Pilot Diagnostics: Dual-Channel Hydraulics, State-Anchored ML Boundaries & Pure-Process Energy Phase Map",
             ha="center", va="center", fontsize=8.4, fontweight="bold", color="#0F172A")

    bg_ax = fig.add_axes([0, 0, 1, 1], zorder=-1)
    bg_ax.set_xlim(0, 1); bg_ax.set_ylim(0, 1); bg_ax.axis("off")

    cards = [
        (0.02, 0.05, 0.30, 0.83, "#F0F5FA", "#1F5A96", "1. Dual-Channel PLC Hydraulics"),
        (0.35, 0.05, 0.30, 0.83, "#F6F0F8", "#7A287B", "2. State-Anchored ML & OOD Limits"),
        (0.68, 0.05, 0.30, 0.83, "#EDF7F4", "#1A8F73", "3. 2D Energy Phase Map & ROC"),
    ]
    for x0, y0, w, h, fc, ec, title in cards:
        bg_ax.add_patch(patches.FancyBboxPatch((x0, y0), w, h, boxstyle="round,pad=0.005,rounding_size=0.018",
                                               facecolor=fc, edgecolor=ec, lw=1.4))
        bg_ax.add_patch(patches.FancyBboxPatch((x0, y0 + h - 0.11), w, 0.11, boxstyle="round,pad=0.005,rounding_size=0.016",
                                               facecolor=ec, edgecolor=ec, lw=1.0))
        bg_ax.text(x0 + w / 2, y0 + h - 0.055, title, ha="center", va="center",
                   fontsize=7.7, fontweight="bold", color="white")
    for ax_x in [0.326, 0.656]:
        bg_ax.annotate("", xy=(ax_x + 0.020, 0.48), xytext=(ax_x - 0.002, 0.48),
                       arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.55", color="#334155", lw=1.7))

    # --- Card 1: Dual-Channel Resolution Gain (clean, quantitative, NO un-IFE spectral trap!) ---
    ax1 = fig.add_axes([0.072, 0.36, 0.215, 0.35])
    x1 = np.arange(3); w1 = 0.32
    tmp_r = [100.0 * cyc[cyc.proc == p]["tmp_chg_rate"].mean() for p in PROC_ORDER]
    lp_r  = [100.0 * cyc[cyc.proc == p]["lp_chg_rate"].mean()  for p in PROC_ORDER]
    ax1.bar(x1 - w1/2, tmp_r, width=w1, color="#A6B1BC", edgecolor="#374151", lw=0.6, label="TMP only (10 kPa)")
    ax1.bar(x1 + w1/2, lp_r,  width=w1, color="#1F5A96", edgecolor="#0F2C59", lw=0.6, label=r"Coupled $L_p$")
    for i, (t_v, l_v) in enumerate(zip(tmp_r, lp_r)):
        ax1.text(i - w1/2, t_v + 2, f"{t_v:.0f}%", ha="center", va="bottom", fontsize=5.6)
        ax1.text(i + w1/2, l_v + 2, f"{l_v:.0f}%", ha="center", va="bottom", fontsize=5.6, fontweight="bold", color="#1F5A96")
    ax1.set_xticks(x1); ax1.set_xticklabels(["PACl", "P+sPAC", r"O$_3$"], fontsize=6.4)
    ax1.set_ylim(0, 118); ax1.set_ylabel("1-min Step Rate (%)", fontsize=6.4)
    ax1.legend(loc="upper right", fontsize=5.4)
    ax1.tick_params(labelsize=6.0)
    ax1.set_title("Up to 2.2$\\times$ PLC Resolution Gain", fontsize=6.8, fontweight="bold", color="#1F5A96", pad=5)
    bg_ax.text(0.17, 0.165,
               "11.4 m$^2$ SiC UF Pilot (18.05 d, 168 cycles)\n"
               "Full-cycle NLS $\\beta$: 1.074 (PACl) vs 0.708–0.724\n"
               "Aux. EEM grabs (n=1): exploratory context only",
               ha="center", va="center", fontsize=6.0, color="#1E293B", linespacing=1.42)

    # --- Card 2: Leak-Free SA-MRML R^2 + Honest Zero-Drift & True OOD Boundary ---
    ax2 = fig.add_axes([0.402, 0.36, 0.215, 0.35])
    rt_t = oa["rt_110_true"].values
    vals2 = [
        r2_score(rt_t, oa["rt_base_25"].values),
        r2_score(rt_t, oa["Rt_Direct-Log-ET"].values),
        r2_score(rt_t, oa["Rt_SA-ARML-ET"].values),
        r2_score(rt_t, oa["Rt_SA-MRML-ET"].values),
    ]
    lbls2 = ["25m\nBase", "Direct\nLog-ET", "SA-ARML\nET", "SA-MRML\nET"]
    clrs2 = ["#B0B7C0", "#6B7280", "#9D5FB0", "#7A287B"]
    bars2 = ax2.bar(range(4), vals2, width=0.58, color=clrs2, edgecolor="#1F2937", lw=0.65)
    for b, v in zip(bars2, vals2):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.03, f"{v:.3f}", ha="center", va="bottom", fontsize=5.9, fontweight="bold")
    ax2.set_xticks(range(4)); ax2.set_xticklabels(lbls2, fontsize=5.8)
    ax2.set_ylim(0, 1.08); ax2.set_ylabel(r"$R_{t,110}$ OOF $R^2$", fontsize=6.4)
    ax2.tick_params(labelsize=6.0)
    ax2.set_title(r"25$\rightarrow$110 min: $R_{t,110} = R_{t,25}\exp(z)$", fontsize=6.8, fontweight="bold", color="#7A287B", pad=5)
    bg_ax.text(0.50, 0.165,
               "15 Pure Features | Chrono 0.889 | OOD Ridge 0.888\n"
               "OOD ET 0.554 vs Persist. 0.518 (tree-leaf limit)\n"
               "Pre-BW OOD: Zero-Drift $R^2$=0.910 vs ML fail",
               ha="center", va="center", fontsize=5.85, color="#1E293B", linespacing=1.42)

    # --- Card 3: Extended [10, 55] Wh 2D Phase Map + Fixed 90-min Label + Stripping-Anchored ROC ---
    ax3 = fig.add_axes([0.728, 0.36, 0.195, 0.35])
    ebg = ph["ebw_grid"] * 1000.0
    epg = ph["etap_grid"] * 100.0
    eb_c_pg = float(ph["ebw_crit_pgml_060"]) * 1000.0
    eb_c_90 = float(ph["ebw_crit_f90_060"]) * 1000.0
    EB, EP = np.meshgrid(ebg, epg)
    cf3 = ax3.contourf(EB, EP, ph["Z_pgml_dsec"], levels=np.linspace(-12, 8, 21), cmap="RdBu_r", extend="both")
    ax3.contour(EB, EP, ph["Z_pgml_dsec"], levels=[0.0], colors=["#111827"], linewidths=1.5)
    ax3.contour(EB, EP, ph["Z_f90_dsec"],  levels=[0.0], colors=["#0F5C49"], linestyles="--", linewidths=1.3)
    ax3.text(13, 50, "Save\n($-$SEC)", fontsize=5.2, fontweight="bold", color="#1E3A8A",
             bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.84))
    ax3.text(44, 72.5, "90m 0%", fontsize=4.8, fontweight="bold", color="#0F5C49", ha="center", va="top",
             bbox=dict(boxstyle="round,pad=0.06", fc="white", ec="none", alpha=0.86))
    ax3.text(49, 53, "+SEC", fontsize=5.1, fontweight="bold", color="#991B1B", ha="center",
             bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.84))
    cb3 = plt.colorbar(cf3, ax=ax3, fraction=0.065, pad=0.04)
    cb3.ax.tick_params(labelsize=5.4)
    cb3.set_label(r"$\Delta$SEC (%)", fontsize=5.5)
    ax3.set_xlim(10, 55)
    ax3.set_xlabel(r"$E_{\mathrm{bw}}$ (Wh)", fontsize=6.2)
    ax3.set_ylabel(r"$\eta_p$ (%)", fontsize=6.2)
    ax3.tick_params(labelsize=5.8)
    ax3.set_title(rf"PACl $E_{{\mathrm{{bw}}}}^*$: {eb_c_pg:.1f} / {eb_c_90:.1f} Wh", fontsize=6.5, fontweight="bold", color="#1A8F73", pad=5)
    bg_ax.text(0.83, 0.165,
               "Fixed 90m (+11.4% prod, $-$1.2% SEC) & OOF Knee\n"
               "Aux. +0.12 kW skid load fabricates $-$5.1 g m$^{-3}$\n"
               "ROC: $\\geq$7.05 $R_{\\mathrm{base,ref}}$ (Youden=0.648)",
               ha="center", va="center", fontsize=5.8, color="#1E293B", linespacing=1.42)

    save_fig(fig, "Graphical_Abstract_JES")


if __name__ == "__main__":
    plot_figure_4()
    plot_figure_5()
    plot_figure_6()
    plot_graphical_abstract()
    print("v3 Figures 4-6 & Graphical Abstract COMPLETED cleanly.")
