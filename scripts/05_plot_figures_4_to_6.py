"""
05_plot_figures_4_to_6.py (v8 — Canonical Main Figures 3, 4, 5 & 6)
===================================================================
Publication-grade (600 DPI PNG + Vector PDF & SVG) plotting script:
  - Figure_3: PRIMARY Episode-Clustered 6-Fold CV Task A & Pre-BW Task B (ZERO single-episode
    leakage; symmetric 300/8/3 trees; Task A2 R^2=0.838, R^2(dR)=+0.521 + physically lower-bounded
    Mondrian L_i>=Rt,25 envelope PICP=94.9%, MedW=104%; Task B1 Zero-Drift beats ALL 24 ML models
    in CV; exact 3 excluded top-|dR_irr| jumps identified).
  - Figure_4 (DUAL-OOD HERO FIGURE!):
      (a) OOD Test 1 (Late-Autumn O3, n=23): '20-seed' spelling (never '20s'), explicitly
          flagging R^2(dR)<0 across all models due to tiny Var(dR)=0.28 + 7-Feat State+Doses 0.913.
      (b) Oct 18-21 Hardened Trajectory plotting 20-seed median + shaded IQR band (NOT seed 42!).
      (c) OOD Test 2 (High-Load Flood PACl+sPAC, Jul 9-10 & Jul 13-14, n=16): Genuine positive
          incremental skill R^2(dR) up to +0.48 (SA-MRML-Huber 0.761 / GPR 0.753 / ET 0.707
          beating PACl+sPAC Const-Ratio 0.698 and Persistence -0.046!).
      (d) Task B1 True OOD (n=21): Zero-Drift (0.910, MAE 0.72) beats all 18 ML architectures.
  - Figure_5: Episode-Clustered 13-Feature OOF TreeSHAP + Leave-Group-Out CV validation callout
    (Drop 6 Kinetics -> Delta MAE=0.00, OOD 0.913!) + exact 'All 23 hardened O3 cycles (23 of 30
    in deadband)' label + Top 7 of 13 Physical-Dose Interactions.
  - Figure_6:
      (a) Four-regime conserving Pareto fronts at physical 25 L / 20 Wh comparing SAME-ACTION-SPACE
          Discrete Rule ({60,90,110,Keep}) vs SA-MRML-ET/Ridge vs Discrete Oracle vs Online NSGA-II.
      (b) PURE PACl dual-axis 2D (E_bw [Wh & Wh m^-2], eta_p) phase map (25 L basis, 37.4/53.4 Wh;
          cross-regime PACl+sPAC box REMOVED; PACl V_bw=15-50 L stability note added).
      (c) Unified 2022 National Grid Scope 2/3 Carbon Context incl. corrected Vilén (2022) sPAC
          (9-128 g CO2-eq m^-3), 1/NetRec reagent-loss amplification (+0.2 to +3.6), CIP+sludge (1-5).
      (d) NON-CIRCULAR Observed State-Space Drift & Seasonal Viscosity Shift Map (ZERO 7.05x ROC!;
          shows 6.8x-7.3x unlogged Oct 15-18 gap, -19.8% viscosity shift, non-hardened Q25=47% [n=126],
          and denominator-dominance note for eta_R=18.8% vs eta_cyc=91.2%).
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
    "legend.fontsize": 6.2,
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
# FIGURE 3: PRIMARY EPISODE-CLUSTERED 6-FOLD CV (TASK A & TASK B, ZERO LEAKAGE!)
# ==============================================================================
def plot_figure_3():
    oa = pd.read_csv(os.path.join(DATA_DIR, "oof_taskA_cycles.csv"))
    ob = pd.read_csv(os.path.join(DATA_DIR, "oof_taskB_backwash.csv"))
    w_df = pd.read_csv(os.path.join(TBL_DIR, "Table_S8_Wilcoxon_Significance_Tests.csv"))

    fig, axes = plt.subplots(2, 2, figsize=(8.2, 6.6))
    plt.subplots_adjust(hspace=0.47, wspace=0.38)

    # --- Panel a: Task A1 V_110 (Fold-Clipped SA-ARML-GPR) ---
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
            f"Episode-Clustered 6-Fold CV (n={len(oa)})\n"
            + rf"SA-ARML-GPR: $R^2$={r2_ag:.3f}, MAE={mae_ag:.3f} m$^3$" + "\n"
            + f"95% UQ: PICP={cov_v:.1f}% | NMPIW={nmpiw_v:.1f}%\n"
            + rf"SA-ARML-Ridge: {r2_rg:.3f} | ET: {r2_ae:.3f}" + "\n"
            + rf"Direct-ET: {r2_de:.3f}",
            transform=ax.transAxes, va="top", ha="left", fontsize=5.4,
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#D1D5DB", lw=0.7, alpha=0.92))
    ax.set_xlim(lims); ax.set_ylim(lims)
    ax.set_xlabel(r"Observed Fixed-Horizon Volume $V_{110}$ (m$^3$)")
    ax.set_ylabel(r"Predicted $V_{110}$ from First 25 min (m$^3$)")
    ax.legend(loc="lower right", fontsize=5.95)
    ax.set_title(r"Task A1: Episode-Clustered $V_{110}$ (Fold-Clipped GPR)", pad=8)

    # --- Panel b: Task A2 Rt_110 (SA-MRML-ET + Physically Lower-Bounded Mondrian Envelope!) ---
    ax = axes[0, 1]
    add_panel_label(ax, "b", x=-0.18, y=1.08)
    rt_t  = oa["rt_110_true"].values
    rt_25 = oa["rt_base_25"].values
    rt_et = oa["Rt_SA-MRML-ET"].values
    rt_lo = oa["Rt_SA-MRML-ET_cp_lo"].values
    rt_hi = oa["Rt_SA-MRML-ET_cp_hi"].values
    r2_et_r = r2_score(rt_t, rt_et); mae_et_r = mean_absolute_error(rt_t, rt_et)
    r2_d_et = r2_score(rt_t - rt_25, rt_et - rt_25)
    r2_pr   = r2_score(rt_t, oa["rt_base_perreg_rat"].values)
    r2_d_pr = r2_score(rt_t - rt_25, oa["rt_base_perreg_rat"].values - rt_25)
    r2_det  = r2_score(rt_t, oa["Rt_Direct-Log-ET"].values)
    cov_r   = 100.0 * np.mean((rt_t >= rt_lo) & (rt_t <= rt_hi))
    nmpiw_r = 100.0 * np.mean(rt_hi - rt_lo) / (rt_t.max() - rt_t.min())
    medw_r  = 100.0 * np.median((rt_hi - rt_lo) / rt_t)
    w_a2_dl = w_df[(w_df.Task == "A2_Horizon_Rt110") & (w_df.Model_B == "Direct-Log-ET")].iloc[0]

    for p in PROC_ORDER:
        m = oa["proc"] == p
        yerr = np.vstack([np.clip(rt_et[m] - rt_lo[m], 0, None), np.clip(rt_hi[m] - rt_et[m], 0, None)])
        ax.errorbar(rt_t[m], rt_et[m], yerr=yerr, fmt="none", ecolor=PAL[p],
                    elinewidth=0.38, alpha=0.34, capsize=0, zorder=2)
        ax.scatter(rt_t[m], rt_et[m], s=15, color=PAL[p], alpha=0.82, edgecolors="white", lw=0.3,
                   label=PROC_LABELS[p], zorder=4)
    lims_r = [2.5, 68]
    ax.plot(lims_r, lims_r, "k--", lw=1.0)
    format_clean_log(ax, axis="both", ticks=(3, 5, 10, 20, 40, 60))
    ax.set_xlim(lims_r); ax.set_ylim(lims_r)
    ax.text(0.03, 0.96,
            rf"SA-MRML-ET: $R^2$={r2_et_r:.3f}, $R^2(\Delta R)$={r2_d_et:+.3f}, MAE={mae_et_r:.2f}" + "\n"
            + rf"Mondrian Env ($L\geq R_{{t,25}}$): PICP={cov_r:.1f}%, MedW={medw_r:.0f}%" + "\n"
            + rf"Per-Regime Ratio: $R^2$={r2_pr:.3f} ($R^2(\Delta R)$={r2_d_pr:+.3f})" + "\n"
            + rf"Direct-Log-ET: {r2_det:.3f} (cluster $p_{{\mathrm{{Holm}}}}$={w_a2_dl.RunCluster_p_Holm:.3f})",
            transform=ax.transAxes, va="top", ha="left", fontsize=5.0,
            bbox=dict(boxstyle="round,pad=0.23", fc="white", ec="#D1D5DB", lw=0.7, alpha=0.93))
    ax.set_xlabel(r"Observed $R_{t,110}$ (10$^{12}$ m$^{-1}$)")
    ax.set_ylabel(r"Predicted $R_{t,110}$ from 25 min (10$^{12}$ m$^{-1}$)")
    ax.legend(loc="lower right", fontsize=5.95)
    ax.set_title(r"Task A2: Episode-Clustered $R_{t,110}$ (+Mondrian Env.)", pad=8)

    # --- Panel c: Task B1 Pre-BW MAE (Episode-Clustered CV — Zero-Drift BEATS ALL 24 ML!) ---
    ax = axes[1, 0]
    add_panel_label(ax, "c", x=-0.16, y=1.08)
    rt2_t = ob["rt2_true"].values
    comp_models = [
        ("Dir-Log\nGPR",   ob["Rt2_Direct-Log-GPR"].values,   "#B0B7C0"),
        ("Dir-Log\nRF",    ob["Rt2_Direct-Log-RF"].values,    "#6B7280"),
        ("Dir-Log\nHuber", ob["Rt2_Direct-Log-Huber"].values, "#4B5563"),
        ("MRML\nRF",       ob["Rt2_SA-MRML-RF"].values,       "#9D5FB0"),
        ("MRML\nET",       ob["Rt2_SA-MRML-ET"].values,       "#7A287B"),
        ("ARML\nRF",       ob["Rt2_SA-ARML-RF"].values,       "#56B4E9"),
        ("ARML\nET",       ob["Rt2_SA-ARML-ET"].values,       "#1A8F73"),
        ("ARML\nHuber",    ob["Rt2_SA-ARML-Huber"].values,    "#0F766E"),
        ("Zero-\nDrift",   ob["rt1_init"].values,             "#1F5A96"),
    ]
    maes = [mean_absolute_error(rt2_t, m[1]) for m in comp_models]
    r2s  = [r2_score(rt2_t, m[1]) for m in comp_models]
    x_m = np.arange(len(comp_models))
    bars = ax.bar(x_m, maes, width=0.64, color=[m[2] for m in comp_models], edgecolor="#1F2937", lw=0.6)
    for idx_b, (bar, mval, rv) in enumerate(zip(bars, maes, r2s)):
        ax.text(bar.get_x() + bar.get_width() / 2, mval + 0.06, f"{mval:.2f}\n({rv:+.2f})",
                ha="center", va="bottom", fontsize=4.65,
                fontweight="bold" if idx_b == len(comp_models) - 1 else "normal",
                color="#1F5A96" if idx_b == len(comp_models) - 1 else "#111827")
    ax.text(0.98, 0.96, "Bar labels: MAE ($R^2$)\nZero-Drift beats all 24 ML\nconfigs in Episode-Clustered CV",
            transform=ax.transAxes, ha="right", va="top", fontsize=5.15, color="#1F5A96", fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.18", fc="#EFF6FF", ec="#93C5FD", lw=0.6))
    ax.set_xticks(x_m); ax.set_xticklabels([m[0] for m in comp_models], fontsize=5.2)
    ax.set_ylabel(r"Pre-BW $R_{t2,\mathrm{init}}$ MAE (10$^{12}$ m$^{-1}$)")
    ax.set_ylim(0, 4.15)
    ax.set_title("Task B1: Episode-Clustered Pre-BW Models vs Zero-Drift", pad=8)

    # --- Panel d: Task B1 Paired Same-Sample Evaluation (n=148 vs n=145 naming 3 jumps!) ---
    ax = axes[1, 1]
    add_panel_label(ax, "d", x=-0.18, y=1.08)
    p_drf = ob["Rt2_Direct-Log-RF"].values
    p_ah  = ob["Rt2_SA-ARML-Huber"].values
    p_zd  = ob["rt1_init"].values
    jump_mag = np.abs(rt2_t - p_zd)
    no_ext = jump_mag < np.sort(jump_mag)[-3]

    ax.scatter(rt2_t, p_drf, s=15, marker="x", color="#9CA3AF", alpha=0.65, lw=0.9, label=rf"Direct-Log-RF ($R^2$={r2_score(rt2_t, p_drf):.3f})")
    for p in PROC_ORDER:
        m = ob["proc"] == p
        ax.scatter(rt2_t[m], p_ah[m], s=20, alpha=0.78, color=PAL[p],
                   edgecolors="white", lw=0.35, label=f"SA-ARML-Huber: {PROC_LABELS[p]}")
    lims_b = [1.5, 36]
    ax.plot(lims_b, lims_b, "k--", lw=1.0)
    format_clean_log(ax, axis="both", ticks=(2, 5, 10, 20, 30))
    ax.set_xlim(lims_b); ax.set_ylim(lims_b)
    ax.annotate("Direct-Log-RF\nhigh-$R_t$ bias", xy=(20.5, 9.5), xytext=(10.5, 4.6),
                fontsize=5.6, color="#4B5563", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.88),
                arrowprops=dict(arrowstyle="->", color="#6B7280", lw=0.9))
    ax.text(0.03, 0.96,
            "Paired Same-Sample ($R^2$ / MAE):\n"
            + rf"All 148: Zero-Drift {r2_score(rt2_t, p_zd):.3f} / {mean_absolute_error(rt2_t, p_zd):.3f}" + "\n"
            + rf"  vs ARML-Huber {r2_score(rt2_t, p_ah):.3f} / {mean_absolute_error(rt2_t, p_ah):.3f}" + "\n"
            + rf"n=145*: Zero-Drift {r2_score(rt2_t[no_ext], p_zd[no_ext]):.3f} / {mean_absolute_error(rt2_t[no_ext], p_zd[no_ext]):.3f}" + "\n"
            + "*excl. Seg 301$\\rightarrow$303, 198$\\rightarrow$200, 200$\\rightarrow$202",
            transform=ax.transAxes, va="top", ha="left", fontsize=5.0,
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#D1D5DB", lw=0.7, alpha=0.93))
    ax.set_xlabel(r"Observed Post-BW $R_{t2,\mathrm{init}}$ (10$^{12}$ m$^{-1}$)")
    ax.set_ylabel(r"Predicted $R_{t2,\mathrm{init}}$ (10$^{12}$ m$^{-1}$)")
    ax.legend(loc="lower right", fontsize=5.35, frameon=True, facecolor="white", edgecolor="#E5E7EB", framealpha=0.94)
    ax.set_title("State Anchoring vs Zero-Drift (Paired Evaluation)", pad=8)

    save_fig(fig, "Figure_3")


# ==============================================================================
# FIGURE 4 (DUAL-OOD HERO FIGURE!): LATE-O3 + 20-SEED IQR + HIGH-LOAD PACl+sPAC + ZERO-DRIFT
# ==============================================================================
def plot_figure_4():
    s7 = pd.read_csv(os.path.join(TBL_DIR, "Table_S7_MultiHorizon_and_OOD_Audit.csv"))
    ood_p = pd.read_csv(os.path.join(DATA_DIR, "oof_ood_predictions.csv"))

    fig, axes = plt.subplots(2, 2, figsize=(8.6, 6.8))
    plt.subplots_adjust(hspace=0.48, wspace=0.46)

    # --- Panel a: OOD Test 1 (Late-Autumn Hardened O3, n=23; symmetric 300/8/3; ZERO '20s'!) ---
    ax = axes[0, 0]
    add_panel_label(ax, "a", x=-0.28, y=1.08)
    a2_ood = s7[s7["Audit_Block"].str.startswith("True OOD Task A2") | s7["Audit_Block"].str.contains("Late-O3 OOD")].copy()

    def get_r2(pattern):
        m = a2_ood[a2_ood["Target_Model"].str.contains(pattern, regex=False)]
        return float(m.iloc[0]["R2"])

    entries_a = [
        ("Early-O$_3$ Add (+2.12)",     get_r2("Early-O3 Const-Additive"),   "#0F766E"),
        ("SA-ARML-Huber",               get_r2("SA-ARML-Huber"),             "#1A8F73"),
        ("7-Feat State+Doses ET",       get_r2("7-Feat State+Doses"),        "#9D5FB0"),
        ("SA-MRML-Ridge (CV $\\alpha$=50)", get_r2("inner-CV alpha=50"),     "#1F5A96"),
        ("SA-MRML-ET (20-seed)",        get_r2("SA-MRML-ET (20-seed"),       "#7A287B"),
        ("Ridge ($\\alpha$=20, 8 neg)", get_r2("fixed alpha=20, neg_z"),     "#F59E0B"),
        ("Persistence (25 min)",        get_r2("Persistence at 25 min"),     "#4C8CC8"),
        ("Direct-Log-RF (20-seed)",     get_r2("Direct-Log-RF (20-seed"),    "#6B7280"),
        ("SA-MRML-RF (20-seed)",        get_r2("SA-MRML-RF (20-seed"),       "#C0392B"),
        ("Direct-Log-ET (20-seed)",     get_r2("Direct-Log-ET (20-seed"),    "#4B5563"),
    ][::-1]
    y_pos = np.arange(len(entries_a))
    raw_vals = [e[1] for e in entries_a]
    plot_vals = [max(v, -1.6) for v in raw_vals]
    ax.barh(y_pos, plot_vals, height=0.66, color=[e[2] for e in entries_a], edgecolor="#1F2937", lw=0.5, alpha=0.88)
    ax.axvline(0, color="#111827", lw=0.85)
    ax.axvline(get_r2("Persistence at 25 min"), color="#4C8CC8", ls="--", lw=0.95)
    for yp_i, rv, pv in zip(y_pos, raw_vals, plot_vals):
        if rv >= 0:
            ax.text(pv + 0.04, yp_i, f"{rv:+.3f}", va="center", ha="left", fontsize=5.35, fontweight="bold", color="#111827")
        else:
            ax.text(pv - 0.04, yp_i, f"{rv:.3f}", va="center", ha="right", fontsize=5.2, color="#7F1D1D", fontweight="bold")
    ax.text(0.02, 0.25, "Note: All $R^2(\\Delta R)<0$\n(tiny $\\mathrm{Var}(\\Delta R)=0.28$;\nstate-anchor dominated)",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=4.85, color="#7F1D1D",
            bbox=dict(boxstyle="round,pad=0.15", fc="#FEF2F2", ec="#FECACA", lw=0.55))
    ax.set_yticks(y_pos); ax.set_yticklabels([e[0] for e in entries_a], fontsize=5.7)
    ax.set_xlim(-1.65, 1.38)
    ax.set_xlabel(r"OOD $R^2$ on Unseen Late-Autumn O$_3$ (n=23)")
    ax.set_title(r"OOD Test 1: Late-O$_3$ Hardening (Symmetric 300/8/3)", pad=8)

    # --- Panel b: Cycle-by-Cycle Hardened OOD Trajectory (20-Seed Median + Shaded IQR!) ---
    ax = axes[0, 1]
    add_panel_label(ax, "b", x=-0.16, y=1.08)
    idx_c = np.arange(1, len(ood_p) + 1)
    ax.plot(idx_c, ood_p["rt_110_true"], "ko-", ms=3.8, lw=1.6, label=r"Observed $R_{t,110}$", zorder=6)
    ax.fill_between(idx_c, ood_p["SA-MRML-ET_q25"], ood_p["SA-MRML-ET_q75"], color="#7A287B", alpha=0.22, label="ET 20-seed IQR")
    ax.plot(idx_c, ood_p["SA-MRML-ET"], "s-", color="#7A287B", ms=3.1, lw=1.35,
            label=rf"SA-MRML-ET med. ({r2_score(ood_p['rt_110_true'], ood_p['SA-MRML-ET']):.3f})")
    ax.plot(idx_c, ood_p["SA-ARML-Huber"], "d-", color="#1A8F73", ms=3.0, lw=1.25,
            label=rf"SA-ARML-Huber ({r2_score(ood_p['rt_110_true'], ood_p['SA-ARML-Huber']):.3f})")
    ax.plot(idx_c, ood_p["SA-MRML-Ridge"], "^-", color="#1F5A96", ms=3.0, lw=1.25,
            label=rf"SA-MRML-Ridge $\alpha$=50 ({r2_score(ood_p['rt_110_true'], ood_p['SA-MRML-Ridge']):.3f})")
    ax.plot(idx_c, ood_p["Direct-Log-ET"], "x--", color="#C0392B", ms=3.6, lw=1.05,
            label=rf"Direct-Log-ET ({r2_score(ood_p['rt_110_true'], ood_p['Direct-Log-ET']):.2f})")
    ax.axvline(8.5, color="#9CA3AF", ls=":", lw=0.8)
    ax.axvline(16.5, color="#9CA3AF", ls=":", lw=0.8)
    ax.text(4.5, 31.3, "Oct 18–19\n(30+30)", ha="center", va="top", fontsize=5.25, color="#4B5563")
    ax.text(12.5, 31.3, "Oct 19–20\n(15+30)", ha="center", va="top", fontsize=5.25, color="#4B5563")
    ax.text(20.0, 31.3, "Oct 20–21\n(15+15)", ha="center", va="top", fontsize=5.25, color="#4B5563")
    ax.annotate("Direct-Log-ET hits\ntraining-leaf ceiling", xy=(10, ood_p["Direct-Log-ET"].iloc[9]), xytext=(1.3, 11.4),
                fontsize=5.3, color="#C0392B", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.90),
                arrowprops=dict(arrowstyle="->", color="#C0392B", lw=0.85))
    ax.set_xlabel("Chronological Late-Autumn Hardened Cycle Index")
    ax.set_ylabel(r"110-min Resistance $R_{t,110}$ (10$^{12}$ m$^{-1}$)")
    ax.set_xlim(0.5, 23.5); ax.set_ylim(9.5, 32.0)
    ax.legend(loc="lower right", fontsize=5.0, framealpha=0.92, frameon=True, edgecolor="#E5E7EB")
    ax.set_title("Unseen Oct 18–21 Trajectories (20-Seed Median + IQR)", pad=8)

    # --- Panel c: OOD Test 2 (High-Load Flood PACl+sPAC, n=16 — GENUINE POSITIVE R^2(dR)!) ---
    ax = axes[1, 0]
    add_panel_label(ax, "c", x=-0.28, y=1.08)
    s2_ood = s7[s7["Audit_Block"].str.startswith("Second OOD")].copy()

    def get_o2(pat):
        m = s2_ood[s2_ood["Target_Model"].str.contains(pat, regex=False)]
        return float(m.iloc[0]["R2"]), float(m.iloc[0]["R2_Delta"])

    entries_o2 = [
        ("SA-MRML-Huber",          *get_o2("SA-MRML-Huber"),           "#1A8F73"),
        ("SA-MRML-GPR",            *get_o2("SA-MRML-GPR"),             "#0F766E"),
        ("SA-MRML-ET (20-seed)",   *get_o2("SA-MRML-ET (20-seed"),     "#7A287B"),
        ("PACl+sPAC Ratio (1.65$\\times$)", *get_o2("Const-Ratio"),    "#4C8CC8"),
        ("Direct-Log-Huber",       *get_o2("Direct-Log-Huber"),        "#6B7280"),
        ("SA-MRML-Ridge",          *get_o2("SA-MRML-Ridge"),           "#1F5A96"),
        ("SA-ARML-ET (20-seed)",   *get_o2("SA-ARML-ET (20-seed"),     "#9D5FB0"),
        ("PACl+sPAC Add (+3.59)",  *get_o2("Const-Additive"),          "#9CA3AF"),
        ("Direct-Log-ET (20-seed)",*get_o2("Direct-Log-ET (20-seed"),  "#4B5563"),
        ("Persistence (25 min)",   *get_o2("Persistence at 25 min"),   "#C0392B"),
    ][::-1]
    yo2 = np.arange(len(entries_o2))
    r2_o2 = [e[1] for e in entries_o2]
    rd_o2 = [e[2] for e in entries_o2]
    ax.barh(yo2, r2_o2, height=0.66, color=[e[3] for e in entries_o2], edgecolor="#1F2937", lw=0.5, alpha=0.88, zorder=2)
    ax.axvline(0, color="#111827", lw=0.85, zorder=1)
    ax.axvline(get_o2("Const-Ratio")[0], color="#4C8CC8", ls="--", lw=0.95, zorder=1)
    for yi, rv, rdv in zip(yo2, r2_o2, rd_o2):
        x_p = max(rv, 0) + 0.03
        ax.text(x_p, yi, rf"{rv:+.3f} ($R^2_{{\Delta}}$={rdv:+.2f})", va="center", ha="left",
                fontsize=5.0, fontweight="bold" if rdv > 0.35 else "normal",
                color="#0F5C49" if rdv > 0.35 else "#1F2937", zorder=5,
                bbox=dict(boxstyle="round,pad=0.05", fc="white", ec="none", alpha=0.90))
    ax.set_yticks(yo2); ax.set_yticklabels([e[0] for e in entries_o2], fontsize=5.7)
    ax.set_xlim(-0.18, 1.38)
    ax.set_xlabel(r"OOD $R^2$ & Incremental $R^2(\Delta R)$ on High-Load PACl+sPAC (n=16)")
    ax.set_title("OOD Test 2: High-Load PACl+sPAC (Genuine $\\Delta R$ Skill)", pad=8)

    # --- Panel d: Task B1 True OOD (Zero-Drift 0.910 Crushes All 18 ML Models!) ---
    ax = axes[1, 1]
    add_panel_label(ax, "d", x=-0.26, y=1.08)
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
        ("SA-MRML-ET",          *get_b1("SA-MRML-ET"),                  "#D55E00"),
        ("SA-MRML-RF",          *get_b1("SA-MRML-RF"),                  "#C0392B"),
        ("Direct-Log-Huber",    *get_b1("Direct-Log-Huber"),            "#6B7280"),
        ("Direct-Log-RF",       *get_b1("Direct-Log-RF"),               "#4B5563"),
        ("Direct-Log-ET",       *get_b1("Direct-Log-ET"),               "#374151"),
    ][::-1]
    yb = np.arange(len(entries_b))
    maes_b = [e[2] for e in entries_b]
    r2s_b  = [e[1] for e in entries_b]
    ax.barh(yb, maes_b, height=0.65, color=[e[3] for e in entries_b], edgecolor="#1F2937", lw=0.5, alpha=0.88)
    for yi, mv, rv in zip(yb, maes_b, r2s_b):
        ax.text(mv + 0.22, yi, f"MAE={fmt_hu(mv, 2)} ($R^2$={fmt_hu(rv, 2, signed=True)})", va="center", ha="left",
                fontsize=5.05, fontweight="bold" if yi == len(entries_b) - 1 else "normal",
                color="#1F5A96" if yi == len(entries_b) - 1 else "#1F2937")
    ax.set_yticks(yb); ax.set_yticklabels([e[0] for e in entries_b], fontsize=5.75)
    ax.set_xlim(0, 20.8)
    ax.set_xlabel(r"True OOD Pre-BW $R_{t2,\mathrm{init}}$ MAE (10$^{12}$ m$^{-1}$, n=21)")
    ax.set_title("Task B1 True OOD: Zero-Drift Beats All 18 ML (9 Shown)", pad=8)

    save_fig(fig, "Figure_4")


# ==============================================================================
# FIGURE 5: EPISODE-CLUSTERED 13-FEATURE OOF TREESHAP & LEAVE-GROUP-OUT VALIDATION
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
                        xy=(0.75, 8.0), xytext=(0.14, 3.8),
                        fontsize=5.3, color="#1F5A96", fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="#D1D5DB", lw=0.5, alpha=0.92),
                        arrowprops=dict(arrowstyle="->", color="#1F5A96", lw=0.85))

    add_panel_label(axes[0, 1], "b", x=-0.36, y=1.08)
    plot_beeswarm(axes[0, 1], Xa, sv_r, fa_tex, top_k=9,
                  title=r"Task A2 Attribution: Episode-Clustered ET ($z_{110}$)",
                  xlabel=r"OOF SHAP on $\ln(R_{t,110}/R_{t,25})$")
    axes[0, 1].text(0.98, 0.03,
                    "Leave-Group-Out Ep-CV:\n"
                    "Drop State (4f): $\\Delta$MAE +0.95\n"
                    "Drop Doses (3f): $\\Delta$MAE +0.81\n"
                    "Drop Kinetics (6f): $\\Delta$MAE 0.00\n"
                    "(7-Feat OOD $R^2$=0.913)",
                    transform=axes[0, 1].transAxes, ha="right", va="bottom", fontsize=4.85, color="#0F5C49",
                    bbox=dict(boxstyle="round,pad=0.16", fc="#ECFDF5", ec="#A7F3D0", lw=0.6, alpha=0.94))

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
    ax_c.annotate("Near-zero slope deadband:\nall 23 hardened O$_3$ cycles\n(23 of 30 points in band)",
                  xy=(-0.05, -0.025), xytext=(-2.45, -0.115),
                  fontsize=5.2, color=PAL["O3_Late"], fontweight="bold",
                  bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.90),
                  arrowprops=dict(arrowstyle="->", color=PAL["O3_Late"], lw=0.85))
    ax_c.set_xlim(np.percentile(x_dlp, 1) - 0.35, 0.25)
    ax_c.set_xlabel(r"Early Permeability Slope $dL_p/dt$ (LMH bar$^{-1}$ min$^{-1}$)")
    ax_c.set_ylabel(r"OOF SHAP Attribution for $z_{110}$")
    ax_c.legend(loc="lower left", fontsize=5.55)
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
# FIGURE 6: SAME-SPACE REPLAY (25L/20Wh), PURE PACl PHASE MAP, SCOPE 2/3 & NON-CIRCULAR DRIFT
# ==============================================================================
def plot_figure_6():
    pf   = pd.read_csv(os.path.join(DATA_DIR, "nsga2_pareto_front.csv"))
    t4   = pd.read_csv(os.path.join(TBL_DIR, "Table_4_ClosedLoop_LowCarbon_Optimization.csv"))
    bw   = pd.read_csv(os.path.join(DATA_DIR, "backwash_148_master.csv"))
    ph   = np.load(os.path.join(DATA_DIR, "phase_diagram_ebw_etap.npz"))

    fig, axes = plt.subplots(2, 2, figsize=(8.6, 7.1))
    plt.subplots_adjust(hspace=0.52, wspace=0.42)

    # --- Panel a: 4-Regime Conserving Pareto at Primary Physical 25 L / 20 Wh ---
    ax = axes[0, 0]
    add_panel_label(ax, "a", x=-0.16, y=1.10)
    for rgrp, mk in [("PAC", "o"), ("PAC+sPAC", "^"), ("O3_Early", "s"), ("O3_Late", "v")]:
        sub = pf[pf["RegimeGroup"] == rgrp].sort_values("CO2_Nat_g_m3")
        sc = ax.scatter(sub["CO2_Nat_g_m3"], sub["NetProd_m3_d"], c=sub["PeakRt_1e12"],
                        cmap="viridis_r", vmin=6, vmax=23, s=13, marker=mk, alpha=0.80, edgecolors="none")
        ax.plot(sub["CO2_Nat_g_m3"], sub["NetProd_m3_d"], color=PAL[rgrp], lw=0.8, alpha=0.55)
        r_fix = t4[(t4.RegimeGroup == rgrp) & (t4.Strategy.str.startswith("Actual"))].iloc[0]
        r_dr  = t4[(t4.RegimeGroup == rgrp) & (t4.Strategy.str.startswith("Discrete Rule"))].iloc[0]
        r_kn  = t4[(t4.RegimeGroup == rgrp) & (t4.Strategy.str.startswith("Online NSGA"))].iloc[0]
        r_et  = t4[(t4.RegimeGroup == rgrp) & (t4.Strategy.str.startswith("SA-MRML-ET"))].iloc[0]
        r_do  = t4[(t4.RegimeGroup == rgrp) & (t4.Strategy.str.startswith("Discrete Offline"))].iloc[0]
        ax.scatter(r_fix["CO2_Nat_g_m3"], r_fix["NetProd_m3_d"], marker="s", s=38, color="white", edgecolors="#111827", lw=1.0, zorder=6)
        ax.scatter(r_dr["CO2_Nat_g_m3"],  r_dr["NetProd_m3_d"],  marker="o", s=30, color="#10B981", edgecolors="#111827", lw=0.75, zorder=7)
        ax.scatter(r_kn["CO2_Nat_g_m3"],  r_kn["NetProd_m3_d"],  marker="*", s=110, color="#F59E0B", edgecolors="#111827", lw=0.65, zorder=8)
        ax.scatter(r_et["CO2_Nat_g_m3"],  r_et["NetProd_m3_d"],  marker="D", s=28, color="#7A287B", edgecolors="white", lw=0.65, zorder=8)
        ax.scatter(r_do["CO2_Nat_g_m3"],  r_do["NetProd_m3_d"],  marker="^", s=28, color="#0284C7", edgecolors="white", lw=0.55, zorder=8)
        ax.annotate("", xy=(r_et["CO2_Nat_g_m3"], r_et["NetProd_m3_d"]),
                    xytext=(r_fix["CO2_Nat_g_m3"], r_fix["NetProd_m3_d"]),
                    arrowprops=dict(arrowstyle="-|>", color=PAL[rgrp], lw=0.95, ls="--"))

    h_fix = ax.scatter([], [], marker="s", s=30, color="white", edgecolors="#111827", lw=0.95, label="Actual Fixed")
    h_dr  = ax.scatter([], [], marker="o", s=26, color="#10B981", edgecolors="#111827", lw=0.75, label="Discrete Rule {60,90,110,K}")
    h_et  = ax.scatter([], [], marker="D", s=26, color="#7A287B", edgecolors="white", lw=0.55, label="SA-MRML-ET {60,90,110,K}")
    h_do  = ax.scatter([], [], marker="^", s=26, color="#0284C7", edgecolors="white", lw=0.55, label="Discrete Oracle {60,90,110,K}")
    h_kn  = ax.scatter([], [], marker="*", s=65, color="#F59E0B", edgecolors="#111827", lw=0.55, label="Online NSGA-II (t$\\geq$45)")
    ax.legend(handles=[h_fix, h_dr, h_et, h_do, h_kn], loc="upper right", fontsize=4.95)

    r_pac_dr = t4[(t4.RegimeGroup == "PAC") & (t4.Strategy.str.startswith("Discrete Rule"))].iloc[0]
    r_pac_et = t4[(t4.RegimeGroup == "PAC") & (t4.Strategy.str.startswith("SA-MRML-ET"))].iloc[0]
    r_sp_et  = t4[(t4.RegimeGroup == "PAC+sPAC") & (t4.Strategy.str.startswith("SA-MRML-ET"))].iloc[0]
    ax.text(44.2, 30.0, f"PACl: Disc.Rule {r_pac_dr.Delta_NetProd_pct:+.1f}%/{r_pac_dr.Delta_SEC_Proc_pct:+.1f}%\nET {r_pac_et.Delta_NetProd_pct:+.1f}%/{r_pac_et.Delta_SEC_Proc_pct:+.1f}% SEC",
            fontsize=5.0, fontweight="bold", color=PAL["PAC"])
    ax.text(50.2, 24.5, r"O$_3$ Early (+0.4–1.8%)", fontsize=5.2, fontweight="bold", color=PAL["O3_Early"])
    ax.text(67.2, 22.8, f"PACl+sPAC:\nET {r_sp_et.Delta_NetProd_pct:+.1f}% Prod,\n{r_sp_et.Delta_SEC_Proc_pct:+.1f}% SEC", fontsize=5.1, fontweight="bold", color=PAL["PAC+sPAC"])
    ax.text(67.2, 14.0, r"O$_3$ Late Hardened" + "\n(15.0 min BW; ET $-$1.2%/+1.1%;\n100% Keep @ $\\geq$45 Wh)", fontsize=4.85, fontweight="bold", color=PAL["O3_Late"])

    cb = plt.colorbar(sc, ax=ax, fraction=0.044, pad=0.02)
    cb.set_label(r"Peak $R_t$ (10$^{12}$ m$^{-1}$)", fontsize=6.4)
    cb.ax.tick_params(labelsize=6.1)
    ax.set_xlabel(r"Pure-Process Carbon (g CO$_2$-eq m$^{-3}$, 25 L / 20 Wh)")
    ax.set_ylabel(r"Mass-Balance Net Productivity (m$^3$ d$^{-1}$)")
    ax.set_xlim(40, 88); ax.set_ylim(10.8, 32.6)
    ax.set_title("Mass-Balance Pareto & Same-Space Rules (25 L, 20 Wh)", pad=10)

    # --- Panel b: PURE PACl DUAL-AXIS 2D (E_bw, eta_p) PHASE MAP (NO CROSS-REGIME CLUTTER!) ---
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
    eb_c_50_pg = float(ph["ebw_crit_pgml_50L"]) * 1000.0

    EB, EP = np.meshgrid(ebg, epg)
    cf = ax.contourf(EB, EP, Z_pg, levels=np.linspace(-13, 8, 22), cmap="RdBu_r", extend="both")
    cs0 = ax.contour(EB, EP, Z_pg, levels=[0.0], colors=["#111827"], linewidths=1.8)
    ax.clabel(cs0, fmt={0.0: "SA-MRML-ET 0%"}, inline=True, fontsize=5.25, manual=[(35.0, 62.5)])
    ax.contour(EB, EP, Z_90, levels=[0.0], colors=["#0F5C49"], linestyles="--", linewidths=1.6)
    ax.annotate(f"Fixed 90m 0%\n({eb_c_90:.1f} Wh | {eb_c_90_m2:.2f} Wh m$^{{-2}}$)", xy=(eb_c_90, 60.0), xytext=(31.0, 72.0),
                ha="left", va="center", fontsize=4.8, fontweight="bold", color="#0F5C49",
                bbox=dict(boxstyle="round,pad=0.11", fc="white", ec="none", alpha=0.90),
                arrowprops=dict(arrowstyle="->", color="#0F5C49", lw=0.85))

    ax.scatter([20.0, 45.0, eb_c_90], [60.0, 60.0, 60.0], s=[42, 38, 30],
               color=["#1F5A96", "#B91C1C", "#0F5C49"], edgecolors="white", lw=0.85, zorder=7)
    ax.text(10.8, 63.0, "Physical basis (20 Wh):\nET $-$8.0% | 90m $-$6.8%", fontsize=4.8, fontweight="bold", color="#0F2C59",
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.90))
    ax.annotate("45 Wh upper:\nET +3.1% (re-opt +2.4%)", xy=(45.0, 59.5), xytext=(28.5, 49.0),
                ha="left", va="center", fontsize=4.85, fontweight="bold", color="#991B1B",
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.90),
                arrowprops=dict(arrowstyle="->", color="#991B1B", lw=0.8))
    ax.text(10.8, 46.2, f"2D $V_{{\\mathrm{{bw}}}}$=15–50 L stability:\nET $E_{{\\mathrm{{bw}}}}^*$={eb_c_50_pg:.1f}–38.3 Wh\n(beats 90m below ~35 Wh)",
            fontsize=4.65, color="#111827",
            bbox=dict(boxstyle="round,pad=0.12", fc="#F9FAFB", ec="#9CA3AF", lw=0.5, alpha=0.92))

    cb2 = plt.colorbar(cf, ax=ax, fraction=0.044, pad=0.02)
    cb2.set_label(r"SA-MRML-ET $\Delta\mathrm{SEC}_{\mathrm{proc}}$ (% vs Fixed)", fontsize=6.1)
    cb2.ax.tick_params(labelsize=6.0)
    ax.set_xlim(10, 58)
    ax.set_xlabel(r"Standard 15s+30s Backwash Energy $E_{\mathrm{bw}}$ (Wh event$^{-1}$)")
    ax.set_ylabel(r"Feed Pump Wire-to-Water Efficiency $\eta_p$ (%)")
    ax_top = ax.twiny()
    ax_top.spines["top"].set_visible(True); ax_top.spines["right"].set_visible(False)
    ax_top.set_xlim(10.0 / 11.4, 58.0 / 11.4)
    ax_top.set_xlabel(r"Area-Normalized $E_{\mathrm{bw}}/A$ (Wh m$^{-2}$ event$^{-1}$, $A=11.4$ m$^2$)", fontsize=6.5, labelpad=4)
    ax_top.tick_params(labelsize=6.4)
    ax.set_title(rf"PACl Phase Map (25 L; $E_{{\mathrm{{bw}}}}^*$: {eb_c_pg:.1f} / {eb_c_90:.1f} Wh)", pad=22)

    # --- Panel c: UNIFIED 2022 NATIONAL GRID SCOPE 2/3 CARBON CONTEXT (FULL BOUNDARY!) ---
    ax = axes[1, 0]
    add_panel_label(ax, "c", x=-0.26, y=1.08)
    items = [
        ("sPAC + Milling\n(Scope 3, Bio–Coal)",      9.0, 128.0, "#B91C1C", "9–128 (18–128 @10 mg L$^{-1}$)"),
        ("UF Hydraulic Base\n(Scope 2, 25 L/20 Wh)", 46.3,  71.1, "#1F5A96", "46.3–71.1"),
        ("PACl Coagulant\n(Scope 3, Form Span)",      2.0,  18.0, "#1A8F73", "2.0–18.0"),
        (r"On-site O$_3$ Gen." + "\n(Scope 2, Nat.)", 2.7,   8.0, "#E69F00", "2.7–8.0"),
        ("CIP/CEB + Sludge\n(Scope 2+3, Lit.)",       1.0,   5.0, "#64748B", "1.0–5.0"),
        ("1/NetRec sPAC Loss\n(Scope 3, F60 Trim)",   0.2,   3.6, "#D97706", "+0.2 to +3.6"),
        ("SA-MRML-ET $\\Delta$CO$_2$\n(15–45 Wh)",   -5.0,  12.4, "#7A287B", "−5.0 to +12.4 (F60 O$_3$: +13.6)"),
        ("+0.12 kW Aux. Bias\n(PACl 50L/45Wh)",      -4.9,   0.0, "#F59E0B", "−4.9 (dilution artifact)"),
    ][::-1]
    y_c = np.arange(len(items))
    for yi, (lbl, lo, hi, clr, txt) in enumerate(items):
        if lo < 0 and hi <= 0:
            ax.barh(yi, hi - lo, left=lo, height=0.58, color=clr, edgecolor="#92400E", lw=0.6, hatch="///", alpha=0.88)
        else:
            ax.barh(yi, hi - lo, left=lo, height=0.58, color=clr, edgecolor="#111827", lw=0.55, alpha=0.86)
        ax.text(max(hi, 0) + 2.5, yi, txt, va="center", ha="left", fontsize=4.95, fontweight="bold",
                color="#991B1B" if "128" in txt else ("#92400E" if "artifact" in txt else "#1F2937"))
    ax.axvline(0, color="#111827", lw=0.9)
    ax.set_yticks(y_c); ax.set_yticklabels([x[0] for x in items], fontsize=5.45)
    ax.set_xlim(-11, 206)
    ax.set_xlabel(r"Carbon Intensity / Marginal $\Delta$CO$_2$-eq (g CO$_2$-eq m$^{-3}$, 2022 Nat.)")
    ax.set_title("Complete Scope 2/3 Carbon Context (Unified Nat. Grid)", pad=8)

    # --- Panel d: NON-CIRCULAR OBSERVED STATE-SPACE DRIFT & SEASONAL VISCOSITY MAP (ZERO 7.05x!) ---
    ax = axes[1, 1]
    add_panel_label(ax, "d", x=-0.16, y=1.08)
    # Highlight observed 6.8x–7.3x unlogged gap cleanly (NO red circular 7.05x ROC line!)
    ax.axvspan(6.75, 7.35, color="#E5E7EB", alpha=0.65, zorder=0, label="Unlogged 87-h gap (6.8–7.3$\\times$)")

    for p, stg_f, lbl, clr, mk in [
        ("PAC",      None,    "Flood PACl (n=40)",        PAL["PAC"],      "o"),
        ("PAC+sPAC", None,    "Flood PACl+sPAC (n=49)",   PAL["PAC+sPAC"], "o"),
        ("O3",       "Early", r"Early O$_3$ (n=38)",      PAL["O3_Early"], "s"),
        ("O3",       "Late",  r"Late O$_3$ Ep. (n=21)",   PAL["O3_Late"],  "^"),
    ]:
        sub = bw[bw.proc == p] if stg_f is None else bw[(bw.proc == p) & (bw.stage == stg_f)]
        ax.scatter(sub["rt1_init_rel"], 100.0 * sub["Res_drop_frac"], s=18, alpha=0.80,
                   marker=mk, color=clr, edgecolors="white", lw=0.35, label=lbl, zorder=4)

    # Non-hardened Q25 = 47% (explicit n=127 label placed cleanly in open left space!)
    ax.axhline(47.0, xmax=0.63, color="#0F5C49", ls=":", lw=1.0, zorder=3)
    ax.text(0.95, 45.2, r"Non-hardened $Q_{25}$=47% (n=127)", ha="left", va="top", fontsize=4.75,
            fontweight="bold", color="#0F5C49", zorder=8,
            bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="#A7F3D0", lw=0.5, alpha=0.94))

    # Seasonal viscosity compensation shift arrow (-16.5% R_t adj. from +19.8% autumn mu rise: 10.31->8.60)
    ax.annotate("", xy=(8.60, 31.0), xytext=(10.31, 31.0),
                arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.38", color="#1F5A96", lw=1.4))
    ax.text(9.45, 34.0, r"$-16.5\%$ $R_t$ (+19.8% $\mu$)" + "\n(10.31$\\rightarrow$8.60$\\times$)", ha="center", va="bottom",
            fontsize=4.75, fontweight="bold", color="#1F5A96",
            bbox=dict(boxstyle="round,pad=0.09", fc="white", ec="#BFDBFE", lw=0.5, alpha=0.92))

    ax.text(7.75, 76, "Late-O$_3$ Single Episode (n=21):\nMed. 10.31$\\times$ (8.60$\\times$ T-adj.)\n$\\eta_R$=18.8% despite $\\eta_{\\mathrm{cyc}}$=91.2%\n(denominator-dominated\nstripping regime)",
            va="top", ha="left", fontsize=4.8, fontweight="bold", color="#B91C1C",
            bbox=dict(boxstyle="round,pad=0.14", fc="#FEF2F2", ec="#FECACA", lw=0.55, alpha=0.92))
    ax.annotate("Post-overload\nflush (seg 301, 88%)", xy=(19.3, 88.4), xytext=(9.2, 92.5),
                fontsize=4.9, color=PAL["PAC+sPAC"], fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=PAL["PAC+sPAC"], lw=0.75))

    format_clean_log(ax, axis="x", ticks=(1, 2, 4, 7, 12, 20))
    ax.set_xlim(0.9, 23.0); ax.set_ylim(0, 102)
    ax.set_xlabel(r"Relative Resistance $R_{t1,\mathrm{init}} / R_{\mathrm{base,ref}}$ ($R_{\mathrm{base,ref}}=1.74\times 10^{12}$ m$^{-1}$)")
    ax.set_ylabel("Total Resistance Stripping Fraction (%)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.48, -0.25), ncol=3, fontsize=5.15, handletextpad=0.25, columnspacing=0.55)
    ax.set_title("Observed State-Space Drift & Seasonal Viscosity Shift", pad=8)

    save_fig(fig, "Figure_6")


if __name__ == "__main__":
    plot_figure_3()
    plot_figure_4()
    plot_figure_5()
    plot_figure_6()
    print("v8 Main Figures 3-6 COMPLETED cleanly.")
