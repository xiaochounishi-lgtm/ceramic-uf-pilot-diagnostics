"""
04_plot_figures_1_to_3.py (v5 — Canonical Figures 1, 2 & SI Figure S1)
======================================================================
Publication-grade (600 DPI PNG + Vector PDF & SVG) plotting script:
  - Figure_1: Re-centered workflow (13 Pure Dose Features, Fold-Clipped Curvature,
    Inner-CV Ridge / SA-MRML-ET, Pure-Process E_bw* in Wh & Wh m^-2, Posterior Bound
    7.05 R_base,ref [Run-Cluster CI 2.70-7.10x]) + Dual-Channel PLC Resolution Gain.
  - Figure_2:
      (a) All 158 cycles >=110 min with VERIFIED periodic 3-4 min flood-season feed-pump
          pressure-flow cycling (110-140 kPa) annotation (replacing erroneous 10 kPa claim).
      (b) UNCENSORED full-cycle native NLS beta across ALL n=168 cycles (ZERO np.clip!;
          full vertical range showing all 5 extreme fits down to 0.050 and up to 3.80).
      (c) 1-min Sampled Reverse-TMP (kPa) vs resistance stripping (n=121/148).
      (d) State-space continuity across 148 transitions with posterior hardened bound 7.05x.
  - Figure_S1 (moved from main manuscript to SI!):
      (a-f) Exploratory unfiltered single-grab (n=1) backwash 3D-EEM raw contours.
      (g)   Exploratory IFE-corrected Peak B vs Peak C selectivity (n=7 UV-paired grabs)
            with flush-volume bubble legend. Mixed corrected/uncorrected FRI bar chart
            omitted intentionally for analytical consistency.
"""

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import ScalarFormatter, NullFormatter

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans", "Helvetica"],
    "mathtext.fontset": "dejavusans",
    "mathtext.default": "regular",
    "axes.unicode_minus": False,
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "font.size": 8.0,
    "axes.titlesize": 8.3,
    "axes.labelsize": 8.2,
    "xtick.labelsize": 7.3,
    "ytick.labelsize": 7.3,
    "legend.fontsize": 6.7,
    "axes.linewidth": 0.85,
    "xtick.major.width": 0.75,
    "ytick.major.width": 0.75,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.frameon": False,
})

PROJ_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJ_DIR, "data")
FIG_DIR  = os.path.join(PROJ_DIR, "figures")
VEC_DIR  = os.path.join(FIG_DIR, "Vector_PDF_SVG")
os.makedirs(VEC_DIR, exist_ok=True)

PAL = {
    "PAC":      "#1F5A96",
    "PAC+sPAC": "#1A8F73",
    "O3":       "#D55E00",
    "O3_EARLY": "#E69F00",
    "GRAY":     "#5A626A",
}
PROC_ORDER = ["PAC", "PAC+sPAC", "O3"]
PROC_LABELS = {
    "PAC": "PACl (Flood)",
    "PAC+sPAC": "PACl+sPAC (Flood)",
    "O3": r"O$_3$-only (Autumn)",
}
PROC_SHORT = ["PACl", "PACl+sPAC", r"O$_3$-only"]


def save_fig(fig, stem):
    fig.savefig(os.path.join(FIG_DIR, f"{stem}.png"), dpi=600, bbox_inches="tight", facecolor="white")
    fig.savefig(os.path.join(VEC_DIR, f"{stem}.pdf"), bbox_inches="tight", facecolor="white")
    fig.savefig(os.path.join(VEC_DIR, f"{stem}.svg"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {stem} (PNG 600 DPI + PDF + SVG)")


def add_panel_label(ax, label, x=-0.16, y=1.08):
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
# FIGURE 1: SYSTEM ARCHITECTURE & DUAL-CHANNEL PLC RESPONSIVENESS BOUNDARIES
# ==============================================================================
def plot_figure_1(plc, cyc):
    fig = plt.figure(figsize=(8.2, 6.0))
    gs = GridSpec(2, 2, height_ratios=[1.18, 1.0], width_ratios=[1.0, 1.18], hspace=0.46, wspace=0.38)

    ax_a = fig.add_subplot(gs[0, :])
    ax_a.set_xlim(0, 100); ax_a.set_ylim(0, 42)
    ax_a.axis("off")
    ax_a.text(-0.01, 1.02, "a", transform=ax_a.transAxes, fontsize=10.5, fontweight="bold", va="bottom")
    ax_a.text(2.5, 40.3, "Low-Resolution PLC Diagnostics, State-Anchored ML Boundaries & Pure-Process Water-Energy-Carbon Framework",
              fontsize=8.0, fontweight="bold", color="#1A2433", va="center")

    def box(x, y, w, h, title, body, fc, ec):
        ax_a.add_patch(patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2",
                                              facecolor=fc, edgecolor=ec, linewidth=1.1))
        hdr_h = 5.6
        ax_a.add_patch(patches.FancyBboxPatch((x, y + h - hdr_h), w, hdr_h, boxstyle="round,pad=0.3,rounding_size=1.1",
                                              facecolor=ec, edgecolor=ec, linewidth=0.9))
        ax_a.text(x + w / 2, y + h - hdr_h / 2, title, ha="center", va="center",
                  fontsize=7.0, fontweight="bold", color="white")
        ax_a.text(x + w / 2, y + (h - hdr_h) / 2, body, ha="center", va="center",
                  fontsize=5.85, color="#1F2937", linespacing=1.36)

    def arrow(x1, y1, x2, y2, color="#374151"):
        ax_a.annotate("", xy=(x2, y2), xytext=(x1, y1),
                      arrowprops=dict(arrowstyle="-|>,head_width=0.30,head_length=0.52", color=color, lw=1.25))

    ph_ebw_wh, ph_ebw_m2 = 36.7, 3.22
    ph_npz = os.path.join(DATA_DIR, "phase_diagram_ebw_etap.npz")
    if os.path.exists(ph_npz):
        pdat = np.load(ph_npz)
        ph_ebw_wh = float(pdat["ebw_crit_pgml_060"]) * 1000.0
        ph_ebw_m2 = float(pdat["ebw_crit_pgml_060_m2"])

    y0, bh = 11.5, 25.0
    box(1.0,  y0, 22.0, bh, "1. SiC Ceramic UF Pilot",
        "Shakou WTP (11.4 m$^2$, 60 nm)\nVariable-Flux Centrifugal Feed\n• PACl & PACl+sPAC (Flood)\n• O$_3$ Early & Late (Autumn)\n25,998 1-min PLC rows\n168 cycles | 148 BW events",
        "#F0F5FA", "#1F5A96")
    box(26.3, y0, 22.2, bh, "2. Dual-Channel Hydraulics",
        "Coarse TMP (10 kPa) + Q:\n  $L_p(t)$ up to 2.2$\\times$ step rate\n  Uncensored NLS $\\beta$ & $k_v$\n  Relative $R_t/R_{\\mathrm{base,ref}}$\nAux. EEM/UV (Fig. S1, n=1):\n  Qualitative SI context only",
        "#EDF7F4", "#1A8F73")
    box(51.8, y0, 22.0, bh, "3. State-Anchored ML",
        "13 Physical+Dose Feat. (Fold-Clip)\n6-Fold Run CV + Chrono + OOD\n• $R_{t,110}$: ET $R^2$=0.870 (CP 95.6%)\n  OOD: ET Med 0.949 / Ridge 0.898\n• Pre-BW OOD: Zero-Drift 0.910\n• Clean 13-Feat & Group SHAP",
        "#F6F0F8", "#7A287B")
    box(77.0, y0, 22.0, bh, "4. Conserving Trade-Offs",
        f"Simple Rules Match ML (OOF)\n• 2D ($E_{{\\mathrm{{bw}}}}, \\eta_p$) Phase Map:\n  PACl {ph_ebw_wh:.1f} Wh ({ph_ebw_m2:.2f} Wh m$^{{-2}}$)\n• Scope 2/3 & +0.12 kW bias\n• Posterior Hardened Bound:\n  7.05$\\times$ [CI 2.70–7.10$\\times$]",
        "#FDF3EC", "#D55E00")

    arrow(23.4, y0 + bh * 0.45, 25.9, y0 + bh * 0.45)
    arrow(48.9, y0 + bh * 0.45, 51.4, y0 + bh * 0.45)
    arrow(74.2, y0 + bh * 0.45, 76.6, y0 + bh * 0.45)

    ax_a.plot([88.0, 88.0, 12.0], [11.0, 7.6, 7.6], color="#1A8F73", lw=1.2, ls="--")
    ax_a.annotate("", xy=(12.0, 11.1), xytext=(12.0, 7.5),
                  arrowprops=dict(arrowstyle="-|>,head_width=0.30,head_length=0.52", color="#1A8F73", lw=1.2))
    ax_a.text(50.0, 2.5, "Offline Evaluation: 25-min PLC Telemetry $\\rightarrow$ Simple Hydraulic Rules / Multi-Horizon Timing (60/90/110/Keep) vs. Escalation Audit",
              ha="center", va="center", fontsize=6.35, fontweight="bold", color="#1A5F4D",
              bbox=dict(boxstyle="round,pad=0.38", facecolor="#E6F4F0", edgecolor="#1A8F73", lw=0.75))

    # --- Panel b: Signal Resolution Advantage ---
    ax_b = fig.add_subplot(gs[1, 0])
    add_panel_label(ax_b, "b", x=-0.18, y=1.08)
    x = np.arange(len(PROC_ORDER))
    w = 0.25
    tmp_r = [100.0 * cyc[cyc.proc == p]["tmp_chg_rate"].mean() for p in PROC_ORDER]
    q_r   = [100.0 * cyc[cyc.proc == p]["q_chg_rate"].mean()   for p in PROC_ORDER]
    lp_r  = [100.0 * cyc[cyc.proc == p]["lp_chg_rate"].mean()  for p in PROC_ORDER]

    b1 = ax_b.bar(x - w, tmp_r, width=w, color="#A6B1BC", edgecolor="#4B5563", lw=0.6, label="TMP only (10 kPa step)")
    b2 = ax_b.bar(x,     q_r,   width=w, color="#4C8CC8", edgecolor="#1F5A96", lw=0.6, label=r"Permeate $Q$ (0.01 m$^3$ h$^{-1}$)")
    b3 = ax_b.bar(x + w, lp_r,  width=w, color="#1A8F73", edgecolor="#0F5C49", lw=0.6, label=r"Coupled $L_p = J/\mathrm{TMP}$")
    for bars in [b1, b2, b3]:
        for bar in bars:
            h = bar.get_height()
            ax_b.text(bar.get_x() + bar.get_width() / 2, h + 1.8, f"{h:.0f}%",
                      ha="center", va="bottom", fontsize=6.4, color="#1F2937")
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(PROC_SHORT)
    ax_b.set_ylabel("Active 1-min Non-Zero Step Rate (%)")
    ax_b.set_ylim(0, 118)
    ax_b.legend(loc="upper right", fontsize=6.3)
    ax_b.set_title("Dual-Channel Responsiveness Over Coarse TMP", pad=8)

    # --- Panel c: Real 1-cycle zoom (seg 437: genuine flat 16-min 220 kPa plateau while Lp decays monotonically!) ---
    ax_c = fig.add_subplot(gs[1, 1])
    add_panel_label(ax_c, "c", x=-0.16, y=1.08)
    chosen_sid = 437
    g_ex = plc[(plc["seg_id"] == chosen_sid) & (plc["active"])].reset_index(drop=True)
    t_m = np.arange(len(g_ex))
    l1, = ax_c.plot(t_m, g_ex["TMP_kPa"], color="#6B7280", lw=1.45, drawstyle="steps-post", label="TMP (10 kPa step)")
    ax_c.set_xlabel("Elapsed Filtration Time within Cycle (min)")
    ax_c.set_ylabel("TMP (kPa)", color="#4B5563")
    ax_c.tick_params(axis="y", labelcolor="#4B5563")
    ax_c.set_ylim(192, 260)
    ax_c2 = ax_c.twinx()
    l2, = ax_c2.plot(t_m, g_ex["Lp"], color="#1A8F73", lw=1.55, label=r"Reconstructed $L_p$ (LMH bar$^{-1}$)")
    ax_c2.set_ylabel(r"$L_p$ (LMH bar$^{-1}$)", color="#0F5C49")
    ax_c2.tick_params(axis="y", labelcolor="#0F5C49")
    ax_c2.spines["right"].set_visible(True)
    ax_c2.spines["right"].set_color("#1A8F73")
    ax_c2.set_ylim(21, 38.5)
    ax_c.set_title(r"Cycle Zoom (O$_3$, 167 min): 10 kPa Plateau vs Reconstructed $L_p$", pad=8)
    ax_c.legend([l1, l2], [l1.get_label(), l2.get_label()], loc="upper right", fontsize=6.15)
    ax_c.axvspan(0, 25, color="#D9EFE9", alpha=0.58, zorder=0)
    ax_c.annotate("25-min Early Window\n(flat 220 kPa plateau,\n$L_p$: 34.3$\\rightarrow$28.6)", xy=(25.2, 204), xytext=(56, 200),
                  ha="left", va="center", fontsize=5.65, color="#0F5C49", fontweight="bold",
                  bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#A7D7C5", lw=0.6, alpha=0.94),
                  arrowprops=dict(arrowstyle="-|>", color="#0F5C49", lw=0.95, shrinkA=2, shrinkB=2))

    save_fig(fig, "Figure_1")


# ==============================================================================
# FIGURE 2: HYDRAULIC DECAY (TRUE 3-4 MIN PULSES), UNCENSORED NLS BETA & 148 BWs
# ==============================================================================
def plot_figure_2(plc, cyc, bw):
    fig, axes = plt.subplots(2, 2, figsize=(8.0, 6.5))
    plt.subplots_adjust(hspace=0.46, wspace=0.36)

    # --- Panel a: ALL 158 long cycles (>=110 min) with VERIFIED 3-4 min feed-pump cycling ---
    ax = axes[0, 0]
    add_panel_label(ax, "a", x=-0.16, y=1.08)
    grid_t = np.arange(2, 110, 2)
    for p in PROC_ORDER:
        sub_sids = cyc[(cyc.proc == p) & (cyc.dur_min >= 110)]["seg_id"].values
        curves = []
        for sid in sub_sids:
            g = plc[plc["seg_id"] == sid].reset_index(drop=True)
            lp = g["Lp"].values
            lp0 = np.nanmedian(lp[2:7])
            if lp0 > 0 and len(lp) >= 110:
                curves.append(lp[grid_t] / lp0)
        arr = np.array(curves)
        med = np.nanmedian(arr, axis=0)
        q25, q75 = np.nanpercentile(arr, 25, axis=0), np.nanpercentile(arr, 75, axis=0)
        ax.plot(grid_t, med, color=PAL[p], lw=1.8, label=f"{PROC_LABELS[p]} (n={len(curves)})")
        ax.fill_between(grid_t, q25, q75, color=PAL[p], alpha=0.16, linewidth=0)
    ax.axhline(0.58, color="#6B7280", ls="--", lw=0.9)
    ax.text(108, 0.595, r"PACl OOF Knee $\theta_{L_p}=0.58$", ha="right", va="bottom", fontsize=5.8, color="#374151",
            bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.82))
    ax.annotate("Periodic 3–4 min flood-season\nfeed-pump cycling (110–140 kPa)", xy=(18, 0.78), xytext=(22, 0.19),
                fontsize=5.55, color="#1F2937",
                bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#D1D5DB", lw=0.5, alpha=0.92),
                arrowprops=dict(arrowstyle="->", color="#4B5563", lw=0.8))
    ax.set_xlabel("Filtration Time within Cycle (min)")
    ax.set_ylabel(r"Normalized $L_p(t)/L_{p,0}$ ($L_{p,0}$: 3–7 min med.)")
    ax.set_xlim(0, 110); ax.set_ylim(0.12, 1.38)
    ax.legend(loc="upper right", fontsize=6.1)
    ax.set_title(r"Intra-Cycle Decay (All 158 Cycles $\geq$110 min)", pad=8)

    # --- Panel b: UNCENSORED FULL-CYCLE NATIVE NLS BETA (ALL n=168, ZERO CLIPPING!) ---
    ax = axes[0, 1]
    add_panel_label(ax, "b", x=-0.16, y=1.08)
    rng = np.random.default_rng(42)
    data_b, kv_meds, r2_meds, tmp_rats = [], [], [], []
    for p in PROC_ORDER:
        sub_all = cyc[cyc.proc == p]
        data_b.append(sub_all["nls_beta"].dropna().values)  # ZERO CLIPPING!
        kv_meds.append(sub_all["kv_fouling_rate"].median())
        r2_meds.append(sub_all["nls_r2"].median())
        tmp_rats.append(sub_all["tmp_ratio"].median())

    # Boxplot (IQR + 5-95% whiskers) + ALL uncensored points (transparently showing min=0.050 to max=3.80!)
    bp = ax.boxplot(data_b, positions=[0, 1, 2], widths=0.38, whis=(5, 95),
                    showfliers=False, patch_artist=True,
                    medianprops=dict(color="#111827", lw=2.0),
                    whiskerprops=dict(color="#4B5563", lw=0.9),
                    capprops=dict(color="#4B5563", lw=0.9))
    for i, patch in enumerate(bp["boxes"]):
        patch.set_facecolor(PAL[PROC_ORDER[i]]); patch.set_alpha(0.28); patch.set_edgecolor(PAL[PROC_ORDER[i]]); patch.set_linewidth(1.0)
    for i, vals in enumerate(data_b):
        jit = rng.normal(0, 0.055, size=len(vals))
        ax.scatter(np.full(len(vals), i) + jit, vals, s=11, color=PAL[PROC_ORDER[i]], alpha=0.58, edgecolors="none", zorder=4)
        med = np.median(vals)
        q75 = np.percentile(vals, 75)
        y_lbl = max(q75 + 0.22, med + 0.42) if i < 2 else 1.52
        ax.text(i, y_lbl, rf"$\beta$={med:.3f}" + f"\n(n={len(vals)})", ha="center", va="bottom",
                fontsize=5.85, fontweight="bold", color="#111827",
                bbox=dict(boxstyle="round,pad=0.13", fc="white", ec="none", alpha=0.88))
        ax.text(i, -0.52, f"$k_v$={kv_meds[i]:.3f}\n$R^2$={r2_meds[i]:.2f} | {tmp_rats[i]:.1f}$\\times$TMP",
                ha="center", va="bottom", fontsize=5.35, color="#374151",
                bbox=dict(boxstyle="round,pad=0.12", fc="#F9FAFB", ec="#E5E7EB", lw=0.5))

    ax.axhline(1.0, color="#374151", ls="--", lw=0.95)
    ax.text(2.49, 1.06, r"Linear ($\beta$=1.0)", ha="right", va="bottom", fontsize=5.7, color="#374151",
            bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.86))
    ax.text(-0.46, 3.92, r"Uncensored (min 0.05, max 3.80)", ha="left", va="top", fontsize=5.55, color="#1F5A96", style="italic")
    ax.text(2.47, 3.92, r"$k_v$: $10^{12}$ m$^{-1}$ (L m$^{-2}$)$^{-1}$", ha="right", va="top", fontsize=5.3, color="#374151",
            bbox=dict(boxstyle="round,pad=0.10", fc="#F9FAFB", ec="#E5E7EB", lw=0.45))
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(PROC_SHORT)
    ax.set_ylabel(r"Full-Cycle Native NLS $\beta$ (All n=168, Unclipped)")
    ax.set_ylim(-0.62, 4.05); ax.set_xlim(-0.52, 2.54)
    ax.set_title(r"Uncensored NLS $\Delta R_t = \alpha v^\beta$ & Model-Free $k_v$", pad=8)

    # --- Panel c: Non-zero Reverse-TMP vs Stripping (n=121 detected pulses) ---
    ax = axes[1, 0]
    add_panel_label(ax, "c", x=-0.16, y=1.08)
    bw_nz = bw[bw["bw_neg_tmp_peak_kPa"] > 0].copy()
    for p in PROC_ORDER:
        sub = bw_nz[bw_nz.proc == p]
        ax.scatter(sub["bw_neg_tmp_peak_kPa"], 100.0 * sub["Res_drop_frac"],
                   s=21, alpha=0.75, color=PAL[p], edgecolors="white", lw=0.4, label=f"{PROC_LABELS[p]} (n={len(sub)})")
    ax.annotate("Late-Autumn O$_3$\nHardened (14–21%)", xy=(175, 19), xytext=(228, 7),
                fontsize=6.1, color=PAL["O3"], fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.88),
                arrowprops=dict(arrowstyle="->", color=PAL["O3"], lw=0.95))
    ax.annotate("High Reverse-TMP\nRelease (365–440 kPa)", xy=(380, 81), xytext=(298, 92),
                fontsize=6.0, color=PAL["PAC+sPAC"], fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.88),
                arrowprops=dict(arrowstyle="->", color=PAL["PAC+sPAC"], lw=0.95))
    ax.text(0.025, 0.965, f"n={len(bw_nz)}/148 detected\n(27 missed 0-kPa excl.)",
            transform=ax.transAxes, va="top", ha="left", fontsize=5.8, color="#4B5563",
            bbox=dict(boxstyle="round,pad=0.18", fc="#F9FAFB", ec="#D1D5DB", lw=0.6))
    ax.set_xlabel("1-min Sampled Reverse-TMP (kPa)")
    ax.set_ylabel("Resistance Stripping Fraction (%)")
    ax.set_xlim(95, 475); ax.set_ylim(0, 108)
    ax.legend(loc="lower right", fontsize=6.0, bbox_to_anchor=(1.0, 0.16))
    ax.set_title("1-min Sampled Reverse-TMP vs Resistance Release", pad=8)

    # --- Panel d: State-space continuity across all 148 backwashes ---
    ax = axes[1, 1]
    add_panel_label(ax, "d", x=-0.16, y=1.08)
    for p, stg, lbl, clr, mk in [
        ("PAC",      "Flood", "PACl (n=40)",              PAL["PAC"],      "o"),
        ("PAC+sPAC", "Flood", "PACl+sPAC (n=49)",         PAL["PAC+sPAC"], "o"),
        ("O3",       "Early", r"O$_3$ Early (n=38)",      PAL["O3_EARLY"], "s"),
        ("O3",       "Late",  r"O$_3$ Late Hard. (n=21)", PAL["O3"],       "^"),
    ]:
        sub = bw[(bw.proc == p) & (bw.stage == stg)]
        ax.scatter(sub["rt1_init"], sub["rt2_init"], s=21, alpha=0.78, marker=mk,
                   color=clr, edgecolors="white", lw=0.4, label=lbl)
    lims = [1.5, 38]
    ax.plot(lims, lims, "k--", lw=1.0, label="Zero Drift (1:1)")
    ax.fill_between(lims, [l * 0.8 for l in lims], [l * 1.2 for l in lims], color="#9CA3AF", alpha=0.14, label=r"$\pm$20% drift band")
    rect = patches.Rectangle((12.3, 12.3), 23.0, 23.0, linewidth=1.0, edgecolor=PAL["O3"], facecolor=PAL["O3"], alpha=0.08, ls=":")
    ax.add_patch(rect)
    ax.text(19.5, 11.4, "Posterior bound\n" + r"$\geq$7.05 $R_{\mathrm{base,ref}}$", ha="center", va="top", fontsize=5.55, color=PAL["O3"], fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.90))
    ax.annotate("Post-overload\nflush (seg 301)", xy=(33.6, 8.8), xytext=(15.5, 4.9),
                fontsize=5.5, color=PAL["PAC+sPAC"],
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85),
                arrowprops=dict(arrowstyle="->", color=PAL["PAC+sPAC"], lw=0.8))
    ax.annotate("Transient jump\npair (seg 198/365)", xy=(3.35, 11.2), xytext=(5.1, 13.6),
                fontsize=5.3, color="#4B5563",
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.88),
                arrowprops=dict(arrowstyle="->", color="#6B7280", lw=0.75))
    format_clean_log(ax, axis="both", ticks=(2, 5, 10, 20, 30))
    ax.set_xlim(lims); ax.set_ylim(lims)
    ax.set_xlabel(r"Pre-Cycle Initial Resistance $R_{t1,\mathrm{init}}$ (10$^{12}$ m$^{-1}$)")
    ax.set_ylabel(r"Post-BW Initial Resistance $R_{t2,\mathrm{init}}$ (10$^{12}$ m$^{-1}$)")
    ax.legend(loc="upper left", fontsize=5.55, ncol=1)
    ax.set_title("State-Space Continuity Across 148 Backwashes", pad=8)

    save_fig(fig, "Figure_2")


# ==============================================================================
# SUPPLEMENTARY FIGURE S1: AUXILIARY EXPLORATORY 3D-EEM (MOVED TO SI; NO MIXED 3g!)
# ==============================================================================
def plot_figure_s1(eem_df):
    npz = np.load(os.path.join(DATA_DIR, "eem_bw_contours.npz"))
    ex, em = npz["ex"], npz["em"]
    ex_mask = (ex >= 220) & (ex <= 420)
    em_mask = (em >= 260) & (em <= 540)
    ex_s, em_s = ex[ex_mask], em[em_mask]

    fig = plt.figure(figsize=(8.0, 7.6))
    gs_top = GridSpec(2, 3, top=0.95, bottom=0.44, left=0.08, right=0.89, hspace=0.22, wspace=0.18)
    gs_bot = GridSpec(1, 1, top=0.33, bottom=0.10, left=0.16, right=0.88)

    specs = [
        ("PAC_15+15_raw",      "a  PACl (15s+15s, High Abs)",          0, 0),
        ("PAC+sPAC_15+30_raw", "b  PACl+sPAC (15s+30s, Paired)",       0, 1),
        ("O3_15+15_raw",       r"c  O$_3$ Late (15s+15s)",             0, 2),
        ("PAC_30+30_raw",      "d  PACl (30s+30s, No UV)",             1, 0),
        ("PAC+sPAC_30+30_raw", "e  PACl+sPAC (30s+30s, No UV)",        1, 1),
        ("O3_30+30_raw",       r"f  O$_3$ Late (30s+30s)",             1, 2),
    ]
    levels = np.linspace(0, 26000, 27)
    cmap = plt.cm.turbo

    for key, title, r, c in specs:
        ax = fig.add_subplot(gs_top[r, c])
        mat = npz[key][np.ix_(em_mask, ex_mask)]
        mat_plot = np.nan_to_num(np.clip(mat, 0, 26000), nan=0.0)
        cf = ax.contourf(ex_s, em_s, mat_plot, levels=levels, cmap=cmap)
        ax.axvline(250, color="white", ls="--", lw=0.75, alpha=0.85)
        ax.axhline(330, xmax=(250 - 220) / (420 - 220), color="white", ls="--", lw=0.75, alpha=0.85)
        ax.axhline(380, color="white", ls="--", lw=0.75, alpha=0.85)
        for lx, ly, lbl in [(234, 305, "I"), (234, 355, "II"), (234, 455, "III"), (305, 348, "IV"), (335, 455, "V")]:
            ax.text(lx, ly, lbl, color="white", fontsize=6.4, fontweight="bold", ha="center", va="center",
                    bbox=dict(boxstyle="round,pad=0.1", fc="black", ec="none", alpha=0.38))
        if key == "O3_15+15_raw":
            ax.scatter([275], [310], marker="+", s=45, color="white", lw=1.2, zorder=6)
            ax.text(292, 294, "Peak B\n(275/310)", color="white", fontsize=5.8, fontweight="bold",
                    ha="left", va="center", bbox=dict(boxstyle="round,pad=0.12", fc="black", ec="none", alpha=0.45))
        ax.set_title(title, fontsize=7.2, fontweight="bold", pad=4, loc="left")
        if r == 1:
            ax.set_xlabel("Excitation (nm)", fontsize=7.5)
        else:
            ax.set_xticklabels([])
        if c == 0:
            ax.set_ylabel("Emission (nm)", fontsize=7.5)
        else:
            ax.set_yticklabels([])
        ax.set_xlim(220, 420); ax.set_ylim(260, 540)

    cbar_ax = fig.add_axes([0.91, 0.44, 0.016, 0.51])
    cb = fig.colorbar(cf, cax=cbar_ax)
    cb.set_label("Blank-Subtracted Fluorescence (a.u., raw no-IFE)", fontsize=7.2)
    cb.ax.tick_params(labelsize=6.6)

    # --- Panel g ONLY (IFE-Corrected Peak B vs C; mixed corrected/uncorrected FRI omitted!) ---
    ax_g = fig.add_subplot(gs_bot[0, 0])
    add_panel_label(ax_g, "g", x=-0.12, y=1.08)
    bw_all = eem_df[(eem_df.sample_type == "Backwash_Waste") & (eem_df.PkB_IFE.notna())].copy()
    x_line = np.linspace(0, 10.5, 100)
    for slope, lbl, lx, ly in [(1.0, "B/C = 1", 6.8, 7.4), (4.0, "B/C = 4", 6.2, 25.5), (8.0, "B/C = 8", 4.2, 34.4)]:
        ax_g.plot(x_line, slope * x_line, color="#9CA3AF", ls=":", lw=0.85, zorder=1)
        ax_g.text(lx, ly, lbl, fontsize=5.9, color="#6B7280", ha="center", va="bottom",
                  bbox=dict(boxstyle="round,pad=0.06", fc="white", ec="none", alpha=0.82))

    vol_size = {"15+15": 52, "15+30": 88, "30+30": 88, "30+60": 140}
    label_offsets = {
        ("PAC", "15+15"):      (0.35, 3.2,  "PACl 15+15 (B/C=3.8)", False),
        ("PAC", "15+30"):      (0.45, -1.8, "PACl 15+30 (B/C=4.3)", False),
        ("PAC+sPAC", "15+30"): (0.45, 3.2,  "P+sPAC 15+30 (B/C=0.8)", True),
        ("PAC+sPAC", "30+60"): (0.48, -0.4, "P+sPAC 30+60 (B/C=0.8)", False),
        ("O3", "15+15"):       (0.45, 4.5,  r"O$_3$ Late 15+15 (B/C=7.9)", True),
        ("O3", "15+30"):       (0.45, 0.9,  r"O$_3$ Late 15+30 (B/C=7.9)", False),
        ("O3", "30+30"):       (0.45, 0.3,  r"O$_3$ Late 30+30 (B/C=3.4)", False),
    }
    for _, r in bw_all.iterrows():
        pr, bt = r["proc"], r["bw_tag"]
        xc, yb = r["PkC_IFE"] / 1000.0, r["PkB_IFE"] / 1000.0
        sz = vol_size.get(bt, 85)
        if pr == "PAC":
            ax_g.scatter(xc, yb, s=sz, facecolors="none", edgecolors=PAL[pr], lw=1.6, zorder=5)
        else:
            ax_g.scatter(xc, yb, s=sz, color=PAL[pr], edgecolors="white", lw=0.6, alpha=0.90, zorder=5)
        dx, dy, txt, use_arrow = label_offsets[(pr, bt)]
        tx, ty = (0.35, 30.8) if (pr == "O3" and bt == "15+15") else (xc + dx, yb + dy)
        if use_arrow:
            ax_g.annotate(txt, xy=(xc, yb), xytext=(tx, ty),
                          fontsize=5.6, color=PAL[pr], fontweight="bold", ha="left", va="center",
                          bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.88),
                          arrowprops=dict(arrowstyle="->", color=PAL[pr], lw=0.75, shrinkA=1, shrinkB=4))
        else:
            ax_g.text(tx, ty, txt, fontsize=5.6, color=PAL[pr], fontweight="bold", ha="left", va="center",
                      bbox=dict(boxstyle="round,pad=0.06", fc="white", ec="none", alpha=0.82))

    s15 = ax_g.scatter([], [], s=52,  color="#6B7280", alpha=0.65, label="15 s flush (25 L)")
    s30 = ax_g.scatter([], [], s=88,  color="#6B7280", alpha=0.65, label="30 s flush (50 L)")
    s60 = ax_g.scatter([], [], s=140, color="#6B7280", alpha=0.65, label="60 s flush (100 L)")
    leg_sz = ax_g.legend(handles=[s15, s30, s60], loc="lower right", fontsize=5.5,
                         title="Water flush vol.", title_fontsize=5.6, frameon=True,
                         facecolor="white", edgecolor="#D1D5DB", framealpha=0.92)
    ax_g.add_artist(leg_sz)

    h1 = ax_g.scatter([], [], s=58, facecolors="none", edgecolors=PAL["PAC"], lw=1.4, label=r"PACl (High-Abs IFE, $A_{254}\approx 0.79$)")
    h2 = ax_g.scatter([], [], s=58, color=PAL["PAC+sPAC"], label="PACl+sPAC (Paired blank, IFE)")
    h3 = ax_g.scatter([], [], s=58, color=PAL["O3"], label=r"O$_3$ Late (Zeroed blank, IFE)")
    ax_g.legend(handles=[h1, h2, h3], loc="upper center", bbox_to_anchor=(0.48, -0.25), ncol=3, fontsize=5.6)
    ax_g.set_xlim(-0.2, 10.6); ax_g.set_ylim(-1.0, 38.5)
    ax_g.set_xlabel(r"IFE-Corrected Humic Peak C ($\times 10^3$ a.u.)")
    ax_g.set_ylabel(r"IFE-Corrected Tyrosine Peak B ($\times 10^3$ a.u.)")
    ax_g.set_title("Auxiliary Exploratory IFE-Corrected Peak B vs C (n=7 UV-Paired Unfiltered Grabs, n=1/Protocol)", pad=8, fontsize=7.6)

    save_fig(fig, "Figure_S1")


if __name__ == "__main__":
    plc = pd.read_csv(os.path.join(DATA_DIR, "plc_25998_clean.csv"))
    cyc = pd.read_csv(os.path.join(DATA_DIR, "cycles_168_master.csv"))
    bw  = pd.read_csv(os.path.join(DATA_DIR, "backwash_148_master.csv"))
    eem = pd.read_csv(os.path.join(DATA_DIR, "eem_29_master.csv"))

    plot_figure_1(plc, cyc)
    plot_figure_2(plc, cyc, bw)
    plot_figure_s1(eem)
    print("v5 Figures 1, 2 & SI Figure S1 COMPLETED cleanly.")
