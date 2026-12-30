"""
04_plot_figures_1_to_3.py (v8 — Canonical Main Figures 1, 2 & Clean Raw SI Figure S1)
=====================================================================================
Publication-grade (600 DPI PNG + Vector PDF & SVG) plotting script:
  - Figure_1:
      (a) Upgraded P&ID + v8 Diagnostic Pipeline explicitly showing:
          Raw River Water -> Full-Scale Coagulation-Sedimentation Basin (Clarified Water)
          -> Inline Pilot PACl / PACl+sPAC / O3 -> Fixed-Speed Pump (Unlogged Header Shifts)
          -> 11.4 m^2 Tubular SiC UF (60 nm) -> 9-min Valve-Closed O3 Soak, feeding
          Episode-Clustered ML (R^2(dR) +0.52, Mondrian L>=Rt,25, Dual OOD, Zero-Drift 0.91)
          and Conserving Water-Energy-Carbon (25 L / 20 Wh physical basis, 2D (V_bw, E_bw)).
      (b) Active 1-min step rate comparing coarse 10 kPa TMP, Q, and coupled Lp = J/TMP
          (transparently noting +0.4-2.4 pp marginal gain over Q alone).
      (c) Real late-autumn O3 cycle zoom (seg 437: min 1 210 kPa -> min 2-17 flat 220 kPa
          plateau -> min 18 230 kPa, min 52 isolated 210 kPa blip).
  - Figure_2:
      (a) All 158 cycles >=110 min with Lp,0 (3-7 min med.), verified 3-4 min upstream
          flood header/pump cycling (110-140 kPa), and v8 PACl OOF theta_Lp thresholds.
      (b) Uncensored full-cycle native NLS beta (n=168, zero clipping) annotating BOTH
          native and 5-min de-pulsed R^2 (0.60->0.94, 0.63->0.90, 0.95->0.98).
      (c) 1-min Sampled Reverse-TMP (kPa) vs resistance stripping fraction (n=121/148).
      (d) State-space continuity across 148 transitions labeling the observed Oct 18-21
          hardened episode (8.3-12.3x R_base,ref; ZERO circular 7.05x ROC label!).
  - Figure_S1 (CLEAN RAW 2x3 CONTOURS ONLY — ILLEGAL UNFILTERED B/C_IFE PANEL DELETED!):
      (a-f) Blank-subtracted, Rayleigh-masked (no Peak B cut) raw exploratory 3D-EEM
            contours (n=1/protocol, unfiltered, arbitrary units; qualitative SI context only).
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
    "legend.fontsize": 6.6,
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
# FIGURE 1: PILOT P&ID, V8 WORKFLOW & DUAL-CHANNEL PLC RESPONSIVENESS
# ==============================================================================
def plot_figure_1(plc, cyc):
    fig = plt.figure(figsize=(8.3, 6.2))
    gs = GridSpec(2, 2, height_ratios=[1.26, 1.0], width_ratios=[1.0, 1.18], hspace=0.45, wspace=0.38)

    ax_a = fig.add_subplot(gs[0, :])
    ax_a.set_xlim(0, 100); ax_a.set_ylim(0, 46)
    ax_a.axis("off")
    ax_a.text(-0.01, 1.02, "a", transform=ax_a.transAxes, fontsize=10.5, fontweight="bold", va="bottom")
    ax_a.text(2.4, 44.3, "Pilot Process Train (P&ID), Low-Resolution PLC Diagnostics, Episode-Clustered ML & Mass-Balance Energy Framework",
              fontsize=7.5, fontweight="bold", color="#1A2433", va="center")

    # Compact top P&ID schematic ribbon
    pid_nodes = [
        (1.0,  15.2, "Raw Pearl River\n(13.2–2,264 NTU)", "#EFF6FF", "#1F5A96"),
        (18.5, 19.8, "Full-Scale Coag.–Sed.\nBasin (Clarified Feed)", "#E0F2FE", "#0369A1"),
        (40.6, 18.8, "Inline Pilot Dosing\nPACl / PACl+sPAC / O$_3$", "#EDF7F4", "#1A8F73"),
        (61.7, 17.5, "Fixed-Speed Pump\n(Unlogged Header)", "#FEF3C7", "#B45309"),
        (81.5, 17.5, "11.4 m$^2$ SiC UF\n+ 9m Valve O$_3$ Soak", "#FCE7F3", "#9D174D"),
    ]
    for px, pw, ptxt, pfc, pec in pid_nodes:
        ax_a.add_patch(patches.FancyBboxPatch((px, 34.4), pw, 7.2, boxstyle="round,pad=0.25,rounding_size=0.9",
                                              facecolor=pfc, edgecolor=pec, linewidth=0.95))
        ax_a.text(px + pw / 2, 38.0, ptxt, ha="center", va="center", fontsize=5.35, fontweight="bold", color="#111827", linespacing=1.22)
    for x1, x2 in [(16.5, 18.2), (38.6, 40.3), (59.7, 61.4), (79.5, 81.2)]:
        ax_a.annotate("", xy=(x2, 38.0), xytext=(x1, 38.0),
                      arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.40", color="#374151", lw=1.05))

    def box(x, y, w, h, title, body, fc, ec):
        ax_a.add_patch(patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.28,rounding_size=1.1",
                                              facecolor=fc, edgecolor=ec, linewidth=1.05))
        hdr_h = 5.0
        ax_a.add_patch(patches.FancyBboxPatch((x, y + h - hdr_h), w, hdr_h, boxstyle="round,pad=0.28,rounding_size=1.0",
                                              facecolor=ec, edgecolor=ec, linewidth=0.85))
        ax_a.text(x + w / 2, y + h - hdr_h / 2, title, ha="center", va="center",
                  fontsize=6.7, fontweight="bold", color="white")
        ax_a.text(x + w / 2, y + (h - hdr_h) / 2, body, ha="center", va="center",
                  fontsize=5.55, color="#1F2937", linespacing=1.32)

    def arrow(x1, y1, x2, y2, color="#374151"):
        ax_a.annotate("", xy=(x2, y2), xytext=(x1, y1),
                      arrowprops=dict(arrowstyle="-|>,head_width=0.28,head_length=0.48", color=color, lw=1.18))

    ph_ebw_wh, ph_ebw_m2 = 37.4, 3.28
    ph_npz = os.path.join(DATA_DIR, "phase_diagram_ebw_etap.npz")
    if os.path.exists(ph_npz):
        pdat = np.load(ph_npz)
        ph_ebw_wh = float(pdat["ebw_crit_pgml_060"]) * 1000.0
        ph_ebw_m2 = float(pdat["ebw_crit_pgml_060_m2"])

    y0, bh = 8.4, 23.2
    box(1.0,  y0, 22.0, bh, "1. Cross-Seasonal Data",
        "Shakou WTP (18.05 eq. days)\n• PACl & PACl+sPAC (Flood)\n• O$_3$ Early & Late (Autumn)\n25,998 1-min PLC rows\n168 cycles | 148 BWs\n360 perm. grabs (<1 NTU)",
        "#F0F5FA", "#1F5A96")
    box(26.3, y0, 22.2, bh, "2. Dual-Channel Hydraulics",
        "Coarse TMP (10 kPa) + Q:\n• $L_p$ up to 2.2$\\times$ vs TMP\n• De-pulsed NLS $R^2$ 0.90–0.98\n• Header/valve cycling (3–4m)\n• Qualitative raw 3D-EEM\n  archived in SI (Fig. S1)",
        "#EDF7F4", "#1A8F73")
    box(51.8, y0, 22.0, bh, "3. Episode-Clustered ML",
        "13 Feat. | Symmetric 300/8/3\n• $R_{t,110}$ Ep-CV: 0.838 ($R^2_\\Delta$ +0.52)\n• Mondrian $L\\geq R_{t,25}$: 94.9%\n• 2nd OOD: 0.761 ($R^2_\\Delta$ +0.48)\n• Pre-BW: Zero-Drift wins\n  CV (0.73) & OOD (0.91)",
        "#F6F0F8", "#7A287B")
    box(77.0, y0, 22.0, bh, "4. Water–Energy–Carbon",
        f"Physical Basis: 25 L, 20 Wh\n• Same-space rules match ML\n• 2D ($V_{{\\mathrm{{bw}}}},E_{{\\mathrm{{bw}}}}$) & {ph_ebw_wh:.1f} Wh\n  ({ph_ebw_m2:.2f} Wh m$^{{-2}}$) break-even\n• Scope 3 sPAC (9–128 g CO$_2$)\n• T-adjusted state-space drift",
        "#FDF3EC", "#D55E00")

    arrow(23.4, y0 + bh * 0.45, 25.9, y0 + bh * 0.45)
    arrow(48.9, y0 + bh * 0.45, 51.4, y0 + bh * 0.45)
    arrow(74.2, y0 + bh * 0.45, 76.6, y0 + bh * 0.45)

    ax_a.text(50.0, 2.8, "Static-Replay Evaluation: 25-min PLC Telemetry $\\rightarrow$ Discrete/Online Hydraulic Rules vs. Multi-Horizon ML ({60, 90, 110, Keep}) & Staged CIP Audit",
              ha="center", va="center", fontsize=6.1, fontweight="bold", color="#1A5F4D",
              bbox=dict(boxstyle="round,pad=0.35", facecolor="#E6F4F0", edgecolor="#1A8F73", lw=0.75))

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
    ax_b.text(0.98, 0.72, r"$L_p$ vs $Q$ alone:" + "\n+0.4 to +2.4 pp\n(incl. flood cycling)",
              transform=ax_b.transAxes, ha="right", va="top", fontsize=5.25, color="#374151",
              bbox=dict(boxstyle="round,pad=0.15", fc="#F9FAFB", ec="#D1D5DB", lw=0.55))
    ax_b.set_xticks(x)
    ax_b.set_xticklabels(PROC_SHORT)
    ax_b.set_ylabel("Active 1-min Non-Zero Step Rate (%)")
    ax_b.set_ylim(0, 130)
    ax_b.legend(loc="upper right", fontsize=6.15)
    ax_b.set_title("Dual-Channel Responsiveness Over Coarse TMP", pad=8)

    # --- Panel c: Real 1-cycle zoom (seg 437: min 1 210 kPa -> min 2-17 flat 220 kPa -> min 18 230 kPa) ---
    ax_c = fig.add_subplot(gs[1, 1])
    add_panel_label(ax_c, "c", x=-0.16, y=1.08)
    g_ex = plc[(plc["seg_id"] == 437) & (plc["active"])].reset_index(drop=True)
    t_m = np.arange(1, len(g_ex) + 1)  # 1-based active filtration minute!
    l1, = ax_c.plot(t_m, g_ex["TMP_kPa"], color="#6B7280", lw=1.45, drawstyle="steps-post", label="TMP (10 kPa step)")
    ax_c.set_xlabel("Active Filtration Minute within Cycle (1-based)")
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
    ax_c.set_title(r"Cycle Zoom (O$_3$, Seg 437, 167 min): Plateau vs $L_p$", pad=8)
    ax_c.legend([l1, l2], [l1.get_label(), l2.get_label()], loc="upper right", fontsize=6.15)
    ax_c.axvspan(1, 25, color="#D9EFE9", alpha=0.58, zorder=0)
    ax_c.annotate("25-min Early Window\n(min 1–25 $L_p$: 34.3$\\rightarrow$28.6;\nmin 2–17 flat 220 kPa)", xy=(25.5, 204), xytext=(58, 200),
                  ha="left", va="center", fontsize=5.45, color="#0F5C49", fontweight="bold",
                  bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#A7D7C5", lw=0.6, alpha=0.94),
                  arrowprops=dict(arrowstyle="-|>", color="#0F5C49", lw=0.95, shrinkA=2, shrinkB=2))
    ax_c.annotate("1-min sensor blip\n(min 52, 210 kPa)", xy=(52, 210), xytext=(36, 246),
                  ha="left", va="center", fontsize=5.1, color="#4B5563",
                  bbox=dict(boxstyle="round,pad=0.13", fc="white", ec="#E5E7EB", lw=0.5, alpha=0.92),
                  arrowprops=dict(arrowstyle="->", color="#6B7280", lw=0.75))

    save_fig(fig, "Figure_1")


# ==============================================================================
# FIGURE 2: HYDRAULIC DECAY, UNCENSORED + DE-PULSED NLS BETA & 148 BACKWASHES
# ==============================================================================
def plot_figure_2(plc, cyc, bw):
    t4 = pd.read_csv(os.path.join(TBL_DIR, "Table_4_ClosedLoop_LowCarbon_Optimization.csv"))
    s1c = pd.read_csv(os.path.join(TBL_DIR, "Table_S1c_NLS_DePulsing_and_Viscosity_Audit.csv"))
    pac_on = t4[(t4.RegimeGroup == "PAC") & (t4.Strategy.str.startswith("Online NSGA"))].iloc[0]["Strategy"]
    pac_dr = t4[(t4.RegimeGroup == "PAC") & (t4.Strategy.str.startswith("Discrete Rule"))].iloc[0]["Strategy"]
    import re
    th_on = float(re.search(r"<=([0-9.]+)", pac_on).group(1))
    th_dr = float(re.search(r"<=([0-9.]+)", pac_dr).group(1))

    fig, axes = plt.subplots(2, 2, figsize=(8.1, 6.6))
    plt.subplots_adjust(hspace=0.46, wspace=0.37)

    # --- Panel a: ALL 158 long cycles (>=110 min) ---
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
    ax.axhline(th_on, color="#6B7280", ls="--", lw=0.9)
    ax.text(108, th_on + 0.02, rf"PACl OOF $\theta_{{L_p}}$={th_on:.2f} (Disc. {th_dr:.2f})", ha="right", va="bottom",
            fontsize=5.65, color="#374151", bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.84))
    ax.annotate("Periodic 3–4 min flood-season\nheader/pump cycling (110–140 kPa)", xy=(18, 0.78), xytext=(18, 0.18),
                fontsize=5.5, color="#1F2937",
                bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#D1D5DB", lw=0.5, alpha=0.92),
                arrowprops=dict(arrowstyle="->", color="#4B5563", lw=0.8))
    ax.set_xlabel("Filtration Time within Cycle (min)")
    ax.set_ylabel(r"Normalized $L_p(t)/L_{p,0}$ ($L_{p,0}$: 3–7 min med.)")
    ax.set_xlim(0, 110); ax.set_ylim(0.12, 1.38)
    ax.legend(loc="upper right", fontsize=6.0)
    ax.set_title(r"Intra-Cycle Decay (All 158 Cycles $\geq$110 min)", pad=8)

    # --- Panel b: UNCENSORED FULL-CYCLE NATIVE NLS BETA + 5-min DE-PULSED R^2 ---
    ax = axes[0, 1]
    add_panel_label(ax, "b", x=-0.16, y=1.08)
    rng = np.random.default_rng(42)
    data_b, kv_meds, r2_meds, r2_dep_meds, tmp_rats = [], [], [], [], []
    for p in PROC_ORDER:
        sub_all = cyc[cyc.proc == p]
        data_b.append(sub_all["nls_beta"].dropna().values)
        kv_meds.append(sub_all["kv_fouling_rate"].median())
        r2_meds.append(sub_all["nls_r2"].median())
        r2_dep_meds.append(sub_all["nls_r2_sm5"].median())
        tmp_rats.append(sub_all["tmp_ratio"].median())

    bp = ax.boxplot(data_b, positions=[0, 1, 2], widths=0.38, whis=(5, 95),
                    showfliers=False, patch_artist=True,
                    medianprops=dict(color="#111827", lw=2.0),
                    whiskerprops=dict(color="#4B5563", lw=0.9),
                    capprops=dict(color="#4B5563", lw=0.9))
    for i, patch in enumerate(bp["boxes"]):
        patch.set_facecolor(PAL[PROC_ORDER[i]]); patch.set_alpha(0.28); patch.set_edgecolor(PAL[PROC_ORDER[i]]); patch.set_linewidth(1.0)
    y_lbl_pos = [2.56, 2.15, 1.50]
    for i, vals in enumerate(data_b):
        jit = rng.normal(0, 0.055, size=len(vals))
        xs_sc = np.full(len(vals), i) + jit
        ax.scatter(xs_sc, vals, s=11, color=PAL[PROC_ORDER[i]], alpha=0.62, edgecolors="none", zorder=3)
        if i == 1:
            idx_max = int(np.argmax(vals))
            ax.annotate("seg 297 (3.80)", xy=(xs_sc[idx_max], vals[idx_max]), xytext=(1.32, 3.74),
                        ha="left", va="center", fontsize=5.0, color=PAL["PAC+sPAC"], fontweight="bold", zorder=6,
                        bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.90),
                        arrowprops=dict(arrowstyle="->", color=PAL["PAC+sPAC"], lw=0.75))
        med = np.median(vals)
        ax.text(i, y_lbl_pos[i], rf"$\beta$={med:.3f}" + f"\n(n={len(vals)})", ha="center", va="bottom",
                fontsize=5.75, fontweight="bold", color="#111827", zorder=6,
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="#E5E7EB", lw=0.4, alpha=0.94))
        ax.text(i, -0.58, f"$k_v$={kv_meds[i]:.3f} | {tmp_rats[i]:.1f}$\\times$TMP\n$R^2$={r2_meds[i]:.2f}$\\rightarrow${r2_dep_meds[i]:.2f} (5m)",
                ha="center", va="bottom", fontsize=5.15, color="#374151", zorder=6,
                bbox=dict(boxstyle="round,pad=0.12", fc="#F9FAFB", ec="#E5E7EB", lw=0.5))

    ax.axhline(1.0, color="#374151", ls="--", lw=0.95, zorder=2)
    ax.text(2.49, 1.09, r"Linear ($\beta$=1.0)", ha="right", va="bottom", fontsize=5.5, color="#374151", zorder=6,
            bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.92))
    ax.text(-0.46, 4.28, r"Uncensored (0.05–3.80; 5m de-pulsed $R^2$)", ha="left", va="top", fontsize=5.25, color="#1F5A96", style="italic", zorder=6)
    ax.text(2.47, 3.22, r"$k_v$: $10^{12}$ m$^{-1}$ (L m$^{-2}$)$^{-1}$", ha="right", va="top", fontsize=5.1, color="#374151", zorder=6,
            bbox=dict(boxstyle="round,pad=0.10", fc="#F9FAFB", ec="#E5E7EB", lw=0.45))
    ax.set_xticks([0, 1, 2]); ax.set_xticklabels(PROC_SHORT)
    ax.set_ylabel(r"Full-Cycle Native NLS $\beta$ (All n=168, Unclipped)")
    ax.set_ylim(-0.68, 4.38); ax.set_xlim(-0.52, 2.54)
    ax.set_title(r"Uncensored NLS $\Delta R_t = \alpha v^\beta$ & 5-min De-Pulsed $R^2$", pad=8)

    # --- Panel c: Non-zero Reverse-TMP vs Stripping (n=121 detected pulses) ---
    ax = axes[1, 0]
    add_panel_label(ax, "c", x=-0.16, y=1.08)
    bw_nz = bw[bw["bw_neg_tmp_peak_kPa"] > 0].copy()
    for p in PROC_ORDER:
        sub = bw_nz[bw_nz.proc == p]
        ax.scatter(sub["bw_neg_tmp_peak_kPa"], 100.0 * sub["Res_drop_frac"],
                   s=21, alpha=0.75, color=PAL[p], edgecolors="white", lw=0.4, label=f"{PROC_LABELS[p]} (n={len(sub)})")
    ax.annotate("Late-Autumn O$_3$\nHardened (14–21%)", xy=(180, 18), xytext=(228, 38),
                fontsize=5.85, color=PAL["O3"], fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.90),
                arrowprops=dict(arrowstyle="->", color=PAL["O3"], lw=0.95))
    ax.annotate("High Reverse-TMP\nRelease (365–440 kPa)", xy=(380, 81), xytext=(298, 92),
                fontsize=5.9, color=PAL["PAC+sPAC"], fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.88),
                arrowprops=dict(arrowstyle="->", color=PAL["PAC+sPAC"], lw=0.95))
    ax.text(0.025, 0.965, f"n={len(bw_nz)}/148 detected\n(27 missed 0-kPa excl.)",
            transform=ax.transAxes, va="top", ha="left", fontsize=5.75, color="#4B5563",
            bbox=dict(boxstyle="round,pad=0.18", fc="#F9FAFB", ec="#D1D5DB", lw=0.6))
    ax.set_xlabel("1-min Sampled Reverse-TMP (kPa)")
    ax.set_ylabel("Resistance Stripping Fraction (%)")
    ax.set_xlim(95, 475); ax.set_ylim(0, 108)
    ax.legend(loc="lower right", fontsize=5.65, bbox_to_anchor=(0.99, 0.02),
              frameon=True, facecolor="white", edgecolor="#E5E7EB", framealpha=0.95)
    ax.set_title("1-min Sampled Reverse-TMP vs Resistance Release", pad=8)

    # --- Panel d: State-space continuity across all 148 backwashes (ZERO circular 7.05x ROC!) ---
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
    rect = patches.Rectangle((12.6, 12.6), 22.8, 22.8, linewidth=1.0, edgecolor=PAL["O3"], facecolor=PAL["O3"], alpha=0.08, ls=":")
    ax.add_patch(rect)
    ax.text(21.0, 11.4, "Observed Hardened Episode\n(Oct 18–21, 8.3–12.3$\\times$ $R_{\\mathrm{base,ref}}$)",
            ha="center", va="top", fontsize=5.2, color=PAL["O3"], fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.13", fc="white", ec="none", alpha=0.90))
    ax.annotate("Post-overload flush\n(seg 301$\\rightarrow$303)", xy=(33.6, 8.8), xytext=(13.5, 4.6),
                fontsize=5.35, color=PAL["PAC+sPAC"],
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.86),
                arrowprops=dict(arrowstyle="->", color=PAL["PAC+sPAC"], lw=0.8))
    ax.annotate("Transient jumps\n(seg 198$\\rightarrow$200$\\rightarrow$202)", xy=(1.66, 11.64), xytext=(5.5, 17.8),
                fontsize=5.05, color="#1F5A96",
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.90),
                arrowprops=dict(arrowstyle="->", color="#1F5A96", lw=0.80))
    format_clean_log(ax, axis="both", ticks=(2, 5, 10, 20, 30))
    ax.set_xlim(lims); ax.set_ylim(lims)
    ax.set_xlabel(r"Pre-Cycle Initial Resistance $R_{t1,\mathrm{init}}$ (10$^{12}$ m$^{-1}$)")
    ax.set_ylabel(r"Post-BW Initial Resistance $R_{t2,\mathrm{init}}$ (10$^{12}$ m$^{-1}$)")
    ax.legend(loc="upper left", fontsize=5.45, ncol=1)
    ax.set_title("State-Space Continuity Across 148 Backwashes", pad=8)

    save_fig(fig, "Figure_2")


# ==============================================================================
# SUPPLEMENTARY FIGURE S1: CLEAN RAW QUALITATIVE 3D-EEM CONTOURS ONLY (NO ILLEGAL B/C_IFE!)
# ==============================================================================
def plot_figure_s1():
    npz = np.load(os.path.join(DATA_DIR, "eem_bw_contours.npz"))
    ex, em = npz["ex"], npz["em"]
    ex_mask = (ex >= 220) & (ex <= 420)
    em_mask = (em >= 260) & (em <= 540)
    ex_s, em_s = ex[ex_mask], em[em_mask]

    fig = plt.figure(figsize=(8.0, 5.2))
    gs_top = GridSpec(2, 3, top=0.91, bottom=0.11, left=0.08, right=0.88, hspace=0.24, wspace=0.18)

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

    cbar_ax = fig.add_axes([0.90, 0.11, 0.017, 0.80])
    cb = fig.colorbar(cf, cax=cbar_ax)
    cb.set_label("Blank-Subtracted Raw Fluorescence (a.u., no IFE)", fontsize=7.2)
    cb.ax.tick_params(labelsize=6.6)
    fig.suptitle("Exploratory Unfiltered Single-Grab Backwash 3D-EEM Contours (n = 1/Protocol; Qualitative SI Context Only)",
                 fontsize=8.2, fontweight="bold", y=0.975, color="#1A2433")

    save_fig(fig, "Figure_S1")


if __name__ == "__main__":
    plc = pd.read_csv(os.path.join(DATA_DIR, "plc_25998_clean.csv"))
    cyc = pd.read_csv(os.path.join(DATA_DIR, "cycles_168_master.csv"))
    bw  = pd.read_csv(os.path.join(DATA_DIR, "backwash_148_master.csv"))

    plot_figure_1(plc, cyc)
    plot_figure_2(plc, cyc, bw)
    plot_figure_s1()
    print("v8 Figures 1, 2 & Clean SI Figure S1 COMPLETED cleanly.")
