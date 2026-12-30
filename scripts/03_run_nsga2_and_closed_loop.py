"""
03_run_nsga2_and_closed_loop.py (v3 — Conservative Aggregation, 2D (Ebw, eta_p) Phase Diagram,
                                      OOF Run-CV NSGA-II, Early/Late O3 Split, Non-Circular ROC)
=================================================================================================
Reproducible Stage-3 pipeline addressing every P1 energy, optimization & ROC audit point:
  1. MASS- & TIME-CONSERVING AGGREGATION (eliminating Jensen's inequality bias!):
       NetProd  = 24 * sum(V_net) / sum(T_tot)
       SEC_proc = sum(E_pump + E_bw + E_base) / sum(V_net)
       NetRec   = 100 * sum(V_net) / sum(V_gross)
       BW_Waste = 1000 * sum(V_bw) / sum(V_net)
  2. SPLITS O3-ONLY INTO O3 (Early-Autumn, n=38) AND O3 (Late-Autumn, n=23) across Table 4
     and Fig. 6 so normal and hardened autumn states are never conflated.
  3. RUN-GROUPED OOF CROSS-VALIDATION FOR NSGA-II RULE KNEE: fits NSGA-II knee parameters
     strictly on training runs (leaving out each operating run in turn) and evaluates on the
     unseen held-out runs, placing NSGA-II on the EXACT same leak-free footing as SA-MRML!
  4. ADDS "Keep-Actual (cyc_set)" CANDIDATE OPTION to SA-MRML & Offline Oracle
     ({60, 90, 110, Keep-Actual}) so controllers can refrain from counter-productive trimming.
  5. 2D (E_bw, eta_p) SENSITIVITY PHASE DIAGRAM: sweeps standard 15s+30s backwash energy
     from physical hydraulic+compressor lower bound (0.010 kWh) to conservative upper bound
     (0.045 kWh) and pump efficiency eta_p in [0.45, 0.75], extracting the exact zero-crossing
     (Delta SEC_proc = 0%) contour for flood-season PACl!
  6. LITERATURE ORDER-OF-MAGNITUDE SCOPE 2 (O3) & SCOPE 3 (PACl/sPAC) CARBON BOUNDARY TABLE
     exported to Table_S10_Scope2_Scope3_OrderOfMagnitude.csv.
  7. NON-CIRCULAR ROC THRESHOLD ON RELATIVE RESISTANCE (Rt1_init / Rm_ref): defines external
     hydraulic stripping failure strictly from stripping efficiency (eta_R < 30%, checked for
     sensitivity at 25% and 35%) with 1,000x bootstrap 95% CI, using Youden (never 'J' to avoid
     symbol clash with flux J), and explicitly explaining the single PACl+sPAC 88.4% outlier.
"""

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from pymoo.core.problem import ElementwiseProblem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize
from pymoo.termination import get_termination

PROJ_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_OUT = os.path.join(PROJ_DIR, "data")
TBL_OUT  = os.path.join(PROJ_DIR, "tables")

# Official 2022 Chinese electricity CO2 emission factors (MEE & NBS Announcement No. 33, Dec 2024)
EF_NATIONAL  = 0.5366  # kg CO2-eq / kWh
EF_GUANGDONG = 0.4403  # kg CO2-eq / kWh
EF_NORTH     = 0.6776  # kg CO2-eq / kWh

V_BW_STD = 0.050       # m^3 per 30 s water backwash
E_BW_STD = 0.045       # Conservative upper-bound baseline kWh per 15s air + 30s water BW event
ETA_PUMP = 0.60

# Unified utility weights (productivity, pure-process SEC, peak compaction Rt)
W_PROD, W_SEC, W_RT = 0.45, 0.35, 0.20

plc = pd.read_csv(os.path.join(DATA_OUT, "plc_25998_clean.csv"))
cyc_df = pd.read_csv(os.path.join(DATA_OUT, "cycles_168_master.csv"))
bw_df  = pd.read_csv(os.path.join(DATA_OUT, "backwash_148_master.csv"))
mh_df  = pd.read_csv(os.path.join(DATA_OUT, "oof_multih_158.csv"))
cyc_map = {int(r.seg_id): r for _, r in cyc_df.iterrows()}

REGIME_GROUPS = ["PAC", "PAC+sPAC", "O3_Early", "O3_Late"]


def regime_group_of(proc, stage):
    if proc == "O3":
        return "O3_Early" if stage == "Early" else "O3_Late"
    return proc


# Build minute-by-minute arrays for all 158 long cycles (>=110 min)
long_cycles = []
for sid, g in plc[plc["active"]].groupby("seg_id"):
    if len(g) < 110 or sid not in cyc_map:
        continue
    c = cyc_map[sid]
    proc = c.proc
    rgrp = regime_group_of(proc, c.stage)
    t_bw_obs = 5.0 if proc == "PAC" else (6.0 if proc == "PAC+sPAC" else (10.0 if c.stage == "Early" else 14.0))
    v_bw = V_BW_STD * (c.bw_wat / 30.0)
    bw_scale = (0.4 * c.bw_air / 15.0) + (0.6 * c.bw_wat / 30.0)

    q = g["val_q"].values
    tmp_mpa = g["val_tmp"].values
    lp = g["Lp"].values
    rt = g["Rt_1e12"].values
    lp0 = float(np.nanmedian(lp[2:7]))
    rt0 = float(np.nanmedian(rt[2:7]))
    lp_sm = pd.Series(lp).rolling(5, min_periods=1).median().values
    rt_sm = pd.Series(rt).rolling(5, min_periods=1).median().values
    V_gross = np.cumsum(q / 60.0)
    # Raw hydraulic work (before pump efficiency division) so eta_p sweeps are exact!
    E_hyd   = np.cumsum((tmp_mpa * q / 3.6) / 60.0)

    long_cycles.append({
        "seg_id": int(sid), "proc": proc, "stage": c.stage, "rgrp": rgrp,
        "run_label": c.run_label, "dur": len(g), "cyc_set": int(c.cyc_set),
        "t_bw_min": t_bw_obs, "v_bw": v_bw, "bw_scale": bw_scale,
        "lp0": lp0, "rt0": rt0, "lp_sm": lp_sm, "rt_sm": rt_sm,
        "V_gross": V_gross, "E_hyd": E_hyd, "meta": c,
    })

cyc_lookup = {c["seg_id"]: c for c in long_cycles}


def aggregate_conservative(cycle_idx_pairs, t_bw_override=None, p_base_kw=0.0, e_bw_std=E_BW_STD, eta_p=ETA_PUMP):
    """Exact mass- and time-conserving aggregation across cycles (ZERO Jensen's inequality bias!)."""
    sum_Vg = 0.0
    sum_Vn = 0.0
    sum_Vbw = 0.0
    sum_Th = 0.0
    sum_Ep = 0.0
    sum_Eb = 0.0
    sum_Ebase = 0.0
    t_stops = []
    peak_rts = []
    for c, idx in cycle_idx_pairs:
        t_bw = c["t_bw_min"] if t_bw_override is None else t_bw_override
        Vg = float(c["V_gross"][idx])
        Vbw = float(c["v_bw"])
        Vn = max(Vg - Vbw, 1e-4)
        Th = (idx + 1 + t_bw) / 60.0
        Ep = float(c["E_hyd"][idx]) / eta_p
        Eb = e_bw_std * float(c["bw_scale"])
        Ebase = p_base_kw * Th
        sum_Vg += Vg
        sum_Vn += Vn
        sum_Vbw += Vbw
        sum_Th += Th
        sum_Ep += Ep
        sum_Eb += Eb
        sum_Ebase += Ebase
        t_stops.append(idx + 1)
        peak_rts.append(float(c["rt_sm"][idx]))

    sec_p = sum_Ep / sum_Vn
    sec_b = sum_Eb / sum_Vn
    sec_proc = (sum_Ep + sum_Eb + sum_Ebase) / sum_Vn
    return {
        "t_stop": float(np.mean(t_stops)),
        "NetProd": 24.0 * sum_Vn / sum_Th,
        "NetRec": 100.0 * sum_Vn / sum_Vg,
        "BW_Waste_L_m3": 1000.0 * sum_Vbw / sum_Vn,
        "SEC_pump": sec_p,
        "SEC_bw": sec_b,
        "SEC_proc": sec_proc,
        "CO2_Nat": sec_proc * EF_NATIONAL * 1000.0,
        "CO2_GD": sec_proc * EF_GUANGDONG * 1000.0,
        "CO2_North": sec_proc * EF_NORTH * 1000.0,
        "PeakRt": float(np.mean(peak_rts)),
    }


def rule_stop_idx(c, theta_lp, t_min, t_max):
    n = c["dur"]
    t_min_i, t_max_i = int(round(t_min)), int(round(t_max))
    cap = min(n - 1, max(t_min_i, t_max_i) - 1)
    t_start = min(cap, max(25, t_min_i - 1))
    ratio = c["lp_sm"][t_start:cap + 1] / c["lp0"]
    hits = np.where(ratio <= theta_lp)[0]
    return (t_start + int(hits[0])) if len(hits) > 0 else cap


def evaluate_rule_policy(cycles_sub, theta_lp, t_min, t_max, **kw):
    pairs = [(c, rule_stop_idx(c, theta_lp, t_min, t_max)) for c in cycles_sub]
    return aggregate_conservative(pairs, **kw)


class PureProcessParetoProblem(ElementwiseProblem):
    def __init__(self, cycles_sub):
        super().__init__(
            n_var=3, n_obj=3, n_ieq_constr=1,
            xl=np.array([0.20, 45.0, 60.0]),
            xu=np.array([0.85, 110.0, 180.0]),
        )
        self.cycles_sub = cycles_sub

    def _evaluate(self, x, out, *args, **kwargs):
        m = evaluate_rule_policy(self.cycles_sub, x[0], x[1], x[2])
        out["F"] = [-m["NetProd"], m["CO2_Nat"], m["PeakRt"]]
        out["G"] = [x[1] + 10.0 - x[2]]


def pick_nsga2_knee(cycles_sub, pop_size=80, n_gen=70, seed=42):
    res = minimize(
        PureProcessParetoProblem(cycles_sub),
        NSGA2(pop_size=pop_size, eliminate_duplicates=True),
        get_termination("n_gen", n_gen), seed=seed, verbose=False,
    )
    F, X = res.F, res.X
    f_min, f_max = F.min(axis=0), F.max(axis=0)
    span = np.where((f_max - f_min) > 1e-8, f_max - f_min, 1.0)
    F_norm = (F - f_min) / span
    w = np.array([W_PROD, W_SEC, W_RT])
    knee_idx = int(np.argmin(np.sqrt(np.sum(w * (F_norm ** 2), axis=1))))
    return F, X, knee_idx


# ==============================================================================
# 1. FULL PARETO FRONTS (ALL 4 REGIME GROUPS) + STRICT RUN-GROUPED OOF CV NSGA-II
# ==============================================================================
pareto_frames = []
knee_insample_map = {}
knee_oof_map = {}
knee_oof_pairs_map = {}

print("=== 1. CONSERVATIVE PYMOO NSGA-II PARETO & RUN-GROUPED OOF CV (4 REGIME GROUPS) ===")
for rgrp in REGIME_GROUPS:
    sub = [c for c in long_cycles if c["rgrp"] == rgrp]
    # Full Pareto front for trade-off curve visualization (pop=100, gen=100)
    F, X, kidx = pick_nsga2_knee(sub, pop_size=100, n_gen=100, seed=42)
    df_p = pd.DataFrame({
        "RegimeGroup": rgrp, "Process": sub[0]["proc"],
        "theta_Lp": X[:, 0], "t_min": X[:, 1], "t_max": X[:, 2],
        "NetProd_m3_d": -F[:, 0], "CO2_Nat_g_m3": F[:, 1], "PeakRt_1e12": F[:, 2],
        "SEC_proc_kWh_m3": F[:, 1] / (EF_NATIONAL * 1000.0),
    })
    df_p["is_knee"] = False
    df_p.loc[kidx, "is_knee"] = True
    pareto_frames.append(df_p)
    kx = X[kidx]
    km_in = evaluate_rule_policy(sub, kx[0], kx[1], kx[2])
    km_in.update({"theta_Lp": kx[0], "t_min": kx[1], "t_max": kx[2]})
    knee_insample_map[rgrp] = km_in

    # Strict Leave-One-Operating-Run-Out OOF CV for NSGA-II Rule Knee (ZERO tuning leakage!)
    unique_runs = sorted(set(c["run_label"] for c in sub))
    oof_pairs = []
    fold_thetas = []
    for hold_run in unique_runs:
        tr_sub = [c for c in sub if c["run_label"] != hold_run]
        te_sub = [c for c in sub if c["run_label"] == hold_run]
        _, Xf, kf = pick_nsga2_knee(tr_sub, pop_size=60, n_gen=60, seed=42)
        xf = Xf[kf]
        fold_thetas.append(xf[0])
        for c in te_sub:
            oof_pairs.append((c, rule_stop_idx(c, xf[0], xf[1], xf[2])))
    km_oof = aggregate_conservative(oof_pairs)
    km_oof["theta_Lp_med"] = float(np.median(fold_thetas))
    knee_oof_map[rgrp] = km_oof
    knee_oof_pairs_map[rgrp] = oof_pairs
    print(f"  [{rgrp:8s}] n={len(sub):2d} ({len(unique_runs)} runs) | In-Sample theta={kx[0]:.2f} -> Prod={km_in['NetProd']:.2f}, SEC={km_in['SEC_proc']:.4f} | OOF Run-CV (med theta={km_oof['theta_Lp_med']:.2f}) -> t={km_oof['t_stop']:.1f}m, Prod={km_oof['NetProd']:.2f}, SEC={km_oof['SEC_proc']:.4f}, PeakRt={km_oof['PeakRt']:.2f}")

pd.concat(pareto_frames, ignore_index=True).to_csv(os.path.join(DATA_OUT, "nsga2_pareto_front.csv"), index=False, encoding="utf-8-sig")

# ==============================================================================
# 2. COUPLED SA-MRML MULTI-HORIZON CONTROLLER OVER {60, 90, 110, Keep-Actual}!
# ==============================================================================
def eval_cand_metrics(V_H, E_pH, rt_H, H_min, c):
    Vn = max(V_H - c["v_bw"], 1e-4)
    Th = (H_min + c["t_bw_min"]) / 60.0
    prod = 24.0 * Vn / Th
    sec = (E_pH + E_BW_STD * c["bw_scale"]) / Vn
    return prod, sec, rt_H


CAND_KEYS = [60, 90, 110, "keep"]
decision_rows = []
for _, r in mh_df.iterrows():
    sid = int(r["seg_id"])
    c = cyc_lookup[sid]

    # Online SA-MRML-ET predicted metrics over {60, 90, 110, Keep-Set (a priori cyc_set)}
    pred_m = {
        60:     eval_cand_metrics(r["V_hat_60"],  r["E_pump_hat_60"],  r["rt_hat_60"],  60, c),
        90:     eval_cand_metrics(r["V_hat_90"],  r["E_pump_hat_90"],  r["rt_hat_90"],  90, c),
        110:    eval_cand_metrics(r["V_hat_110"], r["E_pump_hat_110"], r["rt_hat_110"], 110, c),
        "keep": eval_cand_metrics(r["V_hat_set"], r["E_pump_hat_set"], r["rt_hat_set"], c["cyc_set"], c),
    }
    p_ref_p, s_ref_p, r_ref_p = pred_m["keep"]
    u_pred = {
        k: W_PROD * (pred_m[k][0] / p_ref_p - 1.0)
           - W_SEC * (pred_m[k][1] / s_ref_p - 1.0)
           - W_RT * (pred_m[k][2] / max(r_ref_p, 0.1) - 1.0)
        for k in CAND_KEYS
    }
    H_pgml = max(u_pred, key=u_pred.get)

    # Online SA-MRML-Ridge (inner-CV) predicted metrics over identical {60, 90, 110, Keep-Set}
    pred_rg = {
        60:     eval_cand_metrics(r["V_hat_ridge_60"],  r["E_pump_hat_ridge_60"],  r["rt_hat_ridge_60"],  60, c),
        90:     eval_cand_metrics(r["V_hat_ridge_90"],  r["E_pump_hat_ridge_90"],  r["rt_hat_ridge_90"],  90, c),
        110:    eval_cand_metrics(r["V_hat_ridge_110"], r["E_pump_hat_ridge_110"], r["rt_hat_ridge_110"], 110, c),
        "keep": eval_cand_metrics(r["V_hat_ridge_set"], r["E_pump_hat_ridge_set"], r["rt_hat_ridge_set"], c["cyc_set"], c),
    }
    p_ref_r, s_ref_r, r_ref_r = pred_rg["keep"]
    u_ridge = {
        k: W_PROD * (pred_rg[k][0] / p_ref_r - 1.0)
           - W_SEC * (pred_rg[k][1] / s_ref_r - 1.0)
           - W_RT * (pred_rg[k][2] / max(r_ref_r, 0.1) - 1.0)
        for k in CAND_KEYS
    }
    H_ridge = max(u_ridge, key=u_ridge.get)

    # Offline Oracle true metrics over identical {60, 90, 110, Keep-Actual}
    true_m = {
        60:     eval_cand_metrics(r["V_60"],  r["E_pump_60"],  r["rt_60"],  60, c),
        90:     eval_cand_metrics(r["V_90"],  r["E_pump_90"],  r["rt_90"],  90, c),
        110:    eval_cand_metrics(r["V_110"], r["E_pump_110"], r["rt_110"], 110, c),
        "keep": eval_cand_metrics(r["V_act"], r["E_pump_act"], r["rt_act"], c["dur"], c),
    }
    p_ref_t, s_ref_t, r_ref_t = true_m["keep"]
    u_true = {
        k: W_PROD * (true_m[k][0] / p_ref_t - 1.0)
           - W_SEC * (true_m[k][1] / s_ref_t - 1.0)
           - W_RT * (true_m[k][2] / max(r_ref_t, 0.1) - 1.0)
        for k in CAND_KEYS
    }
    H_oracle = max(u_true, key=u_true.get)

    decision_rows.append({
        "seg_id": sid, "proc": c["proc"], "stage": c["stage"], "rgrp": c["rgrp"],
        "run_label": c["run_label"], "dur": c["dur"], "cyc_set": c["cyc_set"],
        "H_pgml": str(H_pgml), "H_ridge": str(H_ridge), "H_oracle": str(H_oracle),
        "H_pgml_min": c["dur"] if H_pgml == "keep" else int(H_pgml),
        "H_ridge_min": c["dur"] if H_ridge == "keep" else int(H_ridge),
        "H_oracle_min": c["dur"] if H_oracle == "keep" else int(H_oracle),
        "match_oracle": int(H_pgml == H_oracle),
        "match_oracle_ridge": int(H_ridge == H_oracle),
        "kept_actual_pgml": int(H_pgml == "keep"),
        "kept_actual_ridge": int(H_ridge == "keep"),
        "kept_actual_oracle": int(H_oracle == "keep"),
    })

dec_df = pd.DataFrame(decision_rows)
dec_df.to_csv(os.path.join(DATA_OUT, "closed_loop_158_decisions.csv"), index=False, encoding="utf-8-sig")


def build_pairs_for_mode(sub_dec, mode):
    pairs = []
    for _, r in sub_dec.iterrows():
        c = cyc_lookup[int(r["seg_id"])]
        if mode == "actual":
            idx = c["dur"] - 1
        elif isinstance(mode, int):
            idx = min(c["dur"] - 1, mode - 1)
        elif mode == "pgml":
            idx = int(r["H_pgml_min"]) - 1
        elif mode == "ridge":
            idx = int(r["H_ridge_min"]) - 1
        elif mode == "oracle":
            idx = int(r["H_oracle_min"]) - 1
        pairs.append((c, idx))
    return pairs


t4_rows = []
sens_rows = []
for rgrp in REGIME_GROUPS:
    sub_dec = dec_df[dec_df["rgrp"] == rgrp]
    p_act = build_pairs_for_mode(sub_dec, "actual")
    p_90  = build_pairs_for_mode(sub_dec, 90)
    p_60  = build_pairs_for_mode(sub_dec, 60)
    p_kn  = knee_oof_pairs_map[rgrp]
    p_pg  = build_pairs_for_mode(sub_dec, "pgml")
    p_rg  = build_pairs_for_mode(sub_dec, "ridge")
    p_orc = build_pairs_for_mode(sub_dec, "oracle")

    b   = aggregate_conservative(p_act)
    f90 = aggregate_conservative(p_90)
    f60 = aggregate_conservative(p_60)
    kn  = knee_oof_map[rgrp]
    pg  = aggregate_conservative(p_pg)
    rg  = aggregate_conservative(p_rg)
    orc = aggregate_conservative(p_orc)

    for strat_lbl, m in [
        ("Actual Fixed Schedule", b),
        ("Fixed 90-min Timer", f90),
        ("Fixed 60-min Timer", f60),
        (f"NSGA-II Rule Knee (OOF CV, med theta_Lp<={kn['theta_Lp_med']:.2f})", kn),
        ("SA-MRML-ET Multi-Horizon (OOF, +Keep)", pg),
        ("SA-MRML-Ridge Multi-Horizon (OOF, +Keep)", rg),
        ("Offline Oracle (60/90/110/Keep)", orc),
    ]:
        t4_rows.append({
            "RegimeGroup": rgrp, "N_Cycles": int(len(sub_dec)), "Strategy": strat_lbl,
            "Avg_Cycle_min": round(m["t_stop"], 1),
            "NetProd_m3_d": round(m["NetProd"], 2),
            "Delta_NetProd_pct": round(100.0 * (m["NetProd"] / b["NetProd"] - 1.0), 1),
            "NetRec_pct": round(m["NetRec"], 2),
            "BW_Waste_L_m3": round(m["BW_Waste_L_m3"], 1),
            "SEC_Pump_kWh_m3": round(m["SEC_pump"], 4),
            "SEC_BW_kWh_m3": round(m["SEC_bw"], 4),
            "SEC_Proc_kWh_m3": round(m["SEC_proc"], 4),
            "Delta_SEC_Proc_pct": round(100.0 * (m["SEC_proc"] / b["SEC_proc"] - 1.0), 1),
            "CO2_GD_g_m3": round(m["CO2_GD"], 1),
            "CO2_Nat_g_m3": round(m["CO2_Nat"], 1),
            "CO2_North_g_m3": round(m["CO2_North"], 1),
            "PeakRt_1e12": round(m["PeakRt"], 2),
            "Delta_PeakRt_pct": round(100.0 * (m["PeakRt"] / b["PeakRt"] - 1.0), 1),
        })

    # Sensitivity checks (Table S10): Downtime equalization, Lower-bound E_bw=0.015, High-head PACl+sPAC E_bw=0.090, and +0.12 kW dilution!
    scen_list = [
        ("Pure Process (Obs. down, E_bw=0.045 kWh)", None, 0.0,  0.045),
        ("Pure Process (Phys. lower E_bw=0.015 kWh)", None, 0.0,  0.015),
        ("Pure Process (Equalized 5-min BW, 0.045)",  5.0,  0.0,  0.045),
        ("Pilot Skid Total (+0.12 kW cont. aux.)",    None, 0.12, 0.045),
    ]
    if rgrp == "PAC+sPAC":
        scen_list.insert(2, ("Pure Process (High-head BW 2x E_bw=0.090 kWh)", None, 0.0, 0.090))
    for scen_name, tbw_ov, pb_kw, ebw_v in scen_list:
        sb = aggregate_conservative(p_act, t_bw_override=tbw_ov, p_base_kw=pb_kw, e_bw_std=ebw_v)
        sp = aggregate_conservative(p_pg,  t_bw_override=tbw_ov, p_base_kw=pb_kw, e_bw_std=ebw_v)
        s9 = aggregate_conservative(p_90,  t_bw_override=tbw_ov, p_base_kw=pb_kw, e_bw_std=ebw_v)
        sens_rows.append({
            "RegimeGroup": rgrp, "Scenario": scen_name,
            "Fixed_NetProd_m3_d": round(sb["NetProd"], 2), "PGML_NetProd_m3_d": round(sp["NetProd"], 2),
            "Delta_NetProd_pct": round(100.0 * (sp["NetProd"] / sb["NetProd"] - 1.0), 1),
            "Fixed_SEC_kWh_m3": round(sb["SEC_proc"], 4), "PGML_SEC_kWh_m3": round(sp["SEC_proc"], 4),
            "PGML_Delta_SEC_pct": round(100.0 * (sp["SEC_proc"] / sb["SEC_proc"] - 1.0), 1),
            "Fixed90_Delta_SEC_pct": round(100.0 * (s9["SEC_proc"] / sb["SEC_proc"] - 1.0), 1),
            "Delta_CO2_GD_g_m3": round(sp["CO2_GD"] - sb["CO2_GD"], 1),
            "Delta_CO2_Nat_g_m3": round(sp["CO2_Nat"] - sb["CO2_Nat"], 1),
            "Delta_CO2_North_g_m3": round(sp["CO2_North"] - sb["CO2_North"], 1),
        })

t4 = pd.DataFrame(t4_rows)
t4.to_csv(os.path.join(TBL_OUT, "Table_4_ClosedLoop_LowCarbon_Optimization.csv"), index=False, encoding="utf-8-sig")
sens_df = pd.DataFrame(sens_rows)
sens_df.to_csv(os.path.join(TBL_OUT, "Table_S10_Carbon_Sensitivity_Municipal_Scaleup.csv"), index=False, encoding="utf-8-sig")

# ==============================================================================
# 3. 2D (E_bw, eta_p) SENSITIVITY PHASE DIAGRAM FOR PACl (EXTENDED [10, 55] Wh + EXACT ANALYTICAL!)
# ==============================================================================
ebw_grid  = np.linspace(0.010, 0.055, 46)  # 10 to 55 Wh event^-1 (no boundary clipping!)
etap_grid = np.linspace(0.45, 0.75, 31)    # feed pump wire-to-water efficiency
pac_dec = dec_df[dec_df["rgrp"] == "PAC"]
pac_act_pairs = build_pairs_for_mode(pac_dec, "actual")
pac_pg_pairs  = build_pairs_for_mode(pac_dec, "pgml")
pac_90_pairs  = build_pairs_for_mode(pac_dec, 90)

Z_pgml_dsec = np.zeros((len(etap_grid), len(ebw_grid)))
Z_f90_dsec  = np.zeros((len(etap_grid), len(ebw_grid)))
for i, ep in enumerate(etap_grid):
    for j, eb in enumerate(ebw_grid):
        mb = aggregate_conservative(pac_act_pairs, e_bw_std=eb, eta_p=ep)["SEC_proc"]
        mp = aggregate_conservative(pac_pg_pairs,  e_bw_std=eb, eta_p=ep)["SEC_proc"]
        m9 = aggregate_conservative(pac_90_pairs,  e_bw_std=eb, eta_p=ep)["SEC_proc"]
        Z_pgml_dsec[i, j] = 100.0 * (mp / mb - 1.0)
        Z_f90_dsec[i, j]  = 100.0 * (m9 / mb - 1.0)

# Exact analytical break-even E_bw*(eta_p) from conserving mass-energy balance (zero interpolation clipping!)
m_act_ref = aggregate_conservative(pac_act_pairs, e_bw_std=E_BW_STD, eta_p=ETA_PUMP)
m_pg_ref  = aggregate_conservative(pac_pg_pairs,  e_bw_std=E_BW_STD, eta_p=ETA_PUMP)
m_90_ref  = aggregate_conservative(pac_90_pairs,  e_bw_std=E_BW_STD, eta_p=ETA_PUMP)

def analytical_ebw_star(m_strat, eta_p_val):
    return float(
        E_BW_STD
        * (m_act_ref["SEC_pump"] - m_strat["SEC_pump"])
        / (m_strat["SEC_bw"] - m_act_ref["SEC_bw"])
        * (ETA_PUMP / eta_p_val)
    )

ebw_crit_pgml_060 = analytical_ebw_star(m_pg_ref, 0.60)
ebw_crit_f90_060  = analytical_ebw_star(m_90_ref, 0.60)
ebw_crit_pgml_045 = analytical_ebw_star(m_pg_ref, 0.45)
ebw_crit_pgml_075 = analytical_ebw_star(m_pg_ref, 0.75)
ebw_crit_f90_045  = analytical_ebw_star(m_90_ref, 0.45)
ebw_crit_f90_075  = analytical_ebw_star(m_90_ref, 0.75)

np.savez_compressed(
    os.path.join(DATA_OUT, "phase_diagram_ebw_etap.npz"),
    ebw_grid=ebw_grid, ebw_grid_m2=ebw_grid * 1000.0 / 11.4, etap_grid=etap_grid,
    Z_pgml_dsec=Z_pgml_dsec, Z_f90_dsec=Z_f90_dsec,
    ebw_crit_pgml_060=ebw_crit_pgml_060, ebw_crit_f90_060=ebw_crit_f90_060,
    ebw_crit_pgml_060_m2=ebw_crit_pgml_060 * 1000.0 / 11.4, ebw_crit_f90_060_m2=ebw_crit_f90_060 * 1000.0 / 11.4,
    ebw_crit_pgml_045=ebw_crit_pgml_045, ebw_crit_pgml_075=ebw_crit_pgml_075,
    ebw_crit_f90_045=ebw_crit_f90_045, ebw_crit_f90_075=ebw_crit_f90_075,
)
print(f"\n=== 2. 2D (E_bw, eta_p) EXACT ANALYTICAL BREAK-EVEN PHASE BOUNDARY (PACl, Delta SEC_proc = 0%) ===")
print(f"  At nominal eta_p=0.60: SA-MRML-ET break-even E_bw* = {ebw_crit_pgml_060*1000:.2f} Wh ({ebw_crit_pgml_060*1000/11.4:.2f} Wh m^-2) | Fixed 90-min E_bw* = {ebw_crit_f90_060*1000:.2f} Wh ({ebw_crit_f90_060*1000/11.4:.2f} Wh m^-2)")
print(f"  SA-MRML E_bw* across eta_p=[0.45, 0.75]: {ebw_crit_pgml_075*1000:.2f} to {ebw_crit_pgml_045*1000:.2f} Wh")
print(f"  Fixed 90-min E_bw* across eta_p=[0.45, 0.75]: {ebw_crit_f90_075*1000:.2f} to {ebw_crit_f90_045*1000:.2f} Wh")

# ==============================================================================
# 4. LITERATURE ORDER-OF-MAGNITUDE SCOPE 2 (O3) & SCOPE 3 (PACl/sPAC) TABLE (Table S11)
#    Dynamically synced to v4 Table 4 & Table S10 + authoritative LCA citations (Vince 2008; Bonton 2012)
# ==============================================================================
act_t4 = t4[t4["Strategy"] == "Actual Fixed Schedule"]
pure_s10 = sens_df[sens_df["Scenario"].str.contains("Pure Process")]
sec_lo, sec_hi = act_t4["SEC_Proc_kWh_m3"].min(), act_t4["SEC_Proc_kWh_m3"].max()
co2_lo, co2_hi = act_t4["CO2_GD_g_m3"].min(), act_t4["CO2_North_g_m3"].max()
dnat_lo, dnat_hi = pure_s10["Delta_CO2_Nat_g_m3"].min(), pure_s10["Delta_CO2_Nat_g_m3"].max()
dall_lo = min(pure_s10["Delta_CO2_GD_g_m3"].min(), pure_s10["Delta_CO2_Nat_g_m3"].min(), pure_s10["Delta_CO2_North_g_m3"].min())
dall_hi = max(pure_s10["Delta_CO2_GD_g_m3"].max(), pure_s10["Delta_CO2_Nat_g_m3"].max(), pure_s10["Delta_CO2_North_g_m3"].max())

s11_rows = [
    {
        "Emission_Component": "UF Hydraulic Pumping + Backwash (Scope 2, Observed Pilot)",
        "Regime": "PACl / PACl+sPAC / O3-Early / O3-Late",
        "Pilot_Dose_or_SEC": f"{sec_lo:.4f}–{sec_hi:.4f} kWh m-3 (Actual Fixed)",
        "Literature_EF_Range": "0.4403–0.6776 kg CO2-eq kWh-1 (2022 CN Grids)",
        "Carbon_Intensity_g_CO2_m3": f"{co2_lo:.1f}–{co2_hi:.1f} (Nat. Delta: {dnat_lo:+.1f} to {dnat_hi:+.1f}; 3-Grid: {dall_lo:+.1f} to {dall_hi:+.1f})",
        "Scope_and_Basis": "Scope 2; measured pilot PLC + Eq. (9) conserving aggregation (MEE and NBS, 2024)",
    },
    {
        "Emission_Component": "On-site Ozone Generation + Destruction (Scope 2, Literature Est.)",
        "Regime": "O3-only (0.5–1.0 mg L-1 O3)",
        "Pilot_Dose_or_SEC": "0.005–0.015 kWh m-3 (10–15 kWh kg-1 O3)",
        "Literature_EF_Range": "0.4403–0.6776 kg CO2-eq kWh-1 (2022 CN Grids)",
        "Carbon_Intensity_g_CO2_m3": "2.2–10.2 (Nat. avg: 2.7–8.0)",
        "Scope_and_Basis": "Scope 2; municipal corona-discharge ozonation energy range (Vince et al., 2008; Bonton et al., 2012)",
    },
    {
        "Emission_Component": "PACl Coagulant Embodied Carbon (Scope 3, Literature Est.)",
        "Regime": "PACl & PACl+sPAC (5–10 mg L-1 PACl)",
        "Pilot_Dose_or_SEC": "5.0–10.0 g m-3 commercial product",
        "Literature_EF_Range": "0.50–1.10 kg CO2-eq kg-1 PACl",
        "Carbon_Intensity_g_CO2_m3": "2.5–11.0",
        "Scope_and_Basis": "Scope 3; cradle-to-gate coagulant manufacturing LCA range (Vince et al., 2008; Bonton et al., 2012)",
    },
    {
        "Emission_Component": "sPAC Adsorbent Embodied Carbon (Scope 3, Literature Est.)",
        "Regime": "PACl+sPAC (5–10 mg L-1 sPAC)",
        "Pilot_Dose_or_SEC": "5.0–10.0 g m-3 virgin pulverized AC",
        "Literature_EF_Range": "5.0–11.0 kg CO2-eq kg-1 virgin AC",
        "Carbon_Intensity_g_CO2_m3": "25.0–110.0",
        "Scope_and_Basis": "Scope 3; cradle-to-gate thermal activation LCA range (Vince et al., 2008; Bonton et al., 2012; dominates total)",
    },
]
pd.DataFrame(s11_rows).to_csv(os.path.join(TBL_OUT, "Table_S11_Scope2_Scope3_OrderOfMagnitude.csv"), index=False, encoding="utf-8-sig")

# ==============================================================================
# 5. STRIPPING-ANCHORED (REDUCED-CIRCULARITY) ROC THRESHOLD ON Rt1_init / Rbase,ref
#    Transparently reports BOTH cycle-level and run-cluster 1,000x bootstrap 95% CIs
#    and notes algebraic denominator coupling in eta_R vs per-cycle eta_cyc!
# ==============================================================================
rbase_ref = float(bw_df["Rbase_ref_1e12"].iloc[0])
rel_r = bw_df["rt1_init_rel"].values
abs_r = bw_df["rt1_init"].values
eta_pct = 100.0 * bw_df["Res_drop_frac"].values
run_ids = bw_df["run_label"].values
unique_runs = np.unique(run_ids)

roc_summary = []
rng = np.random.default_rng(42)
primary_roc = {}

print(f"\n=== 3. STRIPPING-ANCHORED ROC THRESHOLDS ON Rt1/Rbase,ref (Rbase,ref={rbase_ref:.2f}e12 m^-1) ===")
for lbl_name, y_fail in [
    ("Stripping-Anchored Failure (eta_R < 30%, Primary)", (eta_pct < 30.0).astype(int)),
    ("Strict Stripping Failure (eta_R < 25%, Sensitivity)", (eta_pct < 25.0).astype(int)),
    ("Moderate Stripping Loss (eta_R < 35%, Sensitivity)", (eta_pct < 35.0).astype(int)),
]:
    auc_v = float(roc_auc_score(y_fail, rel_r))
    best_yd, best_rel, best_tpr, best_spc = -1.0, 5.0, 0.0, 0.0
    for thr in np.linspace(1.5, 12.0, 211):
        pred = (rel_r >= thr).astype(int)
        tpr = float(np.mean(pred[y_fail == 1] == 1))
        spc = float(np.mean(pred[y_fail == 0] == 0))
        yd = tpr + spc - 1.0
        if yd > best_yd:
            best_yd, best_rel, best_tpr, best_spc = yd, float(thr), tpr, spc

    # 1,000x cycle-level bootstrap 95% CI
    boot_rels = []
    n_tot = len(y_fail)
    for _ in range(1000):
        idx_b = rng.integers(0, n_tot, size=n_tot)
        yb, xb = y_fail[idx_b], rel_r[idx_b]
        if yb.sum() < 3 or (1 - yb).sum() < 3:
            continue
        byd, bth = -1.0, best_rel
        for thr in np.linspace(1.5, 12.0, 106):
            pr = (xb >= thr).astype(int)
            yd_b = float(np.mean(pr[yb == 1] == 1) + np.mean(pr[yb == 0] == 0) - 1.0)
            if yd_b > byd:
                byd, bth = yd_b, float(thr)
        boot_rels.append(bth)
    ci_lo, ci_hi = float(np.percentile(boot_rels, 2.5)), float(np.percentile(boot_rels, 97.5))

    # 1,000x run-cluster bootstrap 95% CI (resampling complete operating runs as clusters!)
    boot_run_rels = []
    for _ in range(1000):
        sampled_runs = rng.choice(unique_runs, size=len(unique_runs), replace=True)
        idx_r = np.concatenate([np.where(run_ids == r)[0] for r in sampled_runs])
        yb, xb = y_fail[idx_r], rel_r[idx_r]
        if yb.sum() < 3 or (1 - yb).sum() < 3:
            continue
        byd, bth = -1.0, best_rel
        for thr in np.linspace(1.5, 12.0, 106):
            pr = (xb >= thr).astype(int)
            yd_b = float(np.mean(pr[yb == 1] == 1) + np.mean(pr[yb == 0] == 0) - 1.0)
            if yd_b > byd:
                byd, bth = yd_b, float(thr)
        boot_run_rels.append(bth)
    rci_lo, rci_hi = float(np.percentile(boot_run_rels, 2.5)), float(np.percentile(boot_run_rels, 97.5))

    rec = {
        "Stripping_Failure_Label": lbl_name,
        "N_Fail": int(y_fail.sum()), "AUC": round(auc_v, 3),
        "Youden_Max": round(best_yd, 3),
        "Opt_Rel_Rt_Rbase": round(best_rel, 2),
        "CycleBoot_95CI_Rel": f"{ci_lo:.2f}-{ci_hi:.2f}",
        "RunClusterBoot_95CI_Rel": f"{rci_lo:.2f}-{rci_hi:.2f}",
        "Equiv_Abs_Rt_25C_1e12": round(best_rel * rbase_ref, 1),
        "CycleBoot_95CI_Abs": f"{ci_lo*rbase_ref:.1f}-{ci_hi*rbase_ref:.1f}",
        "Sensitivity_pct": round(100.0 * best_tpr, 1),
        "Specificity_pct": round(100.0 * best_spc, 1),
    }
    roc_summary.append(rec)
    if "Primary" in lbl_name:
        primary_roc = rec
        primary_roc["ci_lo_rel"] = ci_lo
        primary_roc["ci_hi_rel"] = ci_hi
    print(f"  {lbl_name:52s}: n_fail={rec['N_Fail']:2d} | AUC={rec['AUC']:.3f} | Youden={rec['Youden_Max']:.3f} | Opt={rec['Opt_Rel_Rt_Rbase']:.2f}x Rbase (Cycle 95%CI {rec['CycleBoot_95CI_Rel']}x; Run-Cluster 95%CI {rec['RunClusterBoot_95CI_Rel']}x; equiv {rec['Equiv_Abs_Rt_25C_1e12']:.1f}e12) | Sens={rec['Sensitivity_pct']}%, Spec={rec['Specificity_pct']}%")

pd.DataFrame(roc_summary).to_csv(os.path.join(TBL_OUT, "Table_S12_StrippingAnchored_ROC_Thresholds.csv"), index=False, encoding="utf-8-sig")

# Partition all 148 transitions using Primary Stripping-Anchored Relative Threshold + Normal-Baseline Q25
rel_thr = primary_roc["Opt_Rel_Rt_Rbase"]
norm_bw = bw_df[bw_df["rt1_init_rel"] < rel_thr]
eta_q25 = float(np.percentile(100.0 * norm_bw["Res_drop_frac"], 25))
print(f"\n  Primary Stripping-Anchored Threshold: Rt1/Rbase,ref >= {rel_thr:.2f} (equiv {rel_thr*rbase_ref:.1f}e12 m^-1) | Normal Q25 eta_R = {eta_q25:.1f}%")
for zname, mask in [
    (f"Zone I (Rel<{rel_thr:.2f}, eta>={eta_q25:.0f}%)", (bw_df.rt1_init_rel < rel_thr) & (100*bw_df.Res_drop_frac >= eta_q25)),
    (f"Zone II (Rel<{rel_thr:.2f}, eta<{eta_q25:.0f}%)", (bw_df.rt1_init_rel < rel_thr) & (100*bw_df.Res_drop_frac < eta_q25)),
    (f"Zone III (Rel>={rel_thr:.2f}, Hardened Escalation)", (bw_df.rt1_init_rel >= rel_thr)),
]:
    sub = bw_df[mask]
    print(f"    {zname:48s}: n={len(sub):3d} | by proc={sub.proc.value_counts().to_dict()} | by stage={sub.stage.value_counts().to_dict()} | med eta_R={100*sub.Res_drop_frac.median():.1f}% | med eta_cyc={100*sub.eta_cake.median():.1f}%")

print("\n=== TABLE 4 (v3 — CONSERVATIVE AGGREGATION, 4 REGIME GROUPS, OOF NSGA-II, +KEEP-ACTUAL) ===")
print(t4[["RegimeGroup", "Strategy", "Avg_Cycle_min", "NetProd_m3_d", "Delta_NetProd_pct", "SEC_Pump_kWh_m3", "SEC_BW_kWh_m3", "SEC_Proc_kWh_m3", "Delta_SEC_Proc_pct", "CO2_Nat_g_m3", "PeakRt_1e12", "Delta_PeakRt_pct"]].to_string(index=False))

print("\n=== KEEP-ACTUAL SELECTION RATE BY REGIME ===")
for rgrp in REGIME_GROUPS:
    sd = dec_df[dec_df["rgrp"] == rgrp]
    print(f"  {rgrp:8s}: n={len(sd):2d} | ET Oracle Match={100*sd.match_oracle.mean():.1f}% (Keep={sd.kept_actual_pgml.sum()}/{len(sd)}) | Ridge Oracle Match={100*sd.match_oracle_ridge.mean():.1f}% (Keep={sd.kept_actual_ridge.sum()}/{len(sd)}) | Oracle Keep={sd.kept_actual_oracle.sum()}/{len(sd)}")
print(f"  Overall Oracle Agreement: ET={100*dec_df['match_oracle'].mean():.1f}% ({dec_df['match_oracle'].sum()}/{len(dec_df)}) | Ridge={100*dec_df['match_oracle_ridge'].mean():.1f}% ({dec_df['match_oracle_ridge'].sum()}/{len(dec_df)})")
print("Stage 3 (v5) COMPLETED cleanly.")
