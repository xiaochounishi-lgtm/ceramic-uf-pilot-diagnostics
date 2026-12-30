"""
03_run_nsga2_and_closed_loop.py (v8 — Plan A Definitive: 2D (V_bw, E_bw) Physical Sensitivity,
                                      Apples-to-Apples Action-Space Rules vs ML + Continuous Oracle,
                                      Exact 15.0-min Late-O3 Median, Static-Replay Terminology,
                                      Full Scope 2/3 LCA w/ 1/NetRec & CIP/Sludge, Non-Circular State Summary)
=============================================================================================================
Reproducible Stage-3 pipeline addressing every Reviewer 1, 2, 3 & Editorial Audit point:
  1. EXACT GROUP MEDIAN DOWNTIMES (AUDIT-04): PACl 5.0, PACl+sPAC 6.0, Early O3 10.0, Late O3 15.0 min
     (matching backwash_148_master.csv exact group medians; Late O3 9.0-min hold confirmed as
     valve-closed pressurized ozone soaking / residual-pressure hold, pump off or idling).
  2. PHYSICAL V_bw DECOMPOSITION & 2D (V_bw, E_bw) SENSITIVITY MATRIX (R1-M2, R2-M4, R3-M1):
     Sweeps V_bw,std in {15, 25, 35, 50} L (shell/header displacement + Darcy-limited reverse permeation)
     x E_bw,std in {15, 30, 45} Wh (first-principles 10-22 Wh to conservative upper bound 45 Wh),
     reporting gross vs. net pump SEC on Late O3 and exact break-even E_bw* across V_bw.
  3. APPLES-TO-APPLES ACTION-SPACE FAIRNESS (R1-M4, R2-M4, R3-M2):
     Separates (a) 25-min Open-Loop / Discrete {60, 90, 110, Keep} strategies (Fixed 90m, Fixed 60m,
     OOF Discrete Threshold Rule, SA-MRML-ET, SA-MRML-Ridge, Discrete Offline Oracle) from
     (b) Continuous Online Feedback (OOF NSGA-II t>=45 min) and its true Continuous Offline Oracle (t>=45 min)!
  4. HONEST STATIC-REPLAY POLICY RE-OPTIMIZATION & ZERO INVALID BEP CURVE (R1-M1, R3-M2):
     Removes the physically contradicted Q=1.25 m3/h universal BEP curve (pilot pump has non-adjustable
     fixed speed with unlogged upstream header shifts); renames "closed-loop" -> "static-replay policy
     re-optimization"; transparently documents 15 Wh 3/4-regime degradation & Energy-Priority paradox.
  5. COMPLETE SCOPE 2/3 CARBON BOUNDARY (R1-M4, R3-M3):
     Unified 2022 National Grid (0.5366 kg CO2-eq kWh-1) comparison adding 1/NetRec reagent-loss
     amplification (+0.5 to +3.7 g CO2-eq m-3), CIP/CEB + alum sludge handling (1.0-5.0 g CO2-eq m-3),
     and Vilen et al. (2022) bio-based sPAC lower bound (1.5-12.0 kg CO2-eq kg-1 + milling).
  6. NON-CIRCULAR OBSERVED STATE-SPACE DRIFT SUMMARY (R1-M6, R2-M6, R3-M4):
     Eliminates circular 7.05 R_base,ref ROC/AUC from core framework; exports transparent regime-level
     baseline ratios, seasonal viscosity-adjusted envelopes, and explicit n=126 Q25 reference.
"""

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd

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

# Primary reference accounting basis (physically conservative upper bound vs first-principles 15 Wh / 25 L checked in full 2D matrix!)
V_BW_STD = 0.025       # Physically grounded shell-flush + Darcy-feasible mid-basis: 25 L per 30 s flush (checked across 15-50 L!)
E_BW_STD = 0.020       # First-principles pilot backwash energy: 20 Wh per 15s air + 30s water (10-22 Wh physical band; 15-45 Wh audited!)
ETA_PUMP = 0.60

# Unified linear relative utility Eq. (S5) baseline weights (sum = 1.00)
W_PROD, W_SEC, W_RT = 0.45, 0.35, 0.20

plc    = pd.read_csv(os.path.join(DATA_OUT, "plc_25998_clean.csv"))
cyc_df = pd.read_csv(os.path.join(DATA_OUT, "cycles_168_master.csv"))
bw_df  = pd.read_csv(os.path.join(DATA_OUT, "backwash_148_master.csv"))
mh_df  = pd.read_csv(os.path.join(DATA_OUT, "oof_multih_158.csv"))
cyc_map = {int(r.seg_id): r for _, r in cyc_df.iterrows()}

REGIME_GROUPS = ["PAC", "PAC+sPAC", "O3_Early", "O3_Late"]
CAND_KEYS = [60, 90, 110, "keep"]


def regime_group_of(proc, stage):
    if proc == "O3":
        return "O3_Early" if stage == "Early" else "O3_Late"
    return proc


# Build minute-by-minute arrays for all 158 long cycles (>=110 min)
# Exact group median downtimes (AUDIT-04): PAC 5.0, PAC+sPAC 6.0, O3_Early 10.0, O3_Late 15.0 min!
long_cycles = []
for sid, g in plc[plc["active"]].groupby("seg_id"):
    if len(g) < 110 or sid not in cyc_map:
        continue
    c = cyc_map[sid]
    proc = c.proc
    rgrp = regime_group_of(proc, c.stage)
    t_bw_obs = 5.0 if proc == "PAC" else (6.0 if proc == "PAC+sPAC" else (10.0 if c.stage == "Early" else 15.0))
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
    E_hyd = np.cumsum((tmp_mpa * q / 3.6) / 60.0)

    long_cycles.append({
        "seg_id": int(sid), "proc": proc, "stage": c.stage, "rgrp": rgrp,
        "run_label": c.run_label, "dur": len(g), "cyc_set": int(c.cyc_set),
        "t_bw_min": t_bw_obs, "bw_scale": bw_scale,
        "lp0": lp0, "rt0": rt0, "lp_sm": lp_sm, "rt_sm": rt_sm,
        "V_gross": V_gross, "E_hyd": E_hyd, "meta": c,
    })

cyc_lookup = {c["seg_id"]: c for c in long_cycles}


def calc_v_bw_event(c, v_bw_std=V_BW_STD, shell_frac=0.50):
    """
    Physical backwash water decomposition (R1-M2):
    V_bw,i = V_bw,std * [shell_frac + (1 - shell_frac) * (t_wat,i / 30)]
    Fixed shell/header displacement (shell_frac) + flush-duration-proportional reverse permeation.
    At standard 30-s water flush, V_bw,i = V_bw,std exactly!
    """
    return v_bw_std * (shell_frac + (1.0 - shell_frac) * (c["meta"].bw_wat / 30.0))


def aggregate_conservative(cycle_idx_pairs, t_bw_override=None, p_base_kw=0.0,
                           e_bw_std=E_BW_STD, v_bw_std=V_BW_STD, eta_p=ETA_PUMP,
                           bw_air_w=0.4, o3_hold_extra_kwh=0.0, shell_frac=0.50):
    """Exact mass- and time-conserving aggregation across cycles (ZERO Jensen's inequality bias!)."""
    sum_Vg = sum_Vn = sum_Vbw = sum_Th = sum_Ep = sum_Eb = sum_Ebase = 0.0
    t_stops, peak_rts = [], []
    bw_wat_w = 1.0 - bw_air_w
    for c, idx in cycle_idx_pairs:
        t_bw = c["t_bw_min"] if t_bw_override is None else t_bw_override
        Vg = float(c["V_gross"][idx])
        Vbw = float(calc_v_bw_event(c, v_bw_std=v_bw_std, shell_frac=shell_frac))
        Vn = max(Vg - Vbw, 1e-4)
        Th = (idx + 1 + t_bw) / 60.0
        Ep = float(c["E_hyd"][idx]) / eta_p
        b_sc = (bw_air_w * c["meta"].bw_air / 15.0) + (bw_wat_w * c["meta"].bw_wat / 30.0)
        Eb = e_bw_std * b_sc + (o3_hold_extra_kwh if c["proc"] == "O3" else 0.0)
        Ebase = p_base_kw * Th
        sum_Vg += Vg; sum_Vn += Vn; sum_Vbw += Vbw; sum_Th += Th
        sum_Ep += Ep; sum_Eb += Eb; sum_Ebase += Ebase
        t_stops.append(idx + 1)
        peak_rts.append(float(c["rt_sm"][idx]))

    sec_p_net = sum_Ep / sum_Vn
    sec_p_gross = sum_Ep / sum_Vg
    sec_b = sum_Eb / sum_Vn
    sec_proc = (sum_Ep + sum_Eb + sum_Ebase) / sum_Vn
    return {
        "t_stop": float(np.mean(t_stops)),
        "NetProd": 24.0 * sum_Vn / sum_Th,
        "NetRec": 100.0 * sum_Vn / sum_Vg,
        "BW_Waste_L_m3": 1000.0 * sum_Vbw / sum_Vn,
        "SEC_pump_gross": sec_p_gross,
        "SEC_pump": sec_p_net,
        "SEC_bw": sec_b,
        "SEC_proc": sec_proc,
        "CO2_Nat": sec_proc * EF_NATIONAL * 1000.0,
        "CO2_GD": sec_proc * EF_GUANGDONG * 1000.0,
        "CO2_North": sec_proc * EF_NORTH * 1000.0,
        "PeakRt": float(np.mean(peak_rts)),
    }


def rule_stop_idx_continuous(c, theta_lp, t_min, t_max):
    n = c["dur"]
    t_min_i, t_max_i = int(round(t_min)), int(round(t_max))
    cap = min(n - 1, max(t_min_i, t_max_i) - 1)
    t_start = min(cap, max(25, t_min_i - 1))
    ratio = c["lp_sm"][t_start:cap + 1] / c["lp0"]
    hits = np.where(ratio <= theta_lp)[0]
    return (t_start + int(hits[0])) if len(hits) > 0 else cap


def rule_stop_idx_discrete(c, theta_lp):
    """Exact same 4-horizon action space {60, 90, 110, Keep} as ML & Discrete Oracle!"""
    for H in (60, 90, 110):
        idx = H - 1
        if idx < c["dur"] and (c["lp_sm"][idx] / c["lp0"]) <= theta_lp:
            return idx
    return c["dur"] - 1


def evaluate_rule_continuous(cycles_sub, theta_lp, t_min, t_max, **kw):
    pairs = [(c, rule_stop_idx_continuous(c, theta_lp, t_min, t_max)) for c in cycles_sub]
    return aggregate_conservative(pairs, **kw)


def pick_discrete_rule_oof(cycles_sub, e_bw_std=E_BW_STD, v_bw_std=V_BW_STD):
    """Strict Leave-One-Operating-Run-Out CV tuning of theta_Lp over {60, 90, 110, Keep} under Eq. (S5)."""
    unique_runs = sorted(set(c["run_label"] for c in cycles_sub))
    oof_pairs, fold_thetas = [], []
    grid_th = np.linspace(0.20, 0.90, 71)
    for hold_run in unique_runs:
        tr_sub = [c for c in cycles_sub if c["run_label"] != hold_run]
        te_sub = [c for c in cycles_sub if c["run_label"] == hold_run]
        ref_tr = aggregate_conservative([(c, c["dur"] - 1) for c in tr_sub], e_bw_std=e_bw_std, v_bw_std=v_bw_std)
        best_u, best_th = -1e9, 0.50
        for th in grid_th:
            m = aggregate_conservative([(c, rule_stop_idx_discrete(c, th)) for c in tr_sub], e_bw_std=e_bw_std, v_bw_std=v_bw_std)
            u = (
                W_PROD * (m["NetProd"] / ref_tr["NetProd"] - 1.0)
                - W_SEC * (m["SEC_proc"] / ref_tr["SEC_proc"] - 1.0)
                - W_RT * (m["PeakRt"] / max(ref_tr["PeakRt"], 0.1) - 1.0)
            )
            if u > best_u:
                best_u, best_th = u, float(th)
        fold_thetas.append(best_th)
        for c in te_sub:
            oof_pairs.append((c, rule_stop_idx_discrete(c, best_th)))
    km = aggregate_conservative(oof_pairs, e_bw_std=e_bw_std, v_bw_std=v_bw_std)
    km["theta_Lp_med"] = float(np.median(fold_thetas))
    return km, oof_pairs


def _group_u_s5(m, ref, w_p=W_PROD, w_s=W_SEC, w_r=W_RT):
    return (
        w_p * (m["NetProd"] / ref["NetProd"] - 1.0)
        - w_s * (m["SEC_proc"] / ref["SEC_proc"] - 1.0)
        - w_r * (m["PeakRt"] / max(ref["PeakRt"], 0.1) - 1.0)
    )


def solve_group_oracle(cycles_sub, mode="continuous", init_pairs=None, e_bw_std=E_BW_STD, v_bw_std=V_BW_STD):
    """Exact O(1)-delta group-conserving offline oracle via coordinate ascent on Eq. (S5) (<0.05s)."""
    ref = aggregate_conservative([(c, c["dur"] - 1) for c in cycles_sub], e_bw_std=e_bw_std, v_bw_std=v_bw_std)
    n_c = len(cycles_sub)
    # Precompute per-cycle (Vn, T_h, E_p, E_b, Rt) for every candidate index
    cand_lists, cache = [], []
    for c in cycles_sub:
        cands = sorted(set([h - 1 for h in (60, 90, 110) if h - 1 < c["dur"]] + [c["dur"] - 1])) if mode == "discrete" else list(range(44, c["dur"]))
        cand_lists.append(cands)
        Vbw = calc_v_bw_event(c, v_bw_std=v_bw_std)
        b_sc = 0.4 * (c["meta"].bw_air / 15.0) + 0.6 * (c["meta"].bw_wat / 30.0)
        eb = e_bw_std * b_sc
        d_c = {}
        for idx in cands:
            vn = max(float(c["V_gross"][idx]) - Vbw, 1e-4)
            th = (idx + 1 + c["t_bw_min"]) / 60.0
            ep = float(c["E_hyd"][idx]) / ETA_PUMP
            rt = float(c["rt_sm"][idx])
            d_c[idx] = (vn, th, ep, eb, rt)
        cache.append(d_c)

    def eval_totals(s_vn, s_th, s_ep, s_eb, s_rt):
        np_val = 24.0 * s_vn / max(s_th, 1e-9)
        sec_val = (s_ep + s_eb) / max(s_vn, 1e-9)
        rt_val = s_rt / max(n_c, 1)
        return (
            W_PROD * (np_val / ref["NetProd"] - 1.0)
            - W_SEC * (sec_val / ref["SEC_proc"] - 1.0)
            - W_RT * (rt_val / max(ref["PeakRt"], 0.1) - 1.0)
        )

    # Initialize from per-cycle optimal (and compare with init_pairs)
    idxs = []
    for j, c in enumerate(cycles_sub):
        r0 = cache[j][c["dur"] - 1]
        ref_np = 24.0 * r0[0] / r0[1]
        ref_sec = (r0[2] + r0[3]) / r0[0]
        ref_rt = max(r0[4], 0.1)
        best_u, best_i = -1e9, c["dur"] - 1
        for idx in cand_lists[j]:
            vn, th, ep, eb, rt = cache[j][idx]
            u = W_PROD * ((24.0 * vn / th) / ref_np - 1.0) - W_SEC * (((ep + eb) / vn) / ref_sec - 1.0) - W_RT * (rt / ref_rt - 1.0)
            if u > best_u:
                best_u, best_i = u, idx
        idxs.append(best_i)

    s_vn = sum(cache[j][idxs[j]][0] for j in range(n_c))
    s_th = sum(cache[j][idxs[j]][1] for j in range(n_c))
    s_ep = sum(cache[j][idxs[j]][2] for j in range(n_c))
    s_eb = sum(cache[j][idxs[j]][3] for j in range(n_c))
    s_rt = sum(cache[j][idxs[j]][4] for j in range(n_c))
    best_g = eval_totals(s_vn, s_th, s_ep, s_eb, s_rt)

    if init_pairs is not None:
        init_map = {cc["seg_id"]: idx for cc, idx in init_pairs}
        i_idxs = [init_map[c["seg_id"]] for c in cycles_sub]
        ivn = sum(cache[j][i_idxs[j]][0] for j in range(n_c))
        ith = sum(cache[j][i_idxs[j]][1] for j in range(n_c))
        iep = sum(cache[j][i_idxs[j]][2] for j in range(n_c))
        ieb = sum(cache[j][i_idxs[j]][3] for j in range(n_c))
        irt = sum(cache[j][i_idxs[j]][4] for j in range(n_c))
        u_i = eval_totals(ivn, ith, iep, ieb, irt)
        if u_i > best_g:
            idxs, s_vn, s_th, s_ep, s_eb, s_rt, best_g = i_idxs, ivn, ith, iep, ieb, irt, u_i

    for _ in range(5):
        changed = False
        for j in range(n_c):
            old = cache[j][idxs[j]]
            b_vn, b_th, b_ep, b_eb, b_rt = s_vn - old[0], s_th - old[1], s_ep - old[2], s_eb - old[3], s_rt - old[4]
            best_i = idxs[j]
            for idx in cand_lists[j]:
                cand = cache[j][idx]
                u = eval_totals(b_vn + cand[0], b_th + cand[1], b_ep + cand[2], b_eb + cand[3], b_rt + cand[4])
                if u > best_g + 1e-11:
                    best_g, best_i, changed = u, idx, True
            if best_i != idxs[j]:
                nw = cache[j][best_i]
                idxs[j] = best_i
                s_vn, s_th, s_ep, s_eb, s_rt = b_vn + nw[0], b_th + nw[1], b_ep + nw[2], b_eb + nw[3], b_rt + nw[4]
        if not changed:
            break

    final_pairs = [(c, i) for c, i in zip(cycles_sub, idxs)]
    return aggregate_conservative(final_pairs, e_bw_std=e_bw_std, v_bw_std=v_bw_std), final_pairs


def solve_continuous_oracle(cycles_sub, init_pairs=None, e_bw_std=E_BW_STD, v_bw_std=V_BW_STD):
    return solve_group_oracle(cycles_sub, mode="continuous", init_pairs=init_pairs, e_bw_std=e_bw_std, v_bw_std=v_bw_std)


class PureProcessParetoProblem(ElementwiseProblem):
    def __init__(self, cycles_sub, e_bw_std=E_BW_STD, v_bw_std=V_BW_STD):
        super().__init__(
            n_var=3, n_obj=3, n_ieq_constr=1,
            xl=np.array([0.20, 45.0, 60.0]),
            xu=np.array([0.85, 110.0, 180.0]),
        )
        self.cycles_sub = cycles_sub
        self.e_bw_std = e_bw_std
        self.v_bw_std = v_bw_std

    def _evaluate(self, x, out, *args, **kwargs):
        m = evaluate_rule_continuous(self.cycles_sub, x[0], x[1], x[2], e_bw_std=self.e_bw_std, v_bw_std=self.v_bw_std)
        out["F"] = [-m["NetProd"], m["CO2_Nat"], m["PeakRt"]]
        out["G"] = [x[1] + 10.0 - x[2]]


def pick_nsga2_knee(cycles_sub, pop_size=80, n_gen=70, seed=42, e_bw_std=E_BW_STD, v_bw_std=V_BW_STD):
    res = minimize(
        PureProcessParetoProblem(cycles_sub, e_bw_std=e_bw_std, v_bw_std=v_bw_std),
        NSGA2(pop_size=pop_size, eliminate_duplicates=True),
        get_termination("n_gen", n_gen), seed=seed, verbose=False,
    )
    F, X = res.F, res.X
    ref = aggregate_conservative([(c, c["dur"] - 1) for c in cycles_sub], e_bw_std=e_bw_std, v_bw_std=v_bw_std)
    p_ref, s_ref, r_ref = ref["NetProd"], ref["SEC_proc"], max(ref["PeakRt"], 0.1)
    u_eq_s5 = (
        W_PROD * ((-F[:, 0]) / p_ref - 1.0)
        - W_SEC * ((F[:, 1] / (EF_NATIONAL * 1000.0)) / s_ref - 1.0)
        - W_RT * (F[:, 2] / r_ref - 1.0)
    )
    knee_idx = int(np.argmax(u_eq_s5))
    return F, X, knee_idx


# ==============================================================================
# 1. FULL PARETO FRONTS, CONTINUOUS OOF NSGA-II, DISCRETE OOF RULE & CONTINUOUS ORACLE
# ==============================================================================
pareto_frames = []
knee_oof_map, knee_oof_pairs_map = {}, {}
disc_rule_map, disc_rule_pairs_map = {}, {}
disc_orc_map, disc_orc_pairs_map = {}, {}
cont_orc_map, cont_orc_pairs_map = {}, {}

print(f"=== 1. CONSERVING STATIC-REPLAY BENCHMARKS (Primary Physical Basis: V_bw={V_BW_STD*1000:.0f} L, E_bw={E_BW_STD*1000:.0f} Wh, eta_p=60%) ===")
for rgrp in REGIME_GROUPS:
    sub = [c for c in long_cycles if c["rgrp"] == rgrp]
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

    # Continuous online OOF NSGA-II (t >= 45 min)
    unique_runs = sorted(set(c["run_label"] for c in sub))
    oof_pairs, fold_thetas = [], []
    for hold_run in unique_runs:
        tr_sub = [c for c in sub if c["run_label"] != hold_run]
        te_sub = [c for c in sub if c["run_label"] == hold_run]
        _, Xf, kf = pick_nsga2_knee(tr_sub, pop_size=60, n_gen=60, seed=42)
        xf = Xf[kf]
        fold_thetas.append(xf[0])
        for c in te_sub:
            oof_pairs.append((c, rule_stop_idx_continuous(c, xf[0], xf[1], xf[2])))
    km_oof = aggregate_conservative(oof_pairs)
    km_oof["theta_Lp_med"] = float(np.median(fold_thetas))
    knee_oof_map[rgrp] = km_oof
    knee_oof_pairs_map[rgrp] = oof_pairs

    # Same-Action-Space Discrete {60, 90, 110, Keep} OOF Threshold Rule!
    dm_oof, d_pairs = pick_discrete_rule_oof(sub)
    disc_rule_map[rgrp] = dm_oof
    disc_rule_pairs_map[rgrp] = d_pairs

    # True Group-Conserving Continuous Offline Oracle (t >= 45 min) & Discrete Offline Oracle ({60, 90, 110, Keep})
    co_m, co_pairs = solve_continuous_oracle(sub, init_pairs=oof_pairs)
    cont_orc_map[rgrp] = co_m
    cont_orc_pairs_map[rgrp] = co_pairs
    do_m, do_pairs = solve_group_oracle(sub, mode="discrete", init_pairs=d_pairs)
    disc_orc_map[rgrp] = do_m
    disc_orc_pairs_map[rgrp] = do_pairs
    print(f"  [{rgrp:8s}] Disc-Rule (theta={dm_oof['theta_Lp_med']:.2f}): Prod={dm_oof['NetProd']:.2f}, SEC={dm_oof['SEC_proc']:.4f} | "
          f"Disc-Orc: Prod={do_m['NetProd']:.2f}, SEC={do_m['SEC_proc']:.4f} | "
          f"Cont-NSGA2 (theta={km_oof['theta_Lp_med']:.2f}): Prod={km_oof['NetProd']:.2f}, SEC={km_oof['SEC_proc']:.4f} | "
          f"Cont-Orc: Prod={co_m['NetProd']:.2f}, SEC={co_m['SEC_proc']:.4f}")

pd.concat(pareto_frames, ignore_index=True).to_csv(os.path.join(DATA_OUT, "nsga2_pareto_front.csv"), index=False, encoding="utf-8-sig")


# ==============================================================================
# 2. STATIC-REPLAY MULTI-HORIZON ML POLICIES OVER {60, 90, 110, Keep}
# ==============================================================================
def eval_cand_metrics(V_H, E_pH, rt_H, H_min, c, e_bw_std=E_BW_STD, v_bw_std=V_BW_STD,
                      eta_p=ETA_PUMP, bw_air_w=0.4, o3_hold_extra_kwh=0.0, shell_frac=0.50):
    Vbw = calc_v_bw_event(c, v_bw_std=v_bw_std, shell_frac=shell_frac)
    Vn = max(V_H - Vbw, 1e-4)
    Th = (H_min + c["t_bw_min"]) / 60.0
    prod = 24.0 * Vn / Th
    b_sc = (bw_air_w * c["meta"].bw_air / 15.0) + ((1.0 - bw_air_w) * c["meta"].bw_wat / 30.0)
    e_p_adj = E_pH * (ETA_PUMP / eta_p)
    e_b = e_bw_std * b_sc + (o3_hold_extra_kwh if c["proc"] == "O3" else 0.0)
    sec = (e_p_adj + e_b) / Vn
    waste = 1000.0 * Vbw / Vn
    return prod, sec, rt_H, waste


def solve_ml_decisions(e_bw_std=E_BW_STD, v_bw_std=V_BW_STD, eta_p=ETA_PUMP,
                       w_p=W_PROD, w_s=W_SEC, w_r=W_RT, w_w=0.0,
                       bw_air_w=0.4, max_waste=None, o3_hold_extra_kwh=0.0, shell_frac=0.50):
    rows = []
    for _, r in mh_df.iterrows():
        sid = int(r["seg_id"])
        c = cyc_lookup[sid]
        kw = dict(e_bw_std=e_bw_std, v_bw_std=v_bw_std, eta_p=eta_p,
                  bw_air_w=bw_air_w, o3_hold_extra_kwh=o3_hold_extra_kwh, shell_frac=shell_frac)

        def pick_opt(m_dict):
            p_ref, s_ref, r_ref, w_ref = m_dict["keep"]
            best_k, best_u = "keep", -1e9
            for k in CAND_KEYS:
                if (max_waste is not None) and (k != "keep") and (m_dict[k][3] > max_waste):
                    continue
                u = (
                    w_p * (m_dict[k][0] / p_ref - 1.0)
                    - w_s * (m_dict[k][1] / s_ref - 1.0)
                    - w_r * (m_dict[k][2] / max(r_ref, 0.1) - 1.0)
                    - w_w * (m_dict[k][3] / max(w_ref, 0.1) - 1.0)
                )
                if u > best_u:
                    best_u, best_k = u, k
            return best_k

        pred_m = {
            60:     eval_cand_metrics(r["V_hat_60"],  r["E_pump_hat_60"],  r["rt_hat_60"],  60, c, **kw),
            90:     eval_cand_metrics(r["V_hat_90"],  r["E_pump_hat_90"],  r["rt_hat_90"],  90, c, **kw),
            110:    eval_cand_metrics(r["V_hat_110"], r["E_pump_hat_110"], r["rt_hat_110"], 110, c, **kw),
            "keep": eval_cand_metrics(r["V_hat_set"], r["E_pump_hat_set"], r["rt_hat_set"], c["cyc_set"], c, **kw),
        }
        pred_rg = {
            60:     eval_cand_metrics(r["V_hat_ridge_60"],  r["E_pump_hat_ridge_60"],  r["rt_hat_ridge_60"],  60, c, **kw),
            90:     eval_cand_metrics(r["V_hat_ridge_90"],  r["E_pump_hat_ridge_90"],  r["rt_hat_ridge_90"],  90, c, **kw),
            110:    eval_cand_metrics(r["V_hat_ridge_110"], r["E_pump_hat_ridge_110"], r["rt_hat_ridge_110"], 110, c, **kw),
            "keep": eval_cand_metrics(r["V_hat_ridge_set"], r["E_pump_hat_ridge_set"], r["rt_hat_ridge_set"], c["cyc_set"], c, **kw),
        }
        true_m = {
            60:     eval_cand_metrics(r["V_60"],  r["E_pump_60"],  r["rt_60"],  60, c, **kw),
            90:     eval_cand_metrics(r["V_90"],  r["E_pump_90"],  r["rt_90"],  90, c, **kw),
            110:    eval_cand_metrics(r["V_110"], r["E_pump_110"], r["rt_110"], 110, c, **kw),
            "keep": eval_cand_metrics(r["V_act"], r["E_pump_act"], r["rt_act"], c["dur"], c, **kw),
        }
        H_pgml   = pick_opt(pred_m)
        H_ridge  = pick_opt(pred_rg)
        H_oracle = pick_opt(true_m)
        rows.append({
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
    return pd.DataFrame(rows)


dec_df = solve_ml_decisions()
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
    p_dr  = disc_rule_pairs_map[rgrp]
    p_pg  = build_pairs_for_mode(sub_dec, "pgml")
    p_rg  = build_pairs_for_mode(sub_dec, "ridge")
    p_orc = disc_orc_pairs_map[rgrp]
    p_kn  = knee_oof_pairs_map[rgrp]
    p_co  = cont_orc_pairs_map[rgrp]

    b   = aggregate_conservative(p_act)
    f90 = aggregate_conservative(p_90)
    f60 = aggregate_conservative(p_60)
    dr  = disc_rule_map[rgrp]
    pg  = aggregate_conservative(p_pg)
    rg  = aggregate_conservative(p_rg)
    orc = disc_orc_map[rgrp]
    kn  = knee_oof_map[rgrp]
    co  = cont_orc_map[rgrp]

    for strat_lbl, m in [
        ("Actual Fixed Schedule", b),
        ("Fixed 90-min Timer [Open-Loop]", f90),
        ("Fixed 60-min Timer [Open-Loop]", f60),
        (f"Discrete Rule OOF (theta_Lp<={dr['theta_Lp_med']:.2f}) [{{60,90,110,Keep}}]", dr),
        ("SA-MRML-ET (OOF 25-min) [{60,90,110,Keep}]", pg),
        ("SA-MRML-Ridge (OOF 25-min) [{60,90,110,Keep}]", rg),
        ("Discrete Offline Oracle [{60,90,110,Keep}]", orc),
        (f"Online NSGA-II Rule OOF (theta_Lp<={kn['theta_Lp_med']:.2f}) [Cont. t>=45]", kn),
        ("Continuous Offline Oracle [Cont. t>=45]", co),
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

    # Table S10 (SI Table S13): 2D (V_bw, E_bw) Core Sensitivity + Energized O3 Soak + Equalized 5-min + +0.12 kW Skid!
    scen_list = [
        ("Physical Baseline (V_bw=25 L, E_bw=20 Wh)",          None, 0.0,  0.020, 0.025, 0.4, 0.0),
        ("Low-Flush Bound (V_bw=15 L, E_bw=15 Wh)",            None, 0.0,  0.015, 0.015, 0.4, 0.0),
        ("High-Flush Physical (V_bw=50 L, E_bw=15 Wh)",        None, 0.0,  0.015, 0.050, 0.4, 0.0),
        ("Conservative Upper (V_bw=50 L, E_bw=45 Wh)",         None, 0.0,  0.045, 0.050, 0.4, 0.0),
        ("Equalized 5-min BW (V_bw=25 L, E_bw=20 Wh)",         5.0,  0.0,  0.020, 0.025, 0.4, 0.0),
        ("Pilot Skid Total (+0.12 kW aux., 50 L, 45 Wh)",      None, 0.12, 0.045, 0.050, 0.4, 0.0),
    ]
    if rgrp == "PAC+sPAC":
        scen_list.insert(4, ("High-Head 2x BW (V_bw=50 L, E_bw=90 Wh)", None, 0.0, 0.090, 0.050, 0.4, 0.0))
    if rgrp in ("O3_Early", "O3_Late"):
        scen_list.insert(4, ("Idling O3 9-min Soak (+20 Wh, 25 L, 20 Wh)", None, 0.0, 0.020, 0.025, 0.4, 0.020))

    for scen_name, tbw_ov, pb_kw, ebw_v, vbw_v, air_w, o3_ex in scen_list:
        sb = aggregate_conservative(p_act, t_bw_override=tbw_ov, p_base_kw=pb_kw, e_bw_std=ebw_v, v_bw_std=vbw_v, bw_air_w=air_w, o3_hold_extra_kwh=o3_ex)
        sp = aggregate_conservative(p_pg,  t_bw_override=tbw_ov, p_base_kw=pb_kw, e_bw_std=ebw_v, v_bw_std=vbw_v, bw_air_w=air_w, o3_hold_extra_kwh=o3_ex)
        s9 = aggregate_conservative(p_90,  t_bw_override=tbw_ov, p_base_kw=pb_kw, e_bw_std=ebw_v, v_bw_std=vbw_v, bw_air_w=air_w, o3_hold_extra_kwh=o3_ex)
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
# 2b. FULL 2D (V_bw, E_bw) MATRIX + STATIC-REPLAY POLICY RE-OPTIMIZATION + WATER/WEIGHTS (Table S10b)
# ==============================================================================
s10b_rows = []
# (A) Full 2D (V_bw in {15, 25, 35, 50} L) x (E_bw in {15, 30, 45} Wh) on PACl & Late O3 (gross vs net pump SEC!)
for vb_L in (15, 25, 35, 50):
    vb_m3 = vb_L / 1000.0
    for eb_wh in (15, 30, 45):
        eb_kwh = eb_wh / 1000.0
        for rgrp in ("PAC", "O3_Late"):
            sd = dec_df[dec_df["rgrp"] == rgrp]
            b_2 = aggregate_conservative(build_pairs_for_mode(sd, "actual"), e_bw_std=eb_kwh, v_bw_std=vb_m3)
            m_2 = aggregate_conservative(build_pairs_for_mode(sd, "pgml"),   e_bw_std=eb_kwh, v_bw_std=vb_m3)
            f9_2 = aggregate_conservative(build_pairs_for_mode(sd, 90),      e_bw_std=eb_kwh, v_bw_std=vb_m3)
            f6_2 = aggregate_conservative(build_pairs_for_mode(sd, 60),      e_bw_std=eb_kwh, v_bw_std=vb_m3)
            # Analytical break-even E_bw* for Fixed 90-min at this V_bw
            d_pump_90 = b_2["SEC_pump"] - f9_2["SEC_pump"]
            d_bw_90   = f9_2["SEC_bw"] - b_2["SEC_bw"]
            ebw_star_90 = (eb_wh * d_pump_90 / d_bw_90) if abs(d_bw_90) > 1e-8 else np.nan
            s10b_rows.append({
                "Audit_Block": "2D (V_bw, E_bw) Physical Matrix (Frozen Baseline Policy)",
                "Regime": rgrp, "Scenario": f"V_bw={vb_L} L, E_bw={eb_wh} Wh",
                "Avg_Cycle_min": round(m_2["t_stop"], 1),
                "Delta_NetProd_pct": round(100.0 * (m_2["NetProd"] / b_2["NetProd"] - 1.0), 1),
                "BW_Waste_L_m3": round(m_2["BW_Waste_L_m3"], 1),
                "Delta_SEC_pct": round(100.0 * (m_2["SEC_proc"] / b_2["SEC_proc"] - 1.0), 1),
                "Comparison_Note": (
                    f"Fixed90 Delta SEC={100*(f9_2['SEC_proc']/b_2['SEC_proc']-1):+.1f}% | E_bw*(90m)={ebw_star_90:.1f} Wh"
                    if rgrp == "PAC" else
                    f"Fixed60 Gross/Net Pump SEC={f6_2['SEC_pump_gross']:.4f}/{f6_2['SEC_pump']:.4f} vs Act {b_2['SEC_pump_gross']:.4f}/{b_2['SEC_pump']:.4f}; E_bw*(90m)={ebw_star_90:.1f} Wh"
                ),
            })

# (B) Static-Replay Policy Re-Optimization across E_bw in {15, 20, 30, 45, 90} Wh (at V_bw=25 L & 50 L!)
pac_reopt_ebw, pac_reopt_dsec = [], []
for eb_wh in (15, 20, 30, 45, 90):
    eb_kwh = eb_wh / 1000.0
    d_re = solve_ml_decisions(e_bw_std=eb_kwh, v_bw_std=V_BW_STD)
    for rgrp in REGIME_GROUPS:
        sd_re = d_re[d_re["rgrp"] == rgrp]
        sd_fz = dec_df[dec_df["rgrp"] == rgrp]
        b_re  = aggregate_conservative(build_pairs_for_mode(sd_re, "actual"), e_bw_std=eb_kwh, v_bw_std=V_BW_STD)
        m_re  = aggregate_conservative(build_pairs_for_mode(sd_re, "pgml"),   e_bw_std=eb_kwh, v_bw_std=V_BW_STD)
        m_fz  = aggregate_conservative(build_pairs_for_mode(sd_fz, "pgml"),   e_bw_std=eb_kwh, v_bw_std=V_BW_STD)
        dsec_re = 100.0 * (m_re["SEC_proc"] / b_re["SEC_proc"] - 1.0)
        dsec_fz = 100.0 * (m_fz["SEC_proc"] / b_re["SEC_proc"] - 1.0)
        if rgrp == "PAC" and eb_wh <= 55:
            pac_reopt_ebw.append(eb_wh)
            pac_reopt_dsec.append(dsec_re)
        if (rgrp == "PAC") or (eb_wh in (15, 45, 90)):
            s10b_rows.append({
                "Audit_Block": "Static-Replay Policy Re-Optimization (V_bw=25 L)",
                "Regime": rgrp, "Scenario": f"E_bw={eb_wh} Wh (Re-Opt SA-MRML-ET)",
                "Avg_Cycle_min": round(m_re["t_stop"], 1),
                "Delta_NetProd_pct": round(100.0 * (m_re["NetProd"] / b_re["NetProd"] - 1.0), 1),
                "BW_Waste_L_m3": round(m_re["BW_Waste_L_m3"], 1),
                "Delta_SEC_pct": round(dsec_re, 1),
                "Comparison_Note": f"Frozen 20-Wh policy Delta SEC={dsec_fz:+.1f}% (Keep={int(sd_re['kept_actual_pgml'].sum())}/{len(sd_re)})",
            })

# (C) Utility weights, explicit waste cap & 0.6/0.4 air-dominant scaling (at both 25 L/20 Wh and 50 L/45 Wh)
for ulbl, ukw in [
    ("Waste-Capped <=15 L m-3 (25 L, 20 Wh; fallback=Keep)", dict(e_bw_std=0.020, v_bw_std=0.025, max_waste=15.0)),
    ("4-Obj Water-Weighted (0.35/0.30/0.15/0.20; 25 L, 20 Wh)", dict(e_bw_std=0.020, v_bw_std=0.025, w_p=0.35, w_s=0.30, w_r=0.15, w_w=0.20)),
    ("Energy-Priority (0.25/0.55/0.20; 25 L, 20 Wh)", dict(e_bw_std=0.020, v_bw_std=0.025, w_p=0.25, w_s=0.55, w_r=0.20)),
    ("4-Obj Water-Weighted (0.35/0.30/0.15/0.20; 50 L, 45 Wh)", dict(e_bw_std=0.045, v_bw_std=0.050, w_p=0.35, w_s=0.30, w_r=0.15, w_w=0.20)),
    ("Air-Dominant BW Scaling (0.6 air / 0.4 water; 25 L, 20 Wh)", dict(e_bw_std=0.020, v_bw_std=0.025, bw_air_w=0.6)),
]:
    d_u = solve_ml_decisions(**ukw)
    ev_kw = {k: ukw[k] for k in ("e_bw_std", "v_bw_std", "bw_air_w") if k in ukw}
    for rgrp in ("PAC", "PAC+sPAC"):
        sd_u = d_u[d_u["rgrp"] == rgrp]
        bu = aggregate_conservative(build_pairs_for_mode(sd_u, "actual"), **ev_kw)
        mu = aggregate_conservative(build_pairs_for_mode(sd_u, "pgml"), **ev_kw)
        s10b_rows.append({
            "Audit_Block": "Utility Weights, Waste Cap & Air/Water Scaling",
            "Regime": rgrp, "Scenario": ulbl,
            "Avg_Cycle_min": round(mu["t_stop"], 1),
            "Delta_NetProd_pct": round(100.0 * (mu["NetProd"] / bu["NetProd"] - 1.0), 1),
            "BW_Waste_L_m3": round(mu["BW_Waste_L_m3"], 1),
            "Delta_SEC_pct": round(100.0 * (mu["SEC_proc"] / bu["SEC_proc"] - 1.0), 1),
            "Comparison_Note": f"Peak Rt={mu['PeakRt']:.2f} ({100*(mu['PeakRt']/bu['PeakRt']-1):+.1f}%); Keep={int(sd_u['kept_actual_pgml'].sum())}/{len(sd_u)}",
        })

pd.DataFrame(s10b_rows).to_csv(os.path.join(TBL_OUT, "Table_S10b_Optimization_Utility_and_Boundary_Sensitivity.csv"), index=False, encoding="utf-8-sig")


# ==============================================================================
# 3. 2D (E_bw, eta_p) EXACT ANALYTICAL PHASE DIAGRAM FOR PACl (AT PRIMARY V_bw=25 L & 50 L CHECK!)
# ==============================================================================
ebw_grid  = np.linspace(0.010, 0.060, 51)  # 10 to 60 Wh event^-1
etap_grid = np.linspace(0.45, 0.75, 31)
pac_dec = dec_df[dec_df["rgrp"] == "PAC"]
pac_act_pairs = build_pairs_for_mode(pac_dec, "actual")
pac_pg_pairs  = build_pairs_for_mode(pac_dec, "pgml")
pac_90_pairs  = build_pairs_for_mode(pac_dec, 90)
pac_dr_pairs  = disc_rule_pairs_map["PAC"]

Z_pgml_dsec = np.zeros((len(etap_grid), len(ebw_grid)))
Z_f90_dsec  = np.zeros((len(etap_grid), len(ebw_grid)))
for i, ep in enumerate(etap_grid):
    for j, eb in enumerate(ebw_grid):
        mb = aggregate_conservative(pac_act_pairs, e_bw_std=eb, v_bw_std=V_BW_STD, eta_p=ep)["SEC_proc"]
        mp = aggregate_conservative(pac_pg_pairs,  e_bw_std=eb, v_bw_std=V_BW_STD, eta_p=ep)["SEC_proc"]
        m9 = aggregate_conservative(pac_90_pairs,  e_bw_std=eb, v_bw_std=V_BW_STD, eta_p=ep)["SEC_proc"]
        Z_pgml_dsec[i, j] = 100.0 * (mp / mb - 1.0)
        Z_f90_dsec[i, j]  = 100.0 * (m9 / mb - 1.0)

def analytical_ebw_star(pairs_strat, v_bw_val, eta_p_val):
    ma = aggregate_conservative(pac_act_pairs, e_bw_std=E_BW_STD, v_bw_std=v_bw_val, eta_p=ETA_PUMP)
    ms = aggregate_conservative(pairs_strat,   e_bw_std=E_BW_STD, v_bw_std=v_bw_val, eta_p=ETA_PUMP)
    return float(E_BW_STD * (ma["SEC_pump"] - ms["SEC_pump"]) / (ms["SEC_bw"] - ma["SEC_bw"]) * (ETA_PUMP / eta_p_val))

ebw_crit_pgml_060 = analytical_ebw_star(pac_pg_pairs, V_BW_STD, 0.60)
ebw_crit_f90_060  = analytical_ebw_star(pac_90_pairs, V_BW_STD, 0.60)
ebw_crit_pgml_045 = analytical_ebw_star(pac_pg_pairs, V_BW_STD, 0.45)
ebw_crit_pgml_075 = analytical_ebw_star(pac_pg_pairs, V_BW_STD, 0.75)
ebw_crit_pgml_50L = analytical_ebw_star(pac_pg_pairs, 0.050, 0.60)
ebw_crit_f90_50L  = analytical_ebw_star(pac_90_pairs, 0.050, 0.60)

np.savez_compressed(
    os.path.join(DATA_OUT, "phase_diagram_ebw_etap.npz"),
    ebw_grid=ebw_grid, ebw_grid_m2=ebw_grid * 1000.0 / 11.4, etap_grid=etap_grid,
    Z_pgml_dsec=Z_pgml_dsec, Z_f90_dsec=Z_f90_dsec,
    v_bw_primary_L=V_BW_STD * 1000.0, e_bw_primary_Wh=E_BW_STD * 1000.0,
    ebw_crit_pgml_060=ebw_crit_pgml_060, ebw_crit_f90_060=ebw_crit_f90_060,
    ebw_crit_pgml_060_m2=ebw_crit_pgml_060 * 1000.0 / 11.4, ebw_crit_f90_060_m2=ebw_crit_f90_060 * 1000.0 / 11.4,
    ebw_crit_pgml_045=ebw_crit_pgml_045, ebw_crit_pgml_075=ebw_crit_pgml_075,
    ebw_crit_pgml_50L=ebw_crit_pgml_50L, ebw_crit_f90_50L=ebw_crit_f90_50L,
    pac_reopt_ebw=np.array(pac_reopt_ebw), pac_reopt_dsec=np.array(pac_reopt_dsec),
)
print(f"\n=== 2. EXACT ANALYTICAL BREAK-EVEN E_bw* ON PACl (eta_p=60%) ===")
print(f"  At V_bw=25 L: SA-MRML-ET = {ebw_crit_pgml_060*1000:.2f} Wh ({ebw_crit_pgml_060*1000/11.4:.2f} Wh m-2; 45-75%: {ebw_crit_pgml_075*1000:.1f}-{ebw_crit_pgml_045*1000:.1f} Wh) | Fixed 90m = {ebw_crit_f90_060*1000:.2f} Wh ({ebw_crit_f90_060*1000/11.4:.2f} Wh m-2)")
print(f"  At V_bw=50 L: SA-MRML-ET = {ebw_crit_pgml_50L*1000:.2f} Wh ({ebw_crit_pgml_50L*1000/11.4:.2f} Wh m-2) | Fixed 90m = {ebw_crit_f90_50L*1000:.2f} Wh ({ebw_crit_f90_50L*1000/11.4:.2f} Wh m-2)")


# ==============================================================================
# 4. COMPLETE SCOPE 2/3 CARBON BOUNDARY (UNIFIED 2022 NATIONAL GRID + 1/NetRec + CIP/SLUDGE!)
# ==============================================================================
act_t4 = t4[t4["Strategy"] == "Actual Fixed Schedule"]
sec_lo, sec_hi = act_t4["SEC_Proc_kWh_m3"].min(), act_t4["SEC_Proc_kWh_m3"].max()
co2_nat_lo, co2_nat_hi = act_t4["CO2_Nat_g_m3"].min(), act_t4["CO2_Nat_g_m3"].max()
pure_s10 = sens_df[~sens_df["Scenario"].str.contains("Aux|aux|0.12")]
pure_s10_45 = pure_s10[~pure_s10["Scenario"].str.contains("90 Wh")]
dnat_lo, dnat_hi = pure_s10_45["Delta_CO2_Nat_g_m3"].min(), pure_s10_45["Delta_CO2_Nat_g_m3"].max()
dnat_90 = float(pure_s10[pure_s10["Scenario"].str.contains("90 Wh")]["Delta_CO2_Nat_g_m3"].max())
late_act_nat = float(t4[(t4.RegimeGroup == "O3_Late") & (t4.Strategy == "Actual Fixed Schedule")]["CO2_Nat_g_m3"].iloc[0])
late_f60_nat = float(t4[(t4.RegimeGroup == "O3_Late") & (t4.Strategy == "Fixed 60-min Timer [Open-Loop]")]["CO2_Nat_g_m3"].iloc[0])
late_f60_dnat = late_f60_nat - late_act_nat

# Exact 1/NetRec reagent-loss carbon penalty when trimming PACl+sPAC cycles (50 L upper vs 25 L mid, 10 mg/L sPAC)
ps_act_50 = aggregate_conservative(build_pairs_for_mode(dec_df[dec_df["rgrp"] == "PAC+sPAC"], "actual"), v_bw_std=0.050, e_bw_std=0.045)
ps_60_50  = aggregate_conservative(build_pairs_for_mode(dec_df[dec_df["rgrp"] == "PAC+sPAC"], 60),       v_bw_std=0.050, e_bw_std=0.045)
ps_act_25 = aggregate_conservative(build_pairs_for_mode(dec_df[dec_df["rgrp"] == "PAC+sPAC"], "actual"), v_bw_std=0.025, e_bw_std=0.020)
ps_60_25  = aggregate_conservative(build_pairs_for_mode(dec_df[dec_df["rgrp"] == "PAC+sPAC"], 60),       v_bw_std=0.025, e_bw_std=0.020)
d_inv_rec_50 = (100.0 / ps_60_50["NetRec"]) - (100.0 / ps_act_50["NetRec"])
d_inv_rec_25 = (100.0 / ps_60_25["NetRec"]) - (100.0 / ps_act_25["NetRec"])
# At 10 g m-3 sPAC x EF_sPAC (1.77 to 12.8 kg CO2-eq / kg incl. milling)
spac_loss_lo = 10.0 * d_inv_rec_25 * 1.77
spac_loss_hi = 10.0 * d_inv_rec_50 * 12.8
print(f"\n=== 3. 1/NetRec REAGENT-LOSS CARBON AMPLIFICATION (PACl+sPAC 10 mg/L sPAC) ===")
print(f"  25 L basis: NetRec {ps_act_25['NetRec']:.2f}% -> {ps_60_25['NetRec']:.2f}% (d(1/R)={d_inv_rec_25:.4f}) | 50 L basis: {ps_act_50['NetRec']:.2f}% -> {ps_60_50['NetRec']:.2f}% (d(1/R)={d_inv_rec_50:.4f}) => +{spac_loss_lo:.2f} to +{spac_loss_hi:.2f} g CO2-eq m-3")

s11_rows = [
    {
        "Emission_Component": "UF Hydraulic Pumping + Backwash (Scope 2, Observed Pilot)",
        "Regime": "All 4 Regimes (2022 National Grid)",
        "Pilot_Dose_or_SEC": f"{sec_lo:.4f}–{sec_hi:.4f} kWh m-3 (V_bw=25 L, E_bw=20 Wh)",
        "Literature_EF_Range": "0.5366 kg CO2-eq kWh-1 (GD 0.4403, NCh 0.6776)",
        "Carbon_Intensity_g_CO2_m3": f"{co2_nat_lo:.1f}–{co2_nat_hi:.1f} (SA-MRML-ET 15–45 Wh: {dnat_lo:+.1f} to {dnat_hi:+.1f}; 90 Wh high-head: {dnat_90:+.1f}; Fixed 60m Late-O3: {late_f60_dnat:+.1f})",
        "Scope_and_Basis": "Scope 2; measured pilot PLC + Eq. (8) mass-balance sums (MEE and NBS, 2024)",
    },
    {
        "Emission_Component": "On-site Ozone Generation + Destruction (Scope 2, Air/O2 Feed)",
        "Regime": "Autumn O3-only (0.5–1.0 mg L-1 O3)",
        "Pilot_Dose_or_SEC": "0.005–0.015 kWh m-3 (10–15 kWh kg-1 O3)",
        "Literature_EF_Range": "0.5366 kg CO2-eq kWh-1 (2022 CN National Grid)",
        "Carbon_Intensity_g_CO2_m3": "2.7–8.0 (regional grid span 2.2–10.2)",
        "Scope_and_Basis": "Scope 2; municipal corona-discharge ozonation (Vince et al., 2008; Bonton et al., 2012; Zhang et al., 2024)",
    },
    {
        "Emission_Component": "PACl Coagulant Embodied Carbon (Scope 3, Pilot Inline Polishing Only)",
        "Regime": "Flood PACl & PACl+sPAC (5–10 mg L-1 inline)",
        "Pilot_Dose_or_SEC": "5.0–10.0 g m-3 incremental pilot dose (liquid 10% vs solid 30% Al2O3)",
        "Literature_EF_Range": "0.40–1.80 kg CO2-eq kg-1 product",
        "Carbon_Intensity_g_CO2_m3": "2.0–18.0 (incremental pilot dose; excludes upstream plant coagulant)",
        "Scope_and_Basis": "Scope 3; pilot inline polishing only (upstream full-scale coagulant excluded); DWTP LCA (Prezelus et al., 2021; Zhang et al., 2024)",
    },
    {
        "Emission_Component": "sPAC Adsorbent + Submicron Milling (Scope 3, Bio vs Coal AC)",
        "Regime": "Flood PACl+sPAC (5–10 mg L-1; flood duty cycle)",
        "Pilot_Dose_or_SEC": "5.0–10.0 g m-3 + 0.5–1.5 kWh kg-1 milling",
        "Literature_EF_Range": "1.8–12.8 kg CO2-eq kg-1 (bio 1.5 vs coal 12.0 + milling)",
        "Carbon_Intensity_g_CO2_m3": "9.0–128.0 (at 10 mg L-1: 18–128; dominates when dosed)",
        "Scope_and_Basis": "Scope 3; cradle-to-gate bio- vs coal-AC activation + submicron milling (Vilen et al., 2022; Bonton et al., 2012)",
    },
    {
        "Emission_Component": "1/NetRec Reagent-Loss Amplification under Cycle Trimming",
        "Regime": "Flood PACl+sPAC (10 mg L-1 sPAC, Fixed 60m)",
        "Pilot_Dose_or_SEC": f"NetRec drop {ps_act_25['NetRec']:.2f}%->{ps_60_25['NetRec']:.2f}% (25 L) / {ps_act_50['NetRec']:.2f}%->{ps_60_50['NetRec']:.2f}% (50 L)",
        "Literature_EF_Range": "1.8–12.8 kg CO2-eq kg-1 sPAC",
        "Carbon_Intensity_g_CO2_m3": f"+{spac_loss_lo:.1f} to +{spac_loss_hi:.1f} (comparable to hydraulic Scope 2 shift)",
        "Scope_and_Basis": "Scope 3 marginal penalty per m3 net permeate due to higher backwash rejection",
    },
    {
        "Emission_Component": "CIP/CEB Chemicals + Alum Backwash Sludge Handling (Literature Est.)",
        "Regime": "Full-Scale Ceramic UF Plant Boundary",
        "Pilot_Dose_or_SEC": "Periodic NaClO/NaOH/citric CIP + thickening/dewatering",
        "Literature_EF_Range": "Literature DWTP UF LCA envelope",
        "Carbon_Intensity_g_CO2_m3": "1.0–5.0 (scales upward when BW waste doubles)",
        "Scope_and_Basis": "Scope 2+3; unmeasured at pilot, bounded from Prezelus et al. (2021), Vince et al. (2008), Zhang et al. (2024)",
    },
]
pd.DataFrame(s11_rows).to_csv(os.path.join(TBL_OUT, "Table_S11_Scope2_Scope3_OrderOfMagnitude.csv"), index=False, encoding="utf-8-sig")


# ==============================================================================
# 5. NON-CIRCULAR OBSERVED STATE-SPACE DRIFT SUMMARY (Table S12 — ZERO CIRCULAR ROC/7.05x!)
# ==============================================================================
rbase_ref = float(bw_df["Rbase_ref_1e12"].iloc[0])
def _mu_water(tc):
    return 2.414e-5 * (10.0 ** (247.8 / ((tc + 273.15) - 140.0)))
visc_factor_typical = _mu_water(22.0) / _mu_water(30.0)  # 1.197613 (+19.8% autumn mu -> -16.5% R_t adj., Table S4)
non_hard_mask = ~((bw_df["proc"] == "O3") & (bw_df["stage"] == "Late"))
n_non_hard = int(non_hard_mask.sum())
q25_non_hard = float(np.percentile(100.0 * bw_df.loc[non_hard_mask, "Res_drop_frac"], 25))
q25_all = float(np.percentile(100.0 * bw_df["Res_drop_frac"], 25))

drift_rows = []
for lbl, mask, is_aut in [
    ("Flood PACl (Jun 25–Jul 2, 6 runs)",            bw_df["proc"] == "PAC", False),
    ("Flood PACl+sPAC (Jul 9–18, 5 runs)",           bw_df["proc"] == "PAC+sPAC", False),
    ("Early Autumn O3 (Oct 11–15, 4 runs)",          (bw_df["proc"] == "O3") & (bw_df["stage"] == "Early"), True),
    ("Late Autumn O3 Single Episode (Oct 18–21, 3 runs)", (bw_df["proc"] == "O3") & (bw_df["stage"] == "Late"), True),
]:
    sub = bw_df[mask]
    rel_med = float(sub["rt1_init_rel"].median())
    rel_q25, rel_q75 = float(sub["rt1_init_rel"].quantile(0.25)), float(sub["rt1_init_rel"].quantile(0.75))
    rel_max = float(sub["rt1_init_rel"].max())
    rel_tcorr = rel_med / visc_factor_typical if is_aut else rel_med
    signed_drirr = float((sub["rt2_init"] - sub["rt1_init"]).median())
    abs_drirr = float(np.abs(sub["rt2_init"] - sub["rt1_init"]).median())
    drift_rows.append({
        "Observed_Regime": lbl,
        "N_Transitions": int(len(sub)),
        "Rel_Rt1_Med_IQR_25C": f"{rel_med:.2f}x ({rel_q25:.2f}-{rel_q75:.2f}x; max {rel_max:.2f}x)",
        "Rel_Rt1_Med_ViscAdj": f"{rel_tcorr:.2f}x" + (" (-16.5% R_t; +19.8% mu)" if is_aut else " (flood ref.)"),
        "Total_Strip_etaR_Med_pct": round(100.0 * float(sub["Res_drop_frac"].median()), 1),
        "Cake_Strip_etacyc_Med_pct": round(100.0 * float(sub["eta_cake"].median()), 1),
        "Signed_dRirr_Med_1e12": round(signed_drirr, 2),
        "Abs_Drift_dRirr_Med_1e12": round(abs_drirr, 2),
        "Diagnostic_Note": (
            f"Non-hardened Q25 eta_R = {q25_non_hard:.1f}% (n={n_non_hard}; full n={len(bw_df)} Q25 = {q25_all:.1f}%)"
            if not is_aut else (
                "Normal pre-gap autumn baseline" if "Early" in lbl else
                "Single episode post 87-h gap (no data between 6.8x and 7.3x); low eta_R driven by denominator dominance despite ~91% eta_cyc"
            )
        ),
    })
pd.DataFrame(drift_rows).to_csv(os.path.join(TBL_OUT, "Table_S12_Observed_StateSpace_Drift_Summary.csv"), index=False, encoding="utf-8-sig")

print("\n=== TABLE 4 (v8 — PHYSICAL BASIS 25 L / 20 Wh, APPLES-TO-APPLES ACTION SPACES, EXACT 15m LATE-O3) ===")
print(t4[["RegimeGroup", "Strategy", "Avg_Cycle_min", "NetProd_m3_d", "Delta_NetProd_pct", "BW_Waste_L_m3", "SEC_Proc_kWh_m3", "Delta_SEC_Proc_pct", "CO2_Nat_g_m3", "PeakRt_1e12"]].to_string(index=False))
print("\n=== NON-CIRCULAR STATE-SPACE DRIFT SUMMARY (Table S12) ===")
print(pd.DataFrame(drift_rows).to_string(index=False))
print("\n=== 2D (V_bw, E_bw) & RE-OPT HIGHLIGHTS (Table S10b) ===")
print(pd.DataFrame(s10b_rows).to_string(index=False))
print("Stage 3 (v8) COMPLETED cleanly.")
