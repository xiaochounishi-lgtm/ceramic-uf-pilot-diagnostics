"""
02_run_pgml_and_shap.py (v3 — State-Anchored Multiplicative Residual ML, Full Matrix, OOD, VIF, ET-SHAP)
========================================================================================================
Reproducible Stage-2 pipeline addressing every P0 & P1 ML/SHAP peer-review requirement:
  1. Precise terminology: State-Anchored Multiplicative Residual ML (SA-MRML) benchmarked
     exhaustively against Direct (Native), Direct-Log, State-Anchored Additive Residual ML
     (SA-ARML), and zero-parameter physics baselines across ALL 6 base learners
     (Ridge, Huber, RF, ET, HGBR, Matern-3/2 GPR) -> full unomitted matrix in Table_S7.
  2. Eliminates dummy-variable trap (drops redundant 3rd regime dummy; O3-only as reference ->
     15 filtration features for Task A, 14 strictly pre-backwash features for Task B) and
     exports complete feature VIF & max-correlation diagnostics to Table_S9.
  3. Exports exact calendar start/end dates for all 18 continuous runs in Table_S6.
  4. Adds TRUE Leave-Hardened-Regime-Out OOD test (holding out ALL 3 late-autumn hardened O3
     runs simultaneously: n=23 cycles / n=21 transitions) in Table_S8.
  5. Reports full multi-horizon accuracy for H = 60, 90, 110 min AND explicit E_pump_H
     definition & OOF accuracy (plus a priori Keep-Set cyc_set forecasts) in Table_S8.
  6. Pairs the top model (SA-MRML-ET) with its OWN run-grouped cross-conformal 95% predictive
     intervals (eliminating point-vs-interval model mismatch in Fig. 4b!).
  7. Recomputes OOF TreeSHAP & pairwise interactions strictly using the primary recommended
     model (SA-MRML-ET for Task A2, Direct-ET & SA-MRML-ET checked for Task A1/A2 consistency),
     and diagnoses Fig. 5a extreme points & Fig. 5c near-zero slope deadband upturn.
"""

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import shap
from scipy.stats import wilcoxon, spearmanr
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import r2_score, mean_absolute_error, root_mean_squared_error
from sklearn.linear_model import Ridge, HuberRegressor, LinearRegression
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel

PROJ_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_OUT = os.path.join(PROJ_DIR, "data")
TBL_OUT  = os.path.join(PROJ_DIR, "tables")

plc = pd.read_csv(os.path.join(DATA_OUT, "plc_25998_clean.csv"))
cyc = pd.read_csv(os.path.join(DATA_OUT, "cycles_168_master.csv"))
bw  = pd.read_csv(os.path.join(DATA_OUT, "backwash_148_master.csv"))
cyc["t0"] = pd.to_datetime(cyc["t0"])
cyc["t1"] = pd.to_datetime(cyc["t1"])
bw["t_bw"] = pd.to_datetime(bw["t_bw"])


def holm_bonferroni(pvals):
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, p[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj


def uq_metrics(y_true, lo, hi):
    picp = 100.0 * float(np.mean((y_true >= lo) & (y_true <= hi)))
    width = hi - lo
    nmpiw = 100.0 * float(np.mean(width) / max(np.ptp(y_true), 1e-8))
    med_rel = 100.0 * float(np.median(width / np.clip(y_true, 1e-6, None)))
    return picp, nmpiw, med_rel


def compute_vif_table(X_df, task_name):
    cols = list(X_df.columns)
    X = X_df.values.astype(float)
    corr = np.corrcoef(X, rowvar=False)
    rows = []
    for j, c in enumerate(cols):
        y = X[:, j]
        Xo = np.delete(X, j, axis=1)
        lr = LinearRegression().fit(Xo, y)
        r2 = r2_score(y, lr.predict(Xo))
        vif = float(1.0 / max(1.0 - r2, 1e-6)) if r2 < 0.999999 else np.inf
        other_corr = np.delete(np.abs(corr[j]), j)
        max_r = float(np.max(other_corr))
        max_partner = cols[int(np.argmax(np.where(np.arange(len(cols)) == j, -1.0, np.abs(corr[j]))))]
        rows.append({
            "Task": task_name, "Feature": c, "VIF": round(vif, 2),
            "Max_Abs_Corr": round(max_r, 3), "Most_Correlated_Feature": max_partner,
        })
    return rows


# ==============================================================================
# 1. BUILD FIXED-HORIZON DATASET (158 LONG CYCLES >= 110 min, ZERO LEAKAGE)
# ==============================================================================
cyc_map = {int(r.seg_id): r for _, r in cyc.iterrows()}
h_rows = []
for sid, g in plc[plc.active].groupby("seg_id"):
    if len(g) < 110 or sid not in cyc_map:
        continue
    c = cyc_map[sid]
    q = g["val_q"].values
    tmp_mpa = g["val_tmp"].values
    rt = g["Rt_1e12"].values

    V_25 = float(np.sum(q[:25] / 60.0))
    row = {
        "seg_id": int(sid), "proc": c.proc, "stage": c.stage,
        "run_label": c.run_label, "t0": c.t0, "t1": c.t1,
        "dur_min": int(len(g)), "cyc_set": int(c.cyc_set),
        "pacl": c.pacl, "spac": c.spac, "o3": c.o3,
        # Non-redundant regime indicators (O3-only is the reference level -> NO dummy variable trap!)
        "is_PACl": float(c.proc == "PAC"),
        "is_PACl_sPAC": float(c.proc == "PAC+sPAC"),
        "V_25": V_25, "v_spec_25": c.v_spec_25,
        "rt_init": c.rt_init, "rt_25": c.rt_25,
        "log_rt_25": np.log(max(c.rt_25, 0.1)),
        "log_dR_early": np.log(max(c.rt_25, 0.1) / max(c.rt_init, 0.1)),
        "dRt_dv_early": c.dRt_dv_early, "dLp_dt_early": c.dLp_dt_early,
        "q_25": c.q_25, "dQ_dt_early": c.dQ_dt_early,
        "tmp_25": c.tmp_25, "dTMP_dt_early": c.dTMP_dt_early,
        "early_curv": c.early_curv_ratio,
    }
    for H in (60, 90, 110):
        V_H = float(np.sum(q[:H] / 60.0))
        rt_H = float(np.nanmedian(rt[H - 5:H]))
        E_pH = float(np.sum((tmp_mpa[:H] * q[:H] / 3.6 / 0.60) / 60.0))
        row[f"V_{H}"] = V_H
        row[f"rt_{H}"] = rt_H
        row[f"E_pump_{H}"] = E_pH
        row[f"V_lin_{H}"] = V_25 + max(c.q_25, 0.05) * ((H - 25.0) / 60.0)
        row[f"q_rat_{H}"] = ((V_H - V_25) / ((H - 25.0) / 60.0)) / max(c.q_25, 0.05)
        row[f"z_{H}"] = np.log(max(rt_H, 0.1) / max(c.rt_25, 0.1))
        row[f"dRt_{H}"] = rt_H - c.rt_25
    # Also store observed values at actual end (used ONLY for Keep-Actual target evaluation, never as feature!)
    row["V_act"] = float(np.sum(q / 60.0))
    row["rt_act"] = float(np.nanmedian(rt[-5:]))
    row["E_pump_act"] = float(np.sum((tmp_mpa * q / 3.6 / 0.60) / 60.0))
    h_rows.append(row)

df_a = pd.DataFrame(h_rows).sort_values("t0").reset_index(drop=True)

# Purified 15 filtration-phase features (NO dur_min, NO bw_air/bw_wat, NO dummy-variable trap!)
FEAT_A = [
    "log_rt_25", "log_dR_early", "dRt_dv_early", "dLp_dt_early",
    "q_25", "dQ_dt_early", "tmp_25", "dTMP_dt_early",
    "v_spec_25", "early_curv",
    "pacl", "spac", "o3",
    "is_PACl", "is_PACl_sPAC",
]
FEAT_A_PRETTY = [
    "ln(Rt,25m)", "Early Δln(Rt)", "Early dRt/dv", "Early dLp/dt",
    "Flow Q,25m", "Early dQ/dt", "TMP,25m", "Early dTMP/dt",
    "Early Load v25", "Early Curvature",
    "PACl Dose", "sPAC Dose", "O3 Dose",
    "Regime: PACl", "Regime: PACl+sPAC",
]

Xa_df = df_a[FEAT_A].replace([np.inf, -np.inf], np.nan).fillna(0.0)
Xa = Xa_df.values
ga = df_a["run_label"].values
gkf = GroupKFold(n_splits=6)

# Export exact 6-fold Run-Grouped CV assignment table WITH EXACT CALENDAR START-END DATES (Table S6)!
run_date_map = {}
for rl, grp in cyc.groupby("run_label"):
    d0 = grp["t0"].min().strftime("%Y-%m-%d %H:%M")
    d1 = grp["t1"].max().strftime("%Y-%m-%d %H:%M")
    run_date_map[rl] = f"{d0[:10]} to {d1[:10]}"  # Full YYYY-MM-DD (2026)

fold_rows = []
for fold_i, (tr, te) in enumerate(gkf.split(Xa, df_a["V_110"], ga), 1):
    sub_te = df_a.iloc[te]
    parts = []
    for rl, cnt in sub_te["run_label"].value_counts().items():
        parts.append(f"{rl} [{run_date_map[rl]}, n={cnt}]")
    fold_rows.append({
        "CV_Fold": f"Fold {fold_i}",
        "N_TaskA_Cycles": int(len(te)),
        "Regimes_Included": ", ".join(sorted(sub_te["proc"].unique())),
        "Held_Out_Operating_Runs_with_Dates": "; ".join(parts),
    })
pd.DataFrame(fold_rows).to_csv(os.path.join(TBL_OUT, "Table_S2_CV_Fold_Assignment.csv"), index=False, encoding="utf-8-sig")

# Strictly Run-Grouped Chronological Future Holdout (latest 2 COMPLETE runs per regime; n=52/158)
run_starts = df_a.groupby(["proc", "run_label"])["t0"].min().reset_index().sort_values(["proc", "t0"])
chrono_test_runs = set()
for proc, grp in run_starts.groupby("proc"):
    chrono_test_runs.update(grp["run_label"].iloc[-2:].tolist())
tr_ch_mask = ~df_a["run_label"].isin(chrono_test_runs)
te_ch_mask = df_a["run_label"].isin(chrono_test_runs)

# ==============================================================================
# 2. COMPLETE 6 BASE LEARNERS x ALL PARADIGMS BENCHMARK (TASK A1 & TASK A2)
# ==============================================================================
def make_learners(seed=42):
    return [
        ("Ridge", lambda: Pipeline([("sc", StandardScaler()), ("m", Ridge(alpha=20.0))])),
        ("Huber", lambda: Pipeline([("sc", StandardScaler()), ("m", HuberRegressor(alpha=20.0, max_iter=500))])),
        ("RF",    lambda: RandomForestRegressor(n_estimators=300, max_depth=8, min_samples_leaf=3, random_state=seed)),
        ("ET",    lambda: ExtraTreesRegressor(n_estimators=350, max_depth=9, min_samples_leaf=2, random_state=seed)),
        ("HGBR",  lambda: HistGradientBoostingRegressor(max_iter=150, max_depth=4, learning_rate=0.04, min_samples_leaf=6, l2_regularization=2.0, random_state=seed)),
        ("GPR",   lambda: Pipeline([("sc", StandardScaler()), ("m", GaussianProcessRegressor(kernel=ConstantKernel(1.0)*Matern(length_scale=3.0, nu=1.5)+WhiteKernel(0.05), n_restarts_optimizer=3, random_state=seed, normalize_y=True))])),
    ]


def fit_predict_1d(mfn, lname, Xtr, ytr, Xte):
    mdl = mfn()
    mdl.fit(Xtr, ytr)
    if lname == "GPR":
        pm, ps = mdl.named_steps["m"].predict(mdl.named_steps["sc"].transform(Xte), return_std=True)
        return pm, ps, mdl
    return mdl.predict(Xte), None, mdl


v110_true = df_a["V_110"].values
rt110_true = df_a["rt_110"].values
rt25 = df_a["rt_25"].values
V25 = df_a["V_25"].values
q25 = df_a["q_25"].values
rem110_h = 85.0 / 60.0

full_matrix_rows = []
oof_a_store = pd.DataFrame({
    "seg_id": df_a["seg_id"], "proc": df_a["proc"], "stage": df_a["stage"],
    "run_label": df_a["run_label"], "V_110_true": v110_true, "rt_110_true": rt110_true,
    "V_base_lin": df_a["V_lin_110"].values, "rt_base_25": rt25,
})

# Physics baselines
full_matrix_rows.append({
    "Task": "A1_Horizon_V110 (m3)", "Validation": "6-Fold Run-Grouped CV",
    "Paradigm": "Physics", "Base_Learner": "Const-Flow", "Model": "Physics Const-Flow Extrapolation",
    "R2": r2_score(v110_true, df_a["V_lin_110"]), "Log_R2": np.nan,
    "RMSE": root_mean_squared_error(v110_true, df_a["V_lin_110"]),
    "MAE": mean_absolute_error(v110_true, df_a["V_lin_110"]),
    "PICP95_pct": np.nan, "NMPIW_pct": np.nan, "Med_RelWidth_pct": np.nan,
})
full_matrix_rows.append({
    "Task": "A2_Horizon_Rt110 (10^12 m-1)", "Validation": "6-Fold Run-Grouped CV",
    "Paradigm": "Physics", "Base_Learner": "Persistence", "Model": "Persistence at 25 min",
    "R2": r2_score(rt110_true, rt25), "Log_R2": r2_score(np.log(rt110_true), np.log(rt25)),
    "RMSE": root_mean_squared_error(rt110_true, rt25),
    "MAE": mean_absolute_error(rt110_true, rt25),
    "PICP95_pct": np.nan, "NMPIW_pct": np.nan, "Med_RelWidth_pct": np.nan,
})

# Store SHAP arrays from PRIMARY BEST MODELS (SA-MRML-ET & Direct-ET)!
shap_a1_sarm_et = np.zeros_like(Xa)
shap_a1_dir_et  = np.zeros_like(Xa)
shap_a2_sarm_et = np.zeros_like(Xa)
shap_a2_dir_et  = np.zeros_like(Xa)
shap_a2_sarm_et_inter = []

# Cross-conformal intervals for SA-MRML-ET (Task A2) & Direct-ET (Task A1)
oof_a2_et_z_hat = np.zeros_like(rt110_true)
oof_a2_et_cp_lo = np.zeros_like(rt110_true)
oof_a2_et_cp_hi = np.zeros_like(rt110_true)

# Task A1: 6 learners x {Direct, SA-ARML, SA-MRML}
for paradigm in ["Direct", "SA-ARML", "SA-MRML"]:
    for lname, mfn in make_learners(42):
        oof_v = np.zeros_like(v110_true)
        oof_lo, oof_hi = np.full_like(v110_true, np.nan), np.full_like(v110_true, np.nan)
        for tr, te in gkf.split(Xa, v110_true, ga):
            if paradigm == "Direct":
                pm, ps, mdl = fit_predict_1d(mfn, lname, Xa[tr], v110_true[tr], Xa[te])
                oof_v[te] = pm
                if ps is not None:
                    oof_lo[te], oof_hi[te] = pm - 1.96 * ps, pm + 1.96 * ps
                if lname == "ET":
                    shap_a1_dir_et[te] = shap.TreeExplainer(mdl).shap_values(Xa[te])
            elif paradigm == "SA-ARML":
                ytr = v110_true[tr] - V25[tr]
                pm, ps, mdl = fit_predict_1d(mfn, lname, Xa[tr], ytr, Xa[te])
                oof_v[te] = V25[te] + pm
                if ps is not None:
                    oof_lo[te], oof_hi[te] = V25[te] + pm - 1.96 * ps, V25[te] + pm + 1.96 * ps
            else:  # SA-MRML
                ytr = df_a["q_rat_110"].values[tr]
                pm, ps, mdl = fit_predict_1d(mfn, lname, Xa[tr], ytr, Xa[te])
                oof_v[te] = V25[te] + np.clip(q25[te] * pm, 0.05, None) * rem110_h
                if ps is not None:
                    oof_lo[te] = V25[te] + np.clip(q25[te] * (pm - 1.96 * ps), 0.02, None) * rem110_h
                    oof_hi[te] = V25[te] + np.clip(q25[te] * (pm + 1.96 * ps), 0.05, None) * rem110_h
                if lname == "ET":
                    shap_a1_sarm_et[te] = shap.TreeExplainer(mdl).shap_values(Xa[te])

        pv, nv, rv = uq_metrics(v110_true, oof_lo, oof_hi) if lname == "GPR" else (np.nan, np.nan, np.nan)
        mname = f"{paradigm}-{lname}" + (" (+UQ)" if lname == "GPR" else "")
        oof_a_store[f"V_{paradigm}-{lname}"] = oof_v
        if lname == "GPR":
            oof_a_store[f"V_{paradigm}-{lname}_lo"] = oof_lo
            oof_a_store[f"V_{paradigm}-{lname}_hi"] = oof_hi
        full_matrix_rows.append({
            "Task": "A1_Horizon_V110 (m3)", "Validation": "6-Fold Run-Grouped CV",
            "Paradigm": paradigm, "Base_Learner": lname, "Model": mname,
            "R2": r2_score(v110_true, oof_v), "Log_R2": np.nan,
            "RMSE": root_mean_squared_error(v110_true, oof_v),
            "MAE": mean_absolute_error(v110_true, oof_v),
            "PICP95_pct": pv, "NMPIW_pct": nv, "Med_RelWidth_pct": rv,
        })

# Task A2: 6 learners x {Direct-Native, Direct-Log, SA-ARML, SA-MRML}
for paradigm in ["Direct-Native", "Direct-Log", "SA-ARML", "SA-MRML"]:
    for lname, mfn in make_learners(42):
        oof_r = np.zeros_like(rt110_true)
        oof_lo, oof_hi = np.full_like(rt110_true, np.nan), np.full_like(rt110_true, np.nan)
        # For SA-MRML-ET cross-conformal: compute inner fold OOF log-residual quantile strictly inside each training fold!
        for tr, te in gkf.split(Xa, rt110_true, ga):
            if paradigm == "Direct-Native":
                pm, ps, mdl = fit_predict_1d(mfn, lname, Xa[tr], rt110_true[tr], Xa[te])
                oof_r[te] = np.clip(pm, 0.2, None)
                if ps is not None:
                    oof_lo[te], oof_hi[te] = np.clip(pm - 1.96 * ps, 0.1, None), pm + 1.96 * ps
            elif paradigm == "Direct-Log":
                pm, ps, mdl = fit_predict_1d(mfn, lname, Xa[tr], np.log(rt110_true[tr]), Xa[te])
                oof_r[te] = np.exp(np.clip(pm, -1.0, 5.0))
                if ps is not None:
                    oof_lo[te], oof_hi[te] = np.exp(np.clip(pm - 1.96 * ps, -2.0, 5.0)), np.exp(np.clip(pm + 1.96 * ps, -1.0, 5.5))
                if lname == "ET":
                    shap_a2_dir_et[te] = shap.TreeExplainer(mdl).shap_values(Xa[te])
            elif paradigm == "SA-ARML":
                ytr = df_a["dRt_110"].values[tr]
                pm, ps, mdl = fit_predict_1d(mfn, lname, Xa[tr], ytr, Xa[te])
                oof_r[te] = np.clip(rt25[te] + pm, 0.2, None)
                if ps is not None:
                    oof_lo[te], oof_hi[te] = np.clip(rt25[te] + pm - 1.96 * ps, 0.1, None), rt25[te] + pm + 1.96 * ps
            else:  # SA-MRML
                ytr = df_a["z_110"].values[tr]
                pm, ps, mdl = fit_predict_1d(mfn, lname, Xa[tr], ytr, Xa[te])
                oof_r[te] = rt25[te] * np.exp(np.clip(pm, -1.0, 2.5))
                if ps is not None:
                    oof_lo[te] = rt25[te] * np.exp(np.clip(pm - 1.96 * ps, -1.5, 3.0))
                    oof_hi[te] = rt25[te] * np.exp(np.clip(pm + 1.96 * ps, -1.0, 3.5))
                if lname == "ET":
                    oof_a2_et_z_hat[te] = pm
                    expl = shap.TreeExplainer(mdl, feature_perturbation="tree_path_dependent")
                    shap_a2_sarm_et[te] = expl.shap_values(Xa[te])
                    shap_a2_sarm_et_inter.append(expl.shap_interaction_values(Xa[te]))
                    # Leak-free inner 5-fold GroupKFold conformal calibration strictly on Xa[tr]
                    in_gkf = GroupKFold(n_splits=5)
                    in_res = np.zeros(len(tr))
                    for itr, ite in in_gkf.split(Xa[tr], ytr, ga[tr]):
                        im = mfn().fit(Xa[tr][itr], ytr[itr])
                        in_res[ite] = np.abs(ytr[ite] - im.predict(Xa[tr][ite]))
                    q95 = float(np.quantile(in_res, min(1.0, np.ceil(0.95 * (len(tr) + 1)) / len(tr))))
                    oof_a2_et_cp_lo[te] = rt25[te] * np.exp(np.clip(pm - q95, -1.5, 3.0))
                    oof_a2_et_cp_hi[te] = rt25[te] * np.exp(np.clip(pm + q95, -1.0, 3.5))

        if lname == "GPR":
            pr, nr, rr = uq_metrics(rt110_true, oof_lo, oof_hi)
            mname = f"{paradigm}-{lname} (+UQ)"
        elif paradigm == "SA-MRML" and lname == "ET":
            pr, nr, rr = uq_metrics(rt110_true, oof_a2_et_cp_lo, oof_a2_et_cp_hi)
            mname = "SA-MRML-ET (+CP)"
            oof_a_store["Rt_SA-MRML-ET_cp_lo"] = oof_a2_et_cp_lo
            oof_a_store["Rt_SA-MRML-ET_cp_hi"] = oof_a2_et_cp_hi
        else:
            pr, nr, rr = np.nan, np.nan, np.nan
            mname = f"{paradigm}-{lname}"

        oof_a_store[f"Rt_{paradigm}-{lname}"] = oof_r
        if lname == "GPR":
            oof_a_store[f"Rt_{paradigm}-{lname}_lo"] = oof_lo
            oof_a_store[f"Rt_{paradigm}-{lname}_hi"] = oof_hi
        full_matrix_rows.append({
            "Task": "A2_Horizon_Rt110 (10^12 m-1)", "Validation": "6-Fold Run-Grouped CV",
            "Paradigm": paradigm, "Base_Learner": lname, "Model": mname,
            "R2": r2_score(rt110_true, oof_r), "Log_R2": r2_score(np.log(rt110_true), np.log(oof_r)),
            "RMSE": root_mean_squared_error(rt110_true, oof_r),
            "MAE": mean_absolute_error(rt110_true, oof_r),
            "PICP95_pct": pr, "NMPIW_pct": nr, "Med_RelWidth_pct": rr,
        })

# 6-Run Chronological Future Holdout (n=52/158, complete runs) — unified with SA-ARML-ET Task A1 champion!
tr_c, te_c = np.where(tr_ch_mask)[0], np.where(te_ch_mask)[0]
for paradigm, lname, mfn in [
    ("Direct",        "ET",  make_learners(42)[3][1]),
    ("Direct",        "GPR", make_learners(42)[5][1]),
    ("SA-ARML",       "ET",  make_learners(42)[3][1]),
    ("SA-ARML",       "GPR", make_learners(42)[5][1]),
    ("SA-MRML",       "RF",  make_learners(42)[2][1]),
    ("SA-MRML",       "ET",  make_learners(42)[3][1]),
    ("SA-MRML",       "GPR", make_learners(42)[5][1]),
]:
    if paradigm == "Direct":
        pm, ps, _ = fit_predict_1d(mfn, lname, Xa[tr_c], v110_true[tr_c], Xa[te_c])
        pv, nv, rv = uq_metrics(v110_true[te_c], pm - 1.96*ps, pm + 1.96*ps) if ps is not None else (np.nan, np.nan, np.nan)
        pred_v = pm
    elif paradigm == "SA-ARML":
        pm, ps, _ = fit_predict_1d(mfn, lname, Xa[tr_c], v110_true[tr_c] - V25[tr_c], Xa[te_c])
        pred_v = V25[te_c] + pm
        pv, nv, rv = uq_metrics(v110_true[te_c], pred_v - 1.96*ps, pred_v + 1.96*ps) if ps is not None else (np.nan, np.nan, np.nan)
    else:
        pm, ps, _ = fit_predict_1d(mfn, lname, Xa[tr_c], df_a["q_rat_110"].values[tr_c], Xa[te_c])
        pred_v = V25[te_c] + np.clip(q25[te_c] * pm, 0.05, None) * rem110_h
        if ps is not None:
            pv, nv, rv = uq_metrics(v110_true[te_c], V25[te_c]+np.clip(q25[te_c]*(pm-1.96*ps),0.02,None)*rem110_h, V25[te_c]+np.clip(q25[te_c]*(pm+1.96*ps),0.05,None)*rem110_h)
        else:
            pv = nv = rv = np.nan
    full_matrix_rows.append({
        "Task": "A1_Horizon_V110 (m3)", "Validation": "Run-Grouped Chrono Future Holdout",
        "Paradigm": paradigm, "Base_Learner": lname, "Model": f"{paradigm}-{lname}" + (" (+UQ)" if lname=="GPR" else ""),
        "R2": r2_score(v110_true[te_c], pred_v), "Log_R2": np.nan,
        "RMSE": root_mean_squared_error(v110_true[te_c], pred_v), "MAE": mean_absolute_error(v110_true[te_c], pred_v),
        "PICP95_pct": pv, "NMPIW_pct": nv, "Med_RelWidth_pct": rv,
    })

for paradigm, lname, mfn in [
    ("Direct-Log", "ET",  make_learners(42)[3][1]),
    ("Direct-Log", "GPR", make_learners(42)[5][1]),
    ("SA-ARML",    "ET",  make_learners(42)[3][1]),
    ("SA-MRML",    "RF",  make_learners(42)[2][1]),
    ("SA-MRML",    "ET",  make_learners(42)[3][1]),
    ("SA-MRML",    "GPR", make_learners(42)[5][1]),
]:
    if paradigm == "Direct-Log":
        pm, ps, _ = fit_predict_1d(mfn, lname, Xa[tr_c], np.log(rt110_true[tr_c]), Xa[te_c])
        pred_r = np.exp(pm)
        pr, nr, rr = uq_metrics(rt110_true[te_c], np.exp(pm-1.96*ps), np.exp(pm+1.96*ps)) if ps is not None else (np.nan, np.nan, np.nan)
    elif paradigm == "SA-ARML":
        pm, ps, _ = fit_predict_1d(mfn, lname, Xa[tr_c], df_a["dRt_110"].values[tr_c], Xa[te_c])
        pred_r = np.clip(rt25[te_c] + pm, 0.2, None)
        pr = nr = rr = np.nan
    else:
        pm, ps, _ = fit_predict_1d(mfn, lname, Xa[tr_c], df_a["z_110"].values[tr_c], Xa[te_c])
        pred_r = rt25[te_c] * np.exp(np.clip(pm, -1.0, 2.5))
        if ps is not None:
            pr, nr, rr = uq_metrics(rt110_true[te_c], rt25[te_c]*np.exp(np.clip(pm-1.96*ps,-1.5,3.0)), rt25[te_c]*np.exp(np.clip(pm+1.96*ps,-1.0,3.5)))
        else:
            pr = nr = rr = np.nan
    full_matrix_rows.append({
        "Task": "A2_Horizon_Rt110 (10^12 m-1)", "Validation": "Run-Grouped Chrono Future Holdout",
        "Paradigm": paradigm, "Base_Learner": lname, "Model": f"{paradigm}-{lname}" + (" (+UQ)" if lname=="GPR" else ""),
        "R2": r2_score(rt110_true[te_c], pred_r), "Log_R2": r2_score(np.log(rt110_true[te_c]), np.log(pred_r)),
        "RMSE": root_mean_squared_error(rt110_true[te_c], pred_r), "MAE": mean_absolute_error(rt110_true[te_c], pred_r),
        "PICP95_pct": pr, "NMPIW_pct": nr, "Med_RelWidth_pct": rr,
    })

oof_a_store.to_csv(os.path.join(DATA_OUT, "oof_taskA_cycles.csv"), index=False, encoding="utf-8-sig")

# ==============================================================================
# 3. MULTI-HORIZON OOF FORECASTS (H = 60, 90, 110 + Keep-Actual cyc_set) + E_pump ACCURACY
# ==============================================================================
mh_df = df_a[[
    "seg_id", "proc", "stage", "run_label", "dur_min", "cyc_set",
    "V_25", "q_25", "rt_25",
    "V_60", "V_90", "V_110", "rt_60", "rt_90", "rt_110",
    "E_pump_60", "E_pump_90", "E_pump_110",
    "V_act", "rt_act", "E_pump_act"
]].copy()

mh_audit_rows = []
for H in (60, 90, 110):
    rem_h = (H - 25.0) / 60.0
    ov = np.zeros(len(df_a)); or_ = np.zeros(len(df_a)); oe = np.zeros(len(df_a))
    for tr, te in gkf.split(Xa, df_a[f"V_{H}"], ga):
        # V_hat via unified Task A1 champion SA-ARML-ET (additive anchor V_25 + g(X_A))!
        mv = ExtraTreesRegressor(n_estimators=350, max_depth=9, min_samples_leaf=2, random_state=42).fit(Xa[tr], df_a[f"V_{H}"].values[tr] - V25[tr])
        ov[te] = np.clip(V25[te] + mv.predict(Xa[te]), 0.1, None)
        # Rt_hat via unified Task A2 champion SA-MRML-ET (multiplicative anchor Rt_25 * exp(h(X_A)))!
        mr = ExtraTreesRegressor(n_estimators=350, max_depth=9, min_samples_leaf=2, random_state=42).fit(Xa[tr], df_a[f"z_{H}"].values[tr])
        or_[te] = rt25[te] * np.exp(np.clip(mr.predict(Xa[te]), -1.0, 2.5))
        # E_pump_hat = V_hat * e_spec_hat, where e_spec = E_pump / V is anchored by specific pumping work (kWh/m^3)
        y_es = df_a[f"E_pump_{H}"].values[tr] / np.clip(df_a[f"V_{H}"].values[tr], 0.1, None)
        me = ExtraTreesRegressor(n_estimators=350, max_depth=9, min_samples_leaf=2, random_state=42).fit(Xa[tr], y_es)
        oe[te] = np.clip(me.predict(Xa[te]), 0.01, None) * ov[te]
    mh_df[f"V_hat_{H}"] = ov
    mh_df[f"rt_hat_{H}"] = or_
    mh_df[f"E_pump_hat_{H}"] = oe
    for tlbl, yt, yp in [
        (f"V_{H} (m3) [SA-ARML-ET]", df_a[f"V_{H}"].values, ov),
        (f"Rt_{H} (10^12 m-1) [SA-MRML-ET]", df_a[f"rt_{H}"].values, or_),
        (f"E_pump_{H} (kWh) [V_hat * e_spec_ET]", df_a[f"E_pump_{H}"].values, oe),
    ]:
        mh_audit_rows.append({
            "Audit_Block": f"Multi-Horizon H={H} min (6-Fold CV, n=158)",
            "Target_Model": tlbl,
            "R2": round(r2_score(yt, yp), 3),
            "RMSE": round(root_mean_squared_error(yt, yp), 4),
            "MAE": round(mean_absolute_error(yt, yp), 4),
        })

# A priori Keep-Set (continue to planned cyc_set in {120, 180} min, strictly using a priori cyc_set feature — ZERO dur_min leak!)
Xa_set = np.column_stack([Xa, df_a["cyc_set"].values / 60.0])
ov_set = np.zeros(len(df_a)); or_set = np.zeros(len(df_a)); oe_set = np.zeros(len(df_a))
z_act = np.log(np.clip(df_a["rt_act"].values, 0.1, None) / np.clip(rt25, 0.1, None))
for tr, te in gkf.split(Xa_set, df_a["V_act"], ga):
    mv = ExtraTreesRegressor(n_estimators=350, max_depth=9, min_samples_leaf=2, random_state=42).fit(Xa_set[tr], df_a["V_act"].values[tr] - V25[tr])
    ov_set[te] = np.clip(V25[te] + mv.predict(Xa_set[te]), 0.1, None)
    mr = ExtraTreesRegressor(n_estimators=350, max_depth=9, min_samples_leaf=2, random_state=42).fit(Xa_set[tr], z_act[tr])
    or_set[te] = rt25[te] * np.exp(np.clip(mr.predict(Xa_set[te]), -1.0, 2.5))
    y_es = df_a["E_pump_act"].values[tr] / np.clip(df_a["V_act"].values[tr], 0.1, None)
    me = ExtraTreesRegressor(n_estimators=350, max_depth=9, min_samples_leaf=2, random_state=42).fit(Xa_set[tr], y_es)
    oe_set[te] = np.clip(me.predict(Xa_set[te]), 0.01, None) * ov_set[te]
mh_df["V_hat_set"] = ov_set
mh_df["rt_hat_set"] = or_set
mh_df["E_pump_hat_set"] = oe_set
mh_audit_rows.append({
    "Audit_Block": "Keep-Set Horizon (cyc_set in {120,180}, a priori, n=158)",
    "Target_Model": "Rt_set (10^12 m-1) [SA-MRML-ET + cyc_set]",
    "R2": round(r2_score(df_a["rt_act"].values, or_set), 3),
    "RMSE": round(root_mean_squared_error(df_a["rt_act"].values, or_set), 4),
    "MAE": round(mean_absolute_error(df_a["rt_act"].values, or_set), 4),
})
mh_df.to_csv(os.path.join(DATA_OUT, "oof_multih_158.csv"), index=False, encoding="utf-8-sig")

# ==============================================================================
# 4. TASK B: STRICTLY PRE-BACKWASH COMPLETE 6 x 4 BENCHMARK (n = 148)
# ==============================================================================
bw["is_PACl"] = (bw["proc"] == "PAC").astype(float)
bw["is_PACl_sPAC"] = (bw["proc"] == "PAC+sPAC").astype(float)
bw["log_rt1_init"] = np.log(np.clip(bw["rt1_init"], 0.1, None))
bw["log_fouling_ratio"] = np.log(np.clip(bw["rt1_end"], 0.1, None) / np.clip(bw["rt1_init"], 0.1, None))
bw["z_irr"] = np.log(np.clip(bw["rt2_init"], 0.1, None) / np.clip(bw["rt1_init"], 0.1, None))
bw_v = bw[(bw["rt1_init"] > 0.5) & (bw["rt2_init"] > 0.5)].copy().reset_index(drop=True)

# 14 strictly pre-backwash, non-collinear features (NO dummy trap, NO downtime/neg-TMP/lag-1 shared noise)
FEAT_B = [
    "log_rt1_init", "log_fouling_ratio", "dur1_min", "v1_Lm2",
    "tmp1_end", "q1_end", "dRt_dv_early1",
    "bw_air", "bw_wat", "pacl", "spac", "o3",
    "is_PACl", "is_PACl_sPAC",
]
Xb_df = bw_v[FEAT_B].replace([np.inf, -np.inf], np.nan).fillna(0.0)
Xb = Xb_df.values
gb = bw_v["run_label"].values
rt1_i, rt1_e = bw_v["rt1_init"].values, bw_v["rt1_end"].values
rt2_true, rrev_true, drop_true, z_true = bw_v["rt2_init"].values, bw_v["R_rev"].values, bw_v["Res_drop_frac"].values, bw_v["z_irr"].values

# Export complete VIF table for Task A (15 features) and Task B (14 features) -> Table_S5
vif_rows = compute_vif_table(Xa_df, "Task A (15 filtration features)") + compute_vif_table(Xb_df, "Task B (14 pre-BW features)")
pd.DataFrame(vif_rows).to_csv(os.path.join(TBL_OUT, "Table_S5_Feature_VIF_and_Collinearity.csv"), index=False, encoding="utf-8-sig")

oof_b_store = pd.DataFrame({
    "seg1": bw_v["seg1"], "seg2": bw_v["seg2"], "proc": bw_v["proc"], "stage": bw_v["stage"],
    "run_label": bw_v["run_label"], "rt1_init": rt1_i, "rt1_end": rt1_e,
    "rt2_true": rt2_true, "R_rev_true": rrev_true, "drop_true": drop_true, "z_irr_true": z_true,
})

# Physics Zero-Drift Baseline
for tsk, yt, yp, l2 in [
    ("B1_PostBW_Rt2_init (10^12 m-1)", rt2_true, rt1_i, r2_score(np.log(rt2_true), np.log(rt1_i))),
    ("B2_Reversible_R_rev (10^12 m-1)", rrev_true, rt1_e - rt1_i, np.nan),
]:
    full_matrix_rows.append({
        "Task": tsk, "Validation": "6-Fold Run-Grouped CV",
        "Paradigm": "Physics", "Base_Learner": "Zero-Drift", "Model": "Physics Zero-Drift Baseline",
        "R2": r2_score(yt, yp), "Log_R2": l2,
        "RMSE": root_mean_squared_error(yt, yp), "MAE": mean_absolute_error(yt, yp),
        "PICP95_pct": np.nan, "NMPIW_pct": np.nan, "Med_RelWidth_pct": np.nan,
    })

for paradigm in ["Direct-Native", "Direct-Log", "SA-ARML", "SA-MRML"]:
    for lname, mfn in make_learners(42):
        oof_rt2 = np.zeros_like(rt2_true)
        oof_lo, oof_hi = np.full_like(rt2_true, np.nan), np.full_like(rt2_true, np.nan)
        for tr, te in gkf.split(Xb, z_true, gb):
            if paradigm == "Direct-Native":
                pm, ps, _ = fit_predict_1d(mfn, lname, Xb[tr], rt2_true[tr], Xb[te])
                oof_rt2[te] = np.clip(pm, 0.2, None)
                if ps is not None:
                    oof_lo[te], oof_hi[te] = np.clip(pm - 1.96*ps, 0.1, None), pm + 1.96*ps
            elif paradigm == "Direct-Log":
                pm, ps, _ = fit_predict_1d(mfn, lname, Xb[tr], np.log(rt2_true[tr]), Xb[te])
                oof_rt2[te] = np.exp(np.clip(pm, -1.0, 5.0))
                if ps is not None:
                    oof_lo[te], oof_hi[te] = np.exp(np.clip(pm - 1.96*ps, -2.0, 5.0)), np.exp(np.clip(pm + 1.96*ps, -1.0, 5.5))
            elif paradigm == "SA-ARML":
                pm, ps, _ = fit_predict_1d(mfn, lname, Xb[tr], rt2_true[tr] - rt1_i[tr], Xb[te])
                oof_rt2[te] = np.clip(rt1_i[te] + pm, 0.2, None)
                if ps is not None:
                    oof_lo[te], oof_hi[te] = np.clip(rt1_i[te] + pm - 1.96*ps, 0.1, None), rt1_i[te] + pm + 1.96*ps
            else:  # SA-MRML
                pm, ps, _ = fit_predict_1d(mfn, lname, Xb[tr], z_true[tr], Xb[te])
                oof_rt2[te] = rt1_i[te] * np.exp(np.clip(pm, -1.5, 1.5))
                if ps is not None:
                    oof_lo[te] = rt1_i[te] * np.exp(np.clip(pm - 1.96*ps, -2.0, 2.0))
                    oof_hi[te] = rt1_i[te] * np.exp(np.clip(pm + 1.96*ps, -2.0, 2.0))

        p95, nmp, mrw = uq_metrics(rt2_true, oof_lo, oof_hi) if lname == "GPR" else (np.nan, np.nan, np.nan)
        mname = f"{paradigm}-{lname}" + (" (+UQ)" if lname == "GPR" else "")
        oof_b_store[f"Rt2_{paradigm}-{lname}"] = oof_rt2
        full_matrix_rows.append({
            "Task": "B1_PostBW_Rt2_init (10^12 m-1)", "Validation": "6-Fold Run-Grouped CV",
            "Paradigm": paradigm, "Base_Learner": lname, "Model": mname,
            "R2": r2_score(rt2_true, oof_rt2), "Log_R2": r2_score(np.log(rt2_true), np.log(oof_rt2)),
            "RMSE": root_mean_squared_error(rt2_true, oof_rt2), "MAE": mean_absolute_error(rt2_true, oof_rt2),
            "PICP95_pct": p95, "NMPIW_pct": nmp, "Med_RelWidth_pct": mrw,
        })
        if paradigm == "SA-MRML" and lname in ("RF", "Huber"):
            oof_rrev = rt1_e - oof_rt2
            full_matrix_rows.append({
                "Task": "B2_Reversible_R_rev (10^12 m-1)", "Validation": "6-Fold Run-Grouped CV",
                "Paradigm": paradigm, "Base_Learner": lname, "Model": mname,
                "R2": r2_score(rrev_true, oof_rrev), "Log_R2": np.nan,
                "RMSE": root_mean_squared_error(rrev_true, oof_rrev), "MAE": mean_absolute_error(rrev_true, oof_rrev),
                "PICP95_pct": np.nan, "NMPIW_pct": np.nan, "Med_RelWidth_pct": np.nan,
            })

oof_b_store.to_csv(os.path.join(DATA_OUT, "oof_taskB_backwash.csv"), index=False, encoding="utf-8-sig")

# ==============================================================================
# 5. TRUE OOD TEST: LEAVE ALL 3 LATE-AUTUMN HARDENED O3 RUNS OUT SIMULTANEOUSLY!
# ==============================================================================
ood_a_te = (df_a["proc"] == "O3") & (df_a["stage"] == "Late")
ood_a_tr = ~ood_a_te
ood_b_te = (bw_v["proc"] == "O3") & (bw_v["stage"] == "Late")
ood_b_tr = ~ood_b_te

# Task A2 True OOD (n_test = 23 hardened late-autumn cycles)
mh_audit_rows.append({
    "Audit_Block": f"True OOD Task A2 (Leave All 3 Late-O3 Runs Out, n={int(ood_a_te.sum())})",
    "Target_Model": "Persistence at 25 min",
    "R2": round(r2_score(rt110_true[ood_a_te], rt25[ood_a_te]), 3),
    "RMSE": round(root_mean_squared_error(rt110_true[ood_a_te], rt25[ood_a_te]), 3),
    "MAE": round(mean_absolute_error(rt110_true[ood_a_te], rt25[ood_a_te]), 3),
})
for paradigm, lname, mfn in [
    ("Direct-Log", "ET", make_learners(42)[3][1]),
    ("SA-ARML",    "ET", make_learners(42)[3][1]),
    ("SA-MRML",    "ET", make_learners(42)[3][1]),
    ("SA-MRML",    "RF", make_learners(42)[2][1]),
    ("SA-MRML",    "Ridge", make_learners(42)[0][1]),
]:
    if paradigm == "Direct-Log":
        pm, _, _ = fit_predict_1d(mfn, lname, Xa[ood_a_tr], np.log(rt110_true[ood_a_tr]), Xa[ood_a_te])
        pr_ood = np.exp(pm)
    elif paradigm == "SA-ARML":
        pm, _, _ = fit_predict_1d(mfn, lname, Xa[ood_a_tr], df_a["dRt_110"].values[ood_a_tr], Xa[ood_a_te])
        pr_ood = np.clip(rt25[ood_a_te] + pm, 0.2, None)
    else:
        pm, _, _ = fit_predict_1d(mfn, lname, Xa[ood_a_tr], df_a["z_110"].values[ood_a_tr], Xa[ood_a_te])
        pr_ood = rt25[ood_a_te] * np.exp(np.clip(pm, -1.0, 2.5))
    mh_audit_rows.append({
        "Audit_Block": f"True OOD Task A2 (Leave All 3 Late-O3 Runs Out, n={int(ood_a_te.sum())})",
        "Target_Model": f"{paradigm}-{lname}",
        "R2": round(r2_score(rt110_true[ood_a_te], pr_ood), 3),
        "RMSE": round(root_mean_squared_error(rt110_true[ood_a_te], pr_ood), 3),
        "MAE": round(mean_absolute_error(rt110_true[ood_a_te], pr_ood), 3),
    })

# Task B1 True OOD (n_test = 21 hardened late-autumn transitions)
mh_audit_rows.append({
    "Audit_Block": f"True OOD Task B1 (Leave All 3 Late-O3 Runs Out, n={int(ood_b_te.sum())})",
    "Target_Model": "Physics Zero-Drift Baseline",
    "R2": round(r2_score(rt2_true[ood_b_te], rt1_i[ood_b_te]), 3),
    "RMSE": round(root_mean_squared_error(rt2_true[ood_b_te], rt1_i[ood_b_te]), 3),
    "MAE": round(mean_absolute_error(rt2_true[ood_b_te], rt1_i[ood_b_te]), 3),
})
for paradigm, lname, mfn in [
    ("Direct-Log", "RF",    make_learners(42)[2][1]),
    ("SA-ARML",    "RF",    make_learners(42)[2][1]),
    ("SA-MRML",    "RF",    make_learners(42)[2][1]),
    ("SA-MRML",    "Huber", make_learners(42)[1][1]),
]:
    if paradigm == "Direct-Log":
        pm, _, _ = fit_predict_1d(mfn, lname, Xb[ood_b_tr], np.log(rt2_true[ood_b_tr]), Xb[ood_b_te])
        pr_ood = np.exp(pm)
    elif paradigm == "SA-ARML":
        pm, _, _ = fit_predict_1d(mfn, lname, Xb[ood_b_tr], (rt2_true - rt1_i)[ood_b_tr], Xb[ood_b_te])
        pr_ood = np.clip(rt1_i[ood_b_te] + pm, 0.2, None)
    else:
        pm, _, _ = fit_predict_1d(mfn, lname, Xb[ood_b_tr], z_true[ood_b_tr], Xb[ood_b_te])
        pr_ood = rt1_i[ood_b_te] * np.exp(np.clip(pm, -1.5, 1.5))
    mh_audit_rows.append({
        "Audit_Block": f"True OOD Task B1 (Leave All 3 Late-O3 Runs Out, n={int(ood_b_te.sum())})",
        "Target_Model": f"{paradigm}-{lname}",
        "R2": round(r2_score(rt2_true[ood_b_te], pr_ood), 3),
        "RMSE": round(root_mean_squared_error(rt2_true[ood_b_te], pr_ood), 3),
        "MAE": round(mean_absolute_error(rt2_true[ood_b_te], pr_ood), 3),
    })

mh_audit_df = pd.DataFrame(mh_audit_rows)
mh_audit_df.to_csv(os.path.join(TBL_OUT, "Table_S7_MultiHorizon_and_OOD_Audit.csv"), index=False, encoding="utf-8-sig")

# ==============================================================================
# 6. RUN-CLUSTERED + CYCLE WILCOXON TESTS WITH HOLM-BONFERRONI (Table S8)
#    Standard signed Delta_MAE_pct = 100 * (MAE_A - MAE_B) / MAE_B (negative = better!)
# ==============================================================================
w_specs = [
    ("A1_Horizon_V110",  "SA-ARML-ET", "Physics Const-Flow", v110_true, oof_a_store, "V_SA-ARML-ET",     "V_base_lin"),
    ("A1_Horizon_V110",  "Direct-ET",  "Physics Const-Flow", v110_true, oof_a_store, "V_Direct-ET",      "V_base_lin"),
    ("A1_Horizon_V110",  "SA-ARML-ET", "Direct-ET",          v110_true, oof_a_store, "V_SA-ARML-ET",     "V_Direct-ET"),
    ("A1_Horizon_V110",  "SA-ARML-ET", "SA-MRML-ET",         v110_true, oof_a_store, "V_SA-ARML-ET",     "V_SA-MRML-ET"),
    ("A2_Horizon_Rt110", "SA-MRML-ET", "Persistence at 25m", rt110_true, oof_a_store, "Rt_SA-MRML-ET",   "rt_base_25"),
    ("A2_Horizon_Rt110", "SA-MRML-ET", "Direct-Log-ET",      rt110_true, oof_a_store, "Rt_SA-MRML-ET",   "Rt_Direct-Log-ET"),
    ("A2_Horizon_Rt110", "SA-MRML-ET", "SA-ARML-ET",         rt110_true, oof_a_store, "Rt_SA-MRML-ET",   "Rt_SA-ARML-ET"),
    ("A2_Horizon_Rt110", "SA-MRML-RF", "Direct-Log-RF",      rt110_true, oof_a_store, "Rt_SA-MRML-RF",   "Rt_Direct-Log-RF"),
    ("B1_PostBW_Rt2",    "SA-MRML-RF", "Direct-Log-RF",      rt2_true,   oof_b_store, "Rt2_SA-MRML-RF",  "Rt2_Direct-Log-RF"),
    ("B1_PostBW_Rt2",    "SA-MRML-RF", "Direct-Log-HGBR",    rt2_true,   oof_b_store, "Rt2_SA-MRML-RF",  "Rt2_Direct-Log-HGBR"),
    ("B1_PostBW_Rt2",    "SA-MRML-RF", "Direct-Log-GPR",     rt2_true,   oof_b_store, "Rt2_SA-MRML-RF",  "Rt2_Direct-Log-GPR"),
    ("B1_PostBW_Rt2",    "SA-ARML-RF", "Zero-Drift Baseline",rt2_true,   oof_b_store, "Rt2_SA-ARML-RF",  "rt1_init"),
    ("B1_PostBW_Rt2",    "SA-MRML-RF", "Zero-Drift Baseline",rt2_true,   oof_b_store, "Rt2_SA-MRML-RF",  "rt1_init"),
]

w_rows = []
for tsk, ma, mb, yt, st_df, ca, cb in w_specs:
    ea = np.abs(yt - st_df[ca].values)
    eb = np.abs(yt - st_df[cb].values)
    _, p_cyc = wilcoxon(ea, eb, alternative="two-sided")
    tmp = pd.DataFrame({"run": st_df["run_label"].values, "ea": ea, "eb": eb}).groupby("run").mean()
    stat_r, p_run = wilcoxon(tmp["ea"].values, tmp["eb"].values, alternative="two-sided")
    w_rows.append({
        "Task": tsk, "Model_A": ma, "Model_B": mb,
        "MAE_A": round(float(ea.mean()), 3), "MAE_B": round(float(eb.mean()), 3),
        "Delta_MAE_pct": round(100.0 * (ea.mean() - eb.mean()) / eb.mean(), 1),
        "N_Runs": int(len(tmp)), "RunCluster_W": float(stat_r),
        "RunCluster_p_raw": float(p_run), "Cycle_p_raw": float(p_cyc),
    })

w_df = pd.DataFrame(w_rows)
w_df["RunCluster_p_Holm"] = holm_bonferroni(w_df["RunCluster_p_raw"].values)
w_df["Cycle_p_Holm"] = holm_bonferroni(w_df["Cycle_p_raw"].values)
w_df.to_csv(os.path.join(TBL_OUT, "Table_S8_Wilcoxon_Significance_Tests.csv"), index=False, encoding="utf-8-sig")

# ==============================================================================
# 7. 13-FEATURE DOSE-ONLY TREESHAP COLLINEARITY SENSITIVITY CHECK (Table S9)
#    Drops redundant regime dummies (is_PACl, is_PACl_sPAC) because (pacl, spac, o3)
#    already uniquely encodes all three pretreatment regimes!
# ==============================================================================
idx_13 = [i for i, f in enumerate(FEAT_A) if f not in ("is_PACl", "is_PACl_sPAC")]
Xa13 = Xa[:, idx_13]
names_13 = [FEAT_A_PRETTY[i] for i in idx_13]
oof_r_13 = np.zeros_like(rt110_true)
shap_a2_13 = np.zeros_like(Xa13)
inter_a2_13 = []
for tr, te in gkf.split(Xa13, rt110_true, ga):
    ytr = df_a["z_110"].values[tr]
    m13 = ExtraTreesRegressor(n_estimators=350, max_depth=9, min_samples_leaf=2, random_state=42).fit(Xa13[tr], ytr)
    oof_r_13[te] = rt25[te] * np.exp(np.clip(m13.predict(Xa13[te]), -1.0, 2.5))
    ex13 = shap.TreeExplainer(m13, feature_perturbation="tree_path_dependent")
    shap_a2_13[te] = ex13.shap_values(Xa13[te])
    inter_a2_13.append(ex13.shap_interaction_values(Xa13[te]))
inter_13_mean = np.mean(np.abs(np.concatenate(inter_a2_13, axis=0)), axis=0)
imp_15 = np.mean(np.abs(shap_a2_sarm_et), axis=0)
imp_13 = np.mean(np.abs(shap_a2_13), axis=0)
rho_15_13, _ = spearmanr(imp_15[idx_13], imp_13)

# Extract top-5 off-diagonal interactions for 15-feat vs 13-feat
inter_15_mean = np.mean(np.abs(np.concatenate(shap_a2_sarm_et_inter, axis=0)), axis=0)
def top_offdiag(mat, nms, k=3):
    pairs = []
    for i in range(len(nms)):
        for j in range(i + 1, len(nms)):
            pairs.append((float(mat[i, j]), f"{nms[i]} x {nms[j]}"))
    pairs.sort(reverse=True)
    return "; ".join([f"{lbl} ({v*1000:.2f}e-3)" for v, lbl in pairs[:k]])

s9_rows = []
for rank_13, ii in enumerate(np.argsort(imp_13)[::-1], 1):
    orig_i = idx_13[ii]
    rank_15 = int(np.where(np.argsort(imp_15)[::-1] == orig_i)[0][0]) + 1
    s9_rows.append({
        "Feature": names_13[ii],
        "Rank_15Feat": rank_15,
        "MeanAbsSHAP_15Feat_e3": round(float(imp_15[orig_i]) * 1000.0, 2),
        "Rank_13Feat_DoseOnly": rank_13,
        "MeanAbsSHAP_13Feat_e3": round(float(imp_13[ii]) * 1000.0, 2),
        "Notes": (
            f"15-feat CV R2={r2_score(rt110_true, oof_a_store['Rt_SA-MRML-ET']):.3f}, MAE={mean_absolute_error(rt110_true, oof_a_store['Rt_SA-MRML-ET']):.3f} | "
            f"13-feat CV R2={r2_score(rt110_true, oof_r_13):.3f}, MAE={mean_absolute_error(rt110_true, oof_r_13):.3f} | "
            f"Spearman rho={rho_15_13:.3f}"
        ) if rank_13 == 1 else (
            f"Top-3 off-diag (15-feat): {top_offdiag(inter_15_mean, FEAT_A_PRETTY)}" if rank_13 == 2 else (
                f"Top-3 off-diag (13-feat): {top_offdiag(inter_13_mean, names_13)}" if rank_13 == 3 else ""
            )
        ),
    })
pd.DataFrame(s9_rows).to_csv(os.path.join(TBL_OUT, "Table_S9_SHAP_DoseOnly_Sensitivity.csv"), index=False, encoding="utf-8-sig")
print(f"\n=== [SHAP 13-FEAT DOSE-ONLY SENSITIVITY (Table S9)] ===")
print(f"  13-feat SA-MRML-ET CV R2={r2_score(rt110_true, oof_r_13):.3f}, MAE={mean_absolute_error(rt110_true, oof_r_13):.3f}, Spearman rho={rho_15_13:.3f}")
print(f"  Top-3 off-diag (15-feat): {top_offdiag(inter_15_mean, FEAT_A_PRETTY)}")
print(f"  Top-3 off-diag (13-feat): {top_offdiag(inter_13_mean, names_13)}")

# Save FULL benchmark matrix (Table S6) AND curated Table 3 (strictly identical rounded numbers!)
full_df = pd.DataFrame(full_matrix_rows)
full_df.to_csv(os.path.join(TBL_OUT, "Table_S6_Full_ML_Benchmark_Matrix.csv"), index=False, encoding="utf-8-sig")
full_df.to_csv(os.path.join(TBL_OUT, "Table_3_LeakFree_PGML_Performance.csv"), index=False, encoding="utf-8-sig")

# Save OOF TreeSHAP results from PRIMARY RECOMMENDED ET MODELS + Direct-ET consistency check!
shap_inter_arr = np.concatenate(shap_a2_sarm_et_inter, axis=0)
mean_abs_inter = np.mean(np.abs(shap_inter_arr), axis=0)
np.savez_compressed(
    os.path.join(DATA_OUT, "shap_oof_results.npz"),
    feat_a_names=np.array(FEAT_A_PRETTY),
    Xa=Xa,
    proc_a=df_a["proc"].values,
    stage_a=df_a["stage"].values,
    seg_id_a=df_a["seg_id"].values,
    shap_a_v=shap_a1_sarm_et,
    shap_a_v_direct=shap_a1_dir_et,
    shap_a_r=shap_a2_sarm_et,
    shap_a_r_direct=shap_a2_dir_et,
    shap_a_r_inter_mean=mean_abs_inter,
)

# Print full diagnostics
print("\n=== [1] KEY 6-FOLD CV & CHRONO BENCHMARK (15 PURE FILTRATION FEATURES) ===")
for tsk in ["A1_Horizon_V110 (m3)", "A2_Horizon_Rt110 (10^12 m-1)", "B1_PostBW_Rt2_init (10^12 m-1)"]:
    print(f"\n--- {tsk} ---")
    sub = full_df[(full_df["Task"] == tsk) & (full_df["Validation"] == "6-Fold Run-Grouped CV")]
    print(sub[["Model", "R2", "Log_R2", "RMSE", "MAE", "PICP95_pct", "NMPIW_pct", "Med_RelWidth_pct"]].to_string(index=False))

print("\n--- 6-Run Chrono Future Holdout (n=52) ---")
print(full_df[full_df["Validation"] == "Run-Grouped Chrono Future Holdout"][["Task", "Model", "R2", "Log_R2", "RMSE", "MAE", "PICP95_pct", "NMPIW_pct"]].to_string(index=False))

print("\n=== [2] MULTI-HORIZON & TRUE LEAVE-HARDENED-REGIME-OUT OOD AUDIT (Table S8) ===")
print(mh_audit_df.to_string(index=False))

print("\n=== [3] WILCOXON HOLM-BONFERRONI TESTS (Table S8) ===")
print(w_df[["Task", "Model_A", "Model_B", "MAE_A", "MAE_B", "Delta_MAE_pct", "RunCluster_p_raw", "RunCluster_p_Holm", "Cycle_p_Holm"]].to_string(index=False))

print("\n=== [4] OOF TREESHAP (PRIMARY ET MODELS) + DIAGNOSTICS ===")
imp_a1 = np.mean(np.abs(shap_a1_sarm_et), axis=0)
imp_a1d = np.mean(np.abs(shap_a1_dir_et), axis=0)
imp_a2 = np.mean(np.abs(shap_a2_sarm_et), axis=0)
imp_a2d = np.mean(np.abs(shap_a2_dir_et), axis=0)
print("  Task A1 SA-MRML-ET Top 5:", [(FEAT_A_PRETTY[i], round(float(imp_a1[i]), 4)) for i in np.argsort(imp_a1)[::-1][:5]])
print("  Task A1 Direct-ET  Top 5:", [(FEAT_A_PRETTY[i], round(float(imp_a1d[i]), 4)) for i in np.argsort(imp_a1d)[::-1][:5]])
print("  Task A2 SA-MRML-ET Top 5:", [(FEAT_A_PRETTY[i], round(float(imp_a2[i]), 4)) for i in np.argsort(imp_a2)[::-1][:5]])
print("  Task A2 Direct-ET  Top 5:", [(FEAT_A_PRETTY[i], round(float(imp_a2d[i]), 4)) for i in np.argsort(imp_a2d)[::-1][:5]])
rho_a2, _ = spearmanr(imp_a2, imp_a2d)
print(f"  Spearman rank agreement (SA-MRML-ET vs Direct-ET SHAP importance): rho = {rho_a2:.3f}")

# Diagnose Fig 5a extreme points & Fig 5c deadband upturn
top_a1_idx = np.argsort(shap_a1_sarm_et[:, FEAT_A.index("tmp_25")])[::-1][:5]
print("  Fig 5a extreme positive SHAP points (TMP_25m):")
for ii in top_a1_idx:
    print(f"    seg={df_a.seg_id.iloc[ii]} proc={df_a.proc.iloc[ii]} tmp25={df_a.tmp_25.iloc[ii]:.0f} kPa q25={df_a.q_25.iloc[ii]:.2f} q_rat={df_a.q_rat_110.iloc[ii]:.2f} shap={shap_a1_sarm_et[ii, FEAT_A.index('tmp_25')]:.3f}")
near0 = df_a["dLp_dt_early"] > -0.25
print(f"  Fig 5c deadband (dLp/dt > -0.25): n={int(near0.sum())}, procs={df_a.loc[near0,'proc'].value_counts().to_dict()}, stages={df_a.loc[near0,'stage'].value_counts().to_dict()}, med_SHAP={np.median(shap_a2_sarm_et[near0, FEAT_A.index('dLp_dt_early')]):.3f}")

# Task B outlier-excluded paired comparison (n=145 vs n=148)
jump_mag = np.abs(rt2_true - rt1_i)
no_ext = jump_mag < np.sort(jump_mag)[-3]
print(f"\n[Task B Paired Outlier Sensitivity: n=148 vs n={int(no_ext.sum())}]")
for lbl, pred in [("Zero-Drift", rt1_i), ("SA-ARML-RF", oof_b_store["Rt2_SA-ARML-RF"].values), ("SA-MRML-RF", oof_b_store["Rt2_SA-MRML-RF"].values), ("SA-MRML-Huber", oof_b_store["Rt2_SA-MRML-Huber"].values), ("Direct-Log-RF", oof_b_store["Rt2_Direct-Log-RF"].values)]:
    print(f"  {lbl:15s} | All 148: R2={r2_score(rt2_true, pred):.3f}, MAE={mean_absolute_error(rt2_true, pred):.3f} | n=145: R2={r2_score(rt2_true[no_ext], pred[no_ext]):.3f}, MAE={mean_absolute_error(rt2_true[no_ext], pred[no_ext]):.3f}")

print("\n[VIF Summary (Table S9)]")
vif_df = pd.DataFrame(vif_rows)
print(vif_df[vif_df["Task"].str.startswith("Task A")].to_string(index=False))
print("Stage 2 (v3) COMPLETED cleanly.")
