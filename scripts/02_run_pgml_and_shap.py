"""
02_run_pgml_and_shap.py (v5 — Primary 13-Feature Dose-Only SA-MRML/SA-ARML, Fold-Quantile Curvature
                              Winsorization, Inner Run-Grouped CV Ridge, Complete 6-Learner OOD,
                              25-min Linear-Slope Baselines, Short-Cycle Multi-Horizon Sensitivity)
====================================================================================================
Reproducible Stage-2 pipeline implementing every v5 peer-review upgrade:
  1. Primary 13 pure physical/dose features for Task A (12 for Task B), completely eliminating
     redundant regime-indicator dummies (is_PACl, is_PACl_sPAC) and collinear SHAP pseudo-interactions.
  2. Leak-free FoldQuantileClipper ([q02, q98] fit strictly on training folds) applied to
     early_curv_ratio, curing the three extreme denominator-near-zero outliers (-62.28, -51.98,
     -47.34) that caused stationary Matérn-3/2 GPR prior-variance blowup.
  3. Inner 5-fold Run-Grouped CV alpha selection (RunGroupedRidgeCV, matched target-space MSE)
     for Ridge across [5, 10, 20, 35, 50, 75, 100, 150, 200], alongside explicit alpha=20 vs
     alpha=50 and physical non-negativity (z_pred >= 0) sensitivity diagnostics on True OOD.
  4. Adds two 25-min empirical linear-slope zero-parameter baselines (dRt/dt and dRt/dv, non-negative)
     alongside Persistence at 25 min across 6-Fold CV, Chrono Holdout, and True OOD.
  5. Complete 6-learner x 3-paradigm True Leave-Hardened-Regime-Out OOD matrix (Task A2 n=23 &
     Task B1 n=21) saved to Table_S7 and oof_ood_predictions.csv (for Main Fig. 4).
  6. Multi-horizon H = 60/90 min sensitivity including ALL eligible short cycles (n=164 at 60 min;
     n=160 at 90 min vs. n=158 core), plus OOF SA-MRML-Ridge multi-horizon forecasts for Stage 3.
  7. Primary 13-feature OOF TreeSHAP & interaction matrices (tree_path_dependent) in
     shap_oof_results.npz, compared against 15-feature dummy-augmented SHAP in Table_S9.
"""

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import shap
from scipy.stats import wilcoxon, spearmanr
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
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

RIDGE_ALPHA_GRID = [5.0, 10.0, 20.0, 35.0, 50.0, 75.0, 100.0, 150.0, 200.0]


class FoldQuantileClipper(BaseEstimator, TransformerMixin):
    """Leak-free quantile winsorizer fit strictly inside each training fold."""
    def __init__(self, col_indices=None, q_lo=0.02, q_hi=0.98):
        self.col_indices = col_indices
        self.q_lo = q_lo
        self.q_hi = q_hi

    def fit(self, X, y=None):
        self.bounds_ = {}
        if self.col_indices:
            for ci in self.col_indices:
                c = X[:, ci]
                self.bounds_[ci] = (float(np.quantile(c, self.q_lo)), float(np.quantile(c, self.q_hi)))
        return self

    def transform(self, X):
        X2 = np.array(X, dtype=float, copy=True)
        for ci, (lo, hi) in self.bounds_.items():
            X2[:, ci] = np.clip(X2[:, ci], lo, hi)
        return X2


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


def fit_predict_1d(mfn, lname, Xtr, ytr, Xte, grp_tr=None, clip_cols=None):
    """Leak-free fold-internal preprocessing + inner run-grouped CV alpha selection for Ridge."""
    clipper = FoldQuantileClipper(col_indices=clip_cols, q_lo=0.02, q_hi=0.98)
    Xtr_c = clipper.fit_transform(Xtr)
    Xte_c = clipper.transform(Xte)

    if lname == "Ridge" and grp_tr is not None:
        n_grp = len(np.unique(grp_tr))
        in_gkf = GroupKFold(n_splits=min(5, n_grp))
        best_a, best_mse = RIDGE_ALPHA_GRID[0], np.inf
        for a in RIDGE_ALPHA_GRID:
            preds = np.zeros_like(ytr, dtype=float)
            for itr, ite in in_gkf.split(Xtr_c, ytr, grp_tr):
                # Re-clip strictly inside inner fold too
                ic = FoldQuantileClipper(col_indices=clip_cols, q_lo=0.02, q_hi=0.98)
                Xitr = ic.fit_transform(Xtr[itr])
                Xite = ic.transform(Xtr[ite])
                sc = StandardScaler().fit(Xitr)
                m = Ridge(alpha=a).fit(sc.transform(Xitr), ytr[itr])
                preds[ite] = m.predict(sc.transform(Xite))
            mse = float(np.mean((ytr - preds) ** 2))
            if mse < best_mse:
                best_mse = mse
                best_a = a
        pipe = Pipeline([("sc", StandardScaler()), ("m", Ridge(alpha=best_a))])
        pipe.fit(Xtr_c, ytr)
        pipe.chosen_alpha_ = best_a
        return pipe.predict(Xte_c), None, pipe

    mdl = mfn()
    mdl.fit(Xtr_c, ytr)
    if lname == "GPR":
        pm, ps = mdl.named_steps["m"].predict(mdl.named_steps["sc"].transform(Xte_c), return_std=True)
        return pm, ps, mdl
    return mdl.predict(Xte_c), None, mdl


def make_learners(seed=42):
    return [
        ("Ridge", lambda: Pipeline([("sc", StandardScaler()), ("m", Ridge(alpha=50.0))])),
        ("Huber", lambda: Pipeline([("sc", StandardScaler()), ("m", HuberRegressor(alpha=20.0, max_iter=500))])),
        ("RF",    lambda: RandomForestRegressor(n_estimators=300, max_depth=8, min_samples_leaf=3, random_state=seed)),
        ("ET",    lambda: ExtraTreesRegressor(n_estimators=350, max_depth=9, min_samples_leaf=2, random_state=seed)),
        ("HGBR",  lambda: HistGradientBoostingRegressor(max_iter=150, max_depth=4, learning_rate=0.04, min_samples_leaf=6, l2_regularization=2.0, random_state=seed)),
        ("GPR",   lambda: Pipeline([("sc", StandardScaler()), ("m", GaussianProcessRegressor(kernel=ConstantKernel(1.0)*Matern(length_scale=3.0, nu=1.5)+WhiteKernel(0.05), n_restarts_optimizer=3, random_state=seed, normalize_y=True))])),
    ]


# ==============================================================================
# 1. BUILD FIXED-HORIZON DATASETS (CORE n=158 >=110m + ELIGIBLE SHORT CYCLES >=60/90m)
# ==============================================================================
cyc_map = {int(r.seg_id): r for _, r in cyc.iterrows()}
all_h_rows = []
for sid, g in plc[plc.active].groupby("seg_id"):
    if len(g) < 60 or sid not in cyc_map:
        continue
    c = cyc_map[sid]
    q = g["val_q"].values
    tmp_mpa = g["val_tmp"].values
    rt = g["Rt_1e12"].values
    t_e = np.arange(2, 25, dtype=float)
    r_e = rt[2:25]
    sl_t25 = float(np.polyfit(t_e, r_e, 1)[0]) if len(r_e) == 23 else 0.0

    V_25 = float(np.sum(q[:25] / 60.0))
    row = {
        "seg_id": int(sid), "proc": c.proc, "stage": c.stage,
        "run_label": c.run_label, "t0": c.t0, "t1": c.t1,
        "dur_min": int(len(g)), "cyc_set": int(c.cyc_set),
        "pacl": c.pacl, "spac": c.spac, "o3": c.o3,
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
        "sl_t25": sl_t25,
    }
    for H in (60, 90, 110):
        if len(g) >= H:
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
    row["V_act"] = float(np.sum(q / 60.0))
    row["rt_act"] = float(np.nanmedian(rt[-5:]))
    row["E_pump_act"] = float(np.sum((tmp_mpa * q / 3.6 / 0.60) / 60.0))
    all_h_rows.append(row)

df_all60 = pd.DataFrame(all_h_rows).sort_values("t0").reset_index(drop=True)
df_a = df_all60[df_all60["dur_min"] >= 110].copy().reset_index(drop=True)

# PRIMARY 13 PURE PHYSICAL / DOSE FEATURES (ZERO REDUNDANT REGIME DUMMIES!)
FEAT_A = [
    "log_rt_25", "log_dR_early", "dRt_dv_early", "dLp_dt_early",
    "q_25", "dQ_dt_early", "tmp_25", "dTMP_dt_early",
    "v_spec_25", "early_curv",
    "pacl", "spac", "o3",
]
FEAT_A_PRETTY = [
    "ln(Rt,25m)", "Early Δln(Rt)", "Early dRt/dv", "Early dLp/dt",
    "Flow Q,25m", "Early dQ/dt", "TMP,25m", "Early dTMP/dt",
    "Early Load v25", "Early Curvature",
    "PACl Dose", "sPAC Dose", "O3 Dose",
]
CURV_COL_A = [FEAT_A.index("early_curv")]

FEAT_A_15 = FEAT_A + ["is_PACl", "is_PACl_sPAC"]
FEAT_A_15_PRETTY = FEAT_A_PRETTY + ["Regime: PACl", "Regime: PACl+sPAC"]

Xa_df = df_a[FEAT_A].replace([np.inf, -np.inf], np.nan).fillna(0.0)
Xa = Xa_df.values
Xa15 = df_a[FEAT_A_15].replace([np.inf, -np.inf], np.nan).fillna(0.0).values
ga = df_a["run_label"].values
gkf = GroupKFold(n_splits=6)

# Strictly Run-Grouped Chronological Future Holdout (latest 2 COMPLETE runs per regime; n=52/158)
run_starts = df_a.groupby(["proc", "run_label"])["t0"].min().reset_index().sort_values(["proc", "t0"])
chrono_test_runs = set()
for proc, grp in run_starts.groupby("proc"):
    chrono_test_runs.update(grp["run_label"].iloc[-2:].tolist())
tr_c = np.where(~df_a["run_label"].isin(chrono_test_runs))[0]
te_c = np.where(df_a["run_label"].isin(chrono_test_runs))[0]

# Export exact 6-fold Run-Grouped CV assignment table (Table S2) with English labels, Chrono* & BW tags!
def sanitize_run_en(s):
    for k, v in [
        ("投加0.5，运行120min", "0.5mgL_120min"), ("投加0.5，运行180min", "0.5mgL_180min"),
        ("投加1，运行120min", "1.0mgL_120min"), ("投加1，运行180min", "1.0mgL_180min"),
        ("投加5，运行120min", "5mgL_120min"), ("投加5，运行180min", "5mgL_180min"),
        ("投加10，运行120min", "10mgL_120min"), ("投加10，运行180min", "10mgL_180min"),
        ("气洗15+水洗15", "BW15s15s"), ("气洗15+水洗30", "BW15s30s"),
        ("气洗30+水洗30", "BW30s30s"), ("气洗30+水洗60", "BW30s60s"),
    ]:
        s = s.replace(k, v)
    return s

run_date_map = {}
run_meta_map = {}
for rl, grp in cyc.groupby("run_label"):
    d0 = grp["t0"].min().strftime("%Y-%m-%d")
    d1 = grp["t1"].max().strftime("%Y-%m-%d")
    run_date_map[rl] = f"{d0} to {d1}"
    p_d, s_d, o_d, cs = float(grp["pacl"].iloc[0]), float(grp["spac"].iloc[0]), float(grp["o3"].iloc[0]), int(grp["cyc_set"].iloc[0])
    if ("气洗" in rl) or ("_BW" in rl):
        if o_d > 0: dtag = f"O3 {o_d:g}, {cs}m"
        elif s_d > 0: dtag = f"PACl {p_d:g}+sPAC {s_d:g}, {cs}m"
        else: dtag = f"PACl {p_d:g}, {cs}m"
    else:
        dtag = ""
    run_meta_map[rl] = dtag

fold_rows = []
for fold_i, (tr, te) in enumerate(gkf.split(Xa, df_a["V_110"], ga), 1):
    sub_te = df_a.iloc[te]
    parts = []
    for rl, cnt in sub_te["run_label"].value_counts().items():
        star = "*" if rl in chrono_test_runs else ""
        extra = f", {run_meta_map[rl]}" if run_meta_map[rl] else ""
        parts.append(f"{sanitize_run_en(rl)}{star} [{run_date_map[rl]}{extra}, n={cnt}]")
    fold_rows.append({
        "CV_Fold": f"Fold {fold_i}",
        "N_TaskA_Cycles": int(len(te)),
        "Regimes_Included": ", ".join(sorted(sub_te["proc"].unique())),
        "Held_Out_Operating_Runs_with_Dates": "; ".join(parts),
    })
pd.DataFrame(fold_rows).to_csv(os.path.join(TBL_OUT, "Table_S2_CV_Fold_Assignment.csv"), index=False, encoding="utf-8-sig")

# ==============================================================================
# 2. COMPLETE 6 BASE LEARNERS x ALL PARADIGMS BENCHMARK (13 PURE FEATURES)
# ==============================================================================
v110_true = df_a["V_110"].values
rt110_true = df_a["rt_110"].values
rt25 = df_a["rt_25"].values
V25 = df_a["V_25"].values
q25 = df_a["q_25"].values
rem110_h = 85.0 / 60.0

# 25-min Empirical Linear-Slope Zero-Parameter Baselines (non-negative fouling)
rt_lin_dt = rt25 + np.clip(df_a["sl_t25"].values, 0.0, None) * 85.0
dv_const_85 = (np.clip(q25, 0.05, None) * 1000.0 / 11.4) * (85.0 / 60.0)
rt_lin_dv = rt25 + np.clip(df_a["dRt_dv_early"].values, 0.0, None) * dv_const_85

full_matrix_rows = []
oof_a_store = pd.DataFrame({
    "seg_id": df_a["seg_id"], "proc": df_a["proc"], "stage": df_a["stage"],
    "run_label": df_a["run_label"], "V_110_true": v110_true, "rt_110_true": rt110_true,
    "V_base_lin": df_a["V_lin_110"].values, "rt_base_25": rt25,
    "rt_base_lin_dt": rt_lin_dt, "rt_base_lin_dv": rt_lin_dv,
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
# Constant median-ratio multiplicative anchor baseline (strictly OOF median(Rt,110 / Rt,25))
rt_const_ratio = np.zeros_like(rt110_true)
for tr, te in gkf.split(Xa, rt110_true, ga):
    med_rat = float(np.median(rt110_true[tr] / np.clip(rt25[tr], 0.1, None)))
    rt_const_ratio[te] = rt25[te] * med_rat

for bname, blrn, bp in [
    ("Persistence at 25 min", "Persistence", rt25),
    ("Const-Ratio Anchor (Rt25 * med_train_ratio)", "Const-Ratio", rt_const_ratio),
    ("Linear-Slope 25 min (dRt/dt)", "Linear-Slope-dt", rt_lin_dt),
    ("Linear-Slope 25 min (dRt/dv)", "Linear-Slope-dv", rt_lin_dv),
]:
    full_matrix_rows.append({
        "Task": "A2_Horizon_Rt110 (10^12 m-1)", "Validation": "6-Fold Run-Grouped CV",
        "Paradigm": "Physics", "Base_Learner": blrn, "Model": bname,
        "R2": r2_score(rt110_true, bp), "Log_R2": r2_score(np.log(rt110_true), np.log(np.clip(bp, 0.1, None))),
        "RMSE": root_mean_squared_error(rt110_true, bp),
        "MAE": mean_absolute_error(rt110_true, bp),
        "PICP95_pct": np.nan, "NMPIW_pct": np.nan, "Med_RelWidth_pct": np.nan,
    })

# Primary 13-feature OOF TreeSHAP arrays
shap_a1_sarm_et = np.zeros_like(Xa)
shap_a1_dir_et  = np.zeros_like(Xa)
shap_a2_sarm_et = np.zeros_like(Xa)
shap_a2_dir_et  = np.zeros_like(Xa)
shap_a2_sarm_et_inter = []

oof_a2_et_cp_lo = np.zeros_like(rt110_true)
oof_a2_et_cp_hi = np.zeros_like(rt110_true)
ridge_cv_alphas_a2 = []

# Task A1: 6 learners x {Direct, SA-ARML, SA-MRML}
for paradigm in ["Direct", "SA-ARML", "SA-MRML"]:
    for lname, mfn in make_learners(42):
        oof_v = np.zeros_like(v110_true)
        oof_lo, oof_hi = np.full_like(v110_true, np.nan), np.full_like(v110_true, np.nan)
        for tr, te in gkf.split(Xa, v110_true, ga):
            if paradigm == "Direct":
                pm, ps, mdl = fit_predict_1d(mfn, lname, Xa[tr], v110_true[tr], Xa[te], ga[tr], CURV_COL_A)
                oof_v[te] = pm
                if ps is not None:
                    oof_lo[te], oof_hi[te] = pm - 1.96 * ps, pm + 1.96 * ps
                if lname == "ET":
                    cl = FoldQuantileClipper(CURV_COL_A).fit(Xa[tr])
                    shap_a1_dir_et[te] = shap.TreeExplainer(mdl, feature_perturbation="tree_path_dependent").shap_values(cl.transform(Xa[te]))
            elif paradigm == "SA-ARML":
                ytr = v110_true[tr] - V25[tr]
                pm, ps, mdl = fit_predict_1d(mfn, lname, Xa[tr], ytr, Xa[te], ga[tr], CURV_COL_A)
                oof_v[te] = V25[te] + pm
                if ps is not None:
                    oof_lo[te], oof_hi[te] = np.clip(V25[te] + pm - 1.96 * ps, 0.05, None), V25[te] + pm + 1.96 * ps
            else:
                ytr = df_a["q_rat_110"].values[tr]
                pm, ps, mdl = fit_predict_1d(mfn, lname, Xa[tr], ytr, Xa[te], ga[tr], CURV_COL_A)
                oof_v[te] = V25[te] + np.clip(q25[te] * pm, 0.05, None) * rem110_h
                if ps is not None:
                    oof_lo[te] = V25[te] + np.clip(q25[te] * (pm - 1.96 * ps), 0.02, None) * rem110_h
                    oof_hi[te] = V25[te] + np.clip(q25[te] * (pm + 1.96 * ps), 0.05, None) * rem110_h
                if lname == "ET":
                    cl = FoldQuantileClipper(CURV_COL_A).fit(Xa[tr])
                    shap_a1_sarm_et[te] = shap.TreeExplainer(mdl, feature_perturbation="tree_path_dependent").shap_values(cl.transform(Xa[te]))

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
        for tr, te in gkf.split(Xa, rt110_true, ga):
            if paradigm == "Direct-Native":
                pm, ps, mdl = fit_predict_1d(mfn, lname, Xa[tr], rt110_true[tr], Xa[te], ga[tr], CURV_COL_A)
                oof_r[te] = np.clip(pm, 0.2, None)
                if ps is not None:
                    oof_lo[te], oof_hi[te] = np.clip(pm - 1.96 * ps, 0.1, None), pm + 1.96 * ps
            elif paradigm == "Direct-Log":
                pm, ps, mdl = fit_predict_1d(mfn, lname, Xa[tr], np.log(rt110_true[tr]), Xa[te], ga[tr], CURV_COL_A)
                oof_r[te] = np.exp(np.clip(pm, -1.0, 5.0))
                if ps is not None:
                    oof_lo[te], oof_hi[te] = np.exp(np.clip(pm - 1.96 * ps, -2.0, 5.0)), np.exp(np.clip(pm + 1.96 * ps, -1.0, 5.5))
                if lname == "ET":
                    cl = FoldQuantileClipper(CURV_COL_A).fit(Xa[tr])
                    shap_a2_dir_et[te] = shap.TreeExplainer(mdl, feature_perturbation="tree_path_dependent").shap_values(cl.transform(Xa[te]))
            elif paradigm == "SA-ARML":
                ytr = df_a["dRt_110"].values[tr]
                pm, ps, mdl = fit_predict_1d(mfn, lname, Xa[tr], ytr, Xa[te], ga[tr], CURV_COL_A)
                oof_r[te] = np.clip(rt25[te] + pm, 0.2, None)
                if ps is not None:
                    oof_lo[te], oof_hi[te] = np.clip(rt25[te] + pm - 1.96 * ps, 0.1, None), rt25[te] + pm + 1.96 * ps
            else:  # SA-MRML
                ytr = df_a["z_110"].values[tr]
                pm, ps, mdl = fit_predict_1d(mfn, lname, Xa[tr], ytr, Xa[te], ga[tr], CURV_COL_A)
                if lname == "Ridge":
                    ridge_cv_alphas_a2.append(float(mdl.chosen_alpha_))
                oof_r[te] = rt25[te] * np.exp(np.clip(pm, -1.0, 2.5))
                if ps is not None:
                    oof_lo[te] = rt25[te] * np.exp(np.clip(pm - 1.96 * ps, -1.5, 3.0))
                    oof_hi[te] = rt25[te] * np.exp(np.clip(pm + 1.96 * ps, -1.0, 3.5))
                if lname == "ET":
                    cl = FoldQuantileClipper(CURV_COL_A).fit(Xa[tr])
                    Xte_c = cl.transform(Xa[te])
                    expl = shap.TreeExplainer(mdl, feature_perturbation="tree_path_dependent")
                    shap_a2_sarm_et[te] = expl.shap_values(Xte_c)
                    shap_a2_sarm_et_inter.append(expl.shap_interaction_values(Xte_c))
                    in_gkf = GroupKFold(n_splits=5)
                    in_res = np.zeros(len(tr))
                    for itr, ite in in_gkf.split(Xa[tr], ytr, ga[tr]):
                        ic = FoldQuantileClipper(CURV_COL_A).fit(Xa[tr][itr])
                        im = mfn().fit(ic.transform(Xa[tr][itr]), ytr[itr])
                        in_res[ite] = np.abs(ytr[ite] - im.predict(ic.transform(Xa[tr][ite])))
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

# 6-Run Chronological Future Holdout (n=52/158)
for paradigm, lname, mfn in [
    ("Direct",  "ET",    make_learners(42)[3][1]),
    ("Direct",  "GPR",   make_learners(42)[5][1]),
    ("SA-ARML", "ET",    make_learners(42)[3][1]),
    ("SA-ARML", "GPR",   make_learners(42)[5][1]),
    ("SA-ARML", "Ridge", make_learners(42)[0][1]),
    ("SA-MRML", "RF",    make_learners(42)[2][1]),
    ("SA-MRML", "ET",    make_learners(42)[3][1]),
    ("SA-MRML", "GPR",   make_learners(42)[5][1]),
]:
    if paradigm == "Direct":
        pm, ps, _ = fit_predict_1d(mfn, lname, Xa[tr_c], v110_true[tr_c], Xa[te_c], ga[tr_c], CURV_COL_A)
        pv, nv, rv = uq_metrics(v110_true[te_c], pm - 1.96*ps, pm + 1.96*ps) if ps is not None else (np.nan, np.nan, np.nan)
        pred_v = pm
    elif paradigm == "SA-ARML":
        pm, ps, _ = fit_predict_1d(mfn, lname, Xa[tr_c], v110_true[tr_c] - V25[tr_c], Xa[te_c], ga[tr_c], CURV_COL_A)
        pred_v = V25[te_c] + pm
        pv, nv, rv = uq_metrics(v110_true[te_c], np.clip(pred_v - 1.96*ps, 0.05, None), pred_v + 1.96*ps) if ps is not None else (np.nan, np.nan, np.nan)
    else:
        pm, ps, _ = fit_predict_1d(mfn, lname, Xa[tr_c], df_a["q_rat_110"].values[tr_c], Xa[te_c], ga[tr_c], CURV_COL_A)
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
    ("Direct-Log", "ET",    make_learners(42)[3][1]),
    ("Direct-Log", "GPR",   make_learners(42)[5][1]),
    ("SA-ARML",    "ET",    make_learners(42)[3][1]),
    ("SA-MRML",    "RF",    make_learners(42)[2][1]),
    ("SA-MRML",    "ET",    make_learners(42)[3][1]),
    ("SA-MRML",    "Ridge", make_learners(42)[0][1]),
    ("SA-MRML",    "GPR",   make_learners(42)[5][1]),
]:
    if paradigm == "Direct-Log":
        pm, ps, _ = fit_predict_1d(mfn, lname, Xa[tr_c], np.log(rt110_true[tr_c]), Xa[te_c], ga[tr_c], CURV_COL_A)
        pred_r = np.exp(pm)
        pr, nr, rr = uq_metrics(rt110_true[te_c], np.exp(pm-1.96*ps), np.exp(pm+1.96*ps)) if ps is not None else (np.nan, np.nan, np.nan)
    elif paradigm == "SA-ARML":
        pm, ps, _ = fit_predict_1d(mfn, lname, Xa[tr_c], df_a["dRt_110"].values[tr_c], Xa[te_c], ga[tr_c], CURV_COL_A)
        pred_r = np.clip(rt25[te_c] + pm, 0.2, None)
        pr = nr = rr = np.nan
    else:
        pm, ps, _ = fit_predict_1d(mfn, lname, Xa[tr_c], df_a["z_110"].values[tr_c], Xa[te_c], ga[tr_c], CURV_COL_A)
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
# 3. MULTI-HORIZON OOF FORECASTS (H = 60, 90, 110 + Keep-Set) FOR BOTH ET AND RIDGE
#    PLUS SHORT-CYCLE INCLUSION SENSITIVITY (n=164 at 60m; n=160 at 90m)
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
    ov = np.zeros(len(df_a)); or_ = np.zeros(len(df_a)); oe = np.zeros(len(df_a))
    ov_rg = np.zeros(len(df_a)); or_rg = np.zeros(len(df_a)); oe_rg = np.zeros(len(df_a))
    for tr, te in gkf.split(Xa, df_a[f"V_{H}"], ga):
        # ET multi-horizon
        mv_pm, _, _ = fit_predict_1d(make_learners(42)[3][1], "ET", Xa[tr], df_a[f"V_{H}"].values[tr] - V25[tr], Xa[te], ga[tr], CURV_COL_A)
        ov[te] = np.clip(V25[te] + mv_pm, 0.1, None)
        mr_pm, _, _ = fit_predict_1d(make_learners(42)[3][1], "ET", Xa[tr], df_a[f"z_{H}"].values[tr], Xa[te], ga[tr], CURV_COL_A)
        or_[te] = rt25[te] * np.exp(np.clip(mr_pm, -1.0, 2.5))
        y_es = df_a[f"E_pump_{H}"].values[tr] / np.clip(df_a[f"V_{H}"].values[tr], 0.1, None)
        me_pm, _, _ = fit_predict_1d(make_learners(42)[3][1], "ET", Xa[tr], y_es, Xa[te], ga[tr], CURV_COL_A)
        oe[te] = np.clip(me_pm, 0.01, None) * ov[te]

        # Inner-CV Ridge multi-horizon (for Section 3.5 linear-extrapolation scheduling benchmark!)
        rv_pm, _, _ = fit_predict_1d(make_learners(42)[0][1], "Ridge", Xa[tr], df_a[f"V_{H}"].values[tr] - V25[tr], Xa[te], ga[tr], CURV_COL_A)
        ov_rg[te] = np.clip(V25[te] + rv_pm, 0.1, None)
        rr_pm, _, _ = fit_predict_1d(make_learners(42)[0][1], "Ridge", Xa[tr], df_a[f"z_{H}"].values[tr], Xa[te], ga[tr], CURV_COL_A)
        or_rg[te] = rt25[te] * np.exp(np.clip(rr_pm, -1.0, 2.5))
        re_pm, _, _ = fit_predict_1d(make_learners(42)[0][1], "Ridge", Xa[tr], y_es, Xa[te], ga[tr], CURV_COL_A)
        oe_rg[te] = np.clip(re_pm, 0.01, None) * ov_rg[te]

    mh_df[f"V_hat_{H}"] = ov; mh_df[f"rt_hat_{H}"] = or_; mh_df[f"E_pump_hat_{H}"] = oe
    mh_df[f"V_hat_ridge_{H}"] = ov_rg; mh_df[f"rt_hat_ridge_{H}"] = or_rg; mh_df[f"E_pump_hat_ridge_{H}"] = oe_rg
    for tlbl, yt, yp in [
        (f"V_{H} (m3) [SA-ARML-ET]", df_a[f"V_{H}"].values, ov),
        (f"Rt_{H} (10^12 m-1) [SA-MRML-ET]", df_a[f"rt_{H}"].values, or_),
        (f"Rt_{H} (10^12 m-1) [SA-MRML-Ridge]", df_a[f"rt_{H}"].values, or_rg),
        (f"E_pump_{H} (kWh) [V_hat * e_spec_ET]", df_a[f"E_pump_{H}"].values, oe),
    ]:
        mh_audit_rows.append({
            "Audit_Block": f"Multi-Horizon H={H} min (6-Fold CV, n=158 core)",
            "Target_Model": tlbl,
            "R2": round(r2_score(yt, yp), 3),
            "RMSE": round(root_mean_squared_error(yt, yp), 4),
            "MAE": round(mean_absolute_error(yt, yp), 4),
        })

    # Short-cycle inclusion sensitivity for H = 60 (n=164) and H = 90 (n=160)
    if H in (60, 90):
        df_elig = df_all60[df_all60["dur_min"] >= H].copy().reset_index(drop=True)
        Xe = df_elig[FEAT_A].replace([np.inf, -np.inf], np.nan).fillna(0.0).values
        ge = df_elig["run_label"].values
        V25e, rt25e = df_elig["V_25"].values, df_elig["rt_25"].values
        ove, ore = np.zeros(len(df_elig)), np.zeros(len(df_elig))
        for tr, te in GroupKFold(n_splits=6).split(Xe, df_elig[f"V_{H}"], ge):
            pmv, _, _ = fit_predict_1d(make_learners(42)[3][1], "ET", Xe[tr], df_elig[f"V_{H}"].values[tr] - V25e[tr], Xe[te], ge[tr], CURV_COL_A)
            ove[te] = np.clip(V25e[te] + pmv, 0.1, None)
            pmr, _, _ = fit_predict_1d(make_learners(42)[3][1], "ET", Xe[tr], df_elig[f"z_{H}"].values[tr], Xe[te], ge[tr], CURV_COL_A)
            ore[te] = rt25e[te] * np.exp(np.clip(pmr, -1.0, 2.5))
        mh_audit_rows.append({
            "Audit_Block": f"Short-Cycle Sensitivity H={H} min (all dur>={H}, n={len(df_elig)})",
            "Target_Model": f"V_{H} (m3) [SA-ARML-ET, incl. short cycles]",
            "R2": round(r2_score(df_elig[f"V_{H}"].values, ove), 3),
            "RMSE": round(root_mean_squared_error(df_elig[f"V_{H}"].values, ove), 4),
            "MAE": round(mean_absolute_error(df_elig[f"V_{H}"].values, ove), 4),
        })
        mh_audit_rows.append({
            "Audit_Block": f"Short-Cycle Sensitivity H={H} min (all dur>={H}, n={len(df_elig)})",
            "Target_Model": f"Rt_{H} (10^12 m-1) [SA-MRML-ET, incl. short cycles]",
            "R2": round(r2_score(df_elig[f"rt_{H}"].values, ore), 3),
            "RMSE": round(root_mean_squared_error(df_elig[f"rt_{H}"].values, ore), 4),
            "MAE": round(mean_absolute_error(df_elig[f"rt_{H}"].values, ore), 4),
        })

# A priori Keep-Set (cyc_set in {120, 180}) for both ET and Ridge
Xa_set = np.column_stack([Xa, df_a["cyc_set"].values / 60.0])
ov_set = np.zeros(len(df_a)); or_set = np.zeros(len(df_a)); oe_set = np.zeros(len(df_a))
ov_set_rg = np.zeros(len(df_a)); or_set_rg = np.zeros(len(df_a)); oe_set_rg = np.zeros(len(df_a))
z_act = np.log(np.clip(df_a["rt_act"].values, 0.1, None) / np.clip(rt25, 0.1, None))
for tr, te in gkf.split(Xa_set, df_a["V_act"], ga):
    y_es = df_a["E_pump_act"].values[tr] / np.clip(df_a["V_act"].values[tr], 0.1, None)
    mv_pm, _, _ = fit_predict_1d(make_learners(42)[3][1], "ET", Xa_set[tr], df_a["V_act"].values[tr] - V25[tr], Xa_set[te], ga[tr], CURV_COL_A)
    ov_set[te] = np.clip(V25[te] + mv_pm, 0.1, None)
    mr_pm, _, _ = fit_predict_1d(make_learners(42)[3][1], "ET", Xa_set[tr], z_act[tr], Xa_set[te], ga[tr], CURV_COL_A)
    or_set[te] = rt25[te] * np.exp(np.clip(mr_pm, -1.0, 2.5))
    me_pm, _, _ = fit_predict_1d(make_learners(42)[3][1], "ET", Xa_set[tr], y_es, Xa_set[te], ga[tr], CURV_COL_A)
    oe_set[te] = np.clip(me_pm, 0.01, None) * ov_set[te]

    rv_pm, _, _ = fit_predict_1d(make_learners(42)[0][1], "Ridge", Xa_set[tr], df_a["V_act"].values[tr] - V25[tr], Xa_set[te], ga[tr], CURV_COL_A)
    ov_set_rg[te] = np.clip(V25[te] + rv_pm, 0.1, None)
    rr_pm, _, _ = fit_predict_1d(make_learners(42)[0][1], "Ridge", Xa_set[tr], z_act[tr], Xa_set[te], ga[tr], CURV_COL_A)
    or_set_rg[te] = rt25[te] * np.exp(np.clip(rr_pm, -1.0, 2.5))
    re_pm, _, _ = fit_predict_1d(make_learners(42)[0][1], "Ridge", Xa_set[tr], y_es, Xa_set[te], ga[tr], CURV_COL_A)
    oe_set_rg[te] = np.clip(re_pm, 0.01, None) * ov_set_rg[te]

mh_df["V_hat_set"] = ov_set; mh_df["rt_hat_set"] = or_set; mh_df["E_pump_hat_set"] = oe_set
mh_df["V_hat_ridge_set"] = ov_set_rg; mh_df["rt_hat_ridge_set"] = or_set_rg; mh_df["E_pump_hat_ridge_set"] = oe_set_rg
for tlbl, yt, yp in [
    ("V_set (m3) [SA-ARML-ET + cyc_set]", df_a["V_act"].values, ov_set),
    ("V_set (m3) [SA-ARML-Ridge + cyc_set]", df_a["V_act"].values, ov_set_rg),
    ("Rt_set (10^12 m-1) [SA-MRML-ET + cyc_set]", df_a["rt_act"].values, or_set),
    ("Rt_set (10^12 m-1) [SA-MRML-Ridge + cyc_set]", df_a["rt_act"].values, or_set_rg),
    ("E_pump_set (kWh) [V_hat_ET * e_spec_ET]", df_a["E_pump_act"].values, oe_set),
    ("E_pump_set (kWh) [V_hat_Ridge * e_spec_Ridge]", df_a["E_pump_act"].values, oe_set_rg),
]:
    mh_audit_rows.append({
        "Audit_Block": "Keep-Set Horizon (cyc_set in {120,180}, a priori, n=158)",
        "Target_Model": tlbl,
        "R2": round(r2_score(yt, yp), 3),
        "RMSE": round(root_mean_squared_error(yt, yp), 4),
        "MAE": round(mean_absolute_error(yt, yp), 4),
    })
mh_df.to_csv(os.path.join(DATA_OUT, "oof_multih_158.csv"), index=False, encoding="utf-8-sig")

# ==============================================================================
# 4. TASK B: STRICTLY PRE-BACKWASH COMPLETE 6 x 4 BENCHMARK (12 PURE DOSE FEATURES, n=148)
# ==============================================================================
bw["log_rt1_init"] = np.log(np.clip(bw["rt1_init"], 0.1, None))
bw["log_fouling_ratio"] = np.log(np.clip(bw["rt1_end"], 0.1, None) / np.clip(bw["rt1_init"], 0.1, None))
bw["z_irr"] = np.log(np.clip(bw["rt2_init"], 0.1, None) / np.clip(bw["rt1_init"], 0.1, None))
bw_v = bw[(bw["rt1_init"] > 0.5) & (bw["rt2_init"] > 0.5)].copy().reset_index(drop=True)

FEAT_B = [
    "log_rt1_init", "log_fouling_ratio", "dur1_min", "v1_Lm2",
    "tmp1_end", "q1_end", "dRt_dv_early1",
    "bw_air", "bw_wat", "pacl", "spac", "o3",
]
Xb_df = bw_v[FEAT_B].replace([np.inf, -np.inf], np.nan).fillna(0.0)
Xb = Xb_df.values
gb = bw_v["run_label"].values
rt1_i, rt1_e = bw_v["rt1_init"].values, bw_v["rt1_end"].values
rt2_true, rrev_true, drop_true, z_true = bw_v["rt2_init"].values, bw_v["R_rev"].values, bw_v["Res_drop_frac"].values, bw_v["z_irr"].values

# Export complete VIF table for Task A (13 pure features) and Task B (12 pure features) -> Table_S5
vif_rows = compute_vif_table(Xa_df, "Task A (13 pure dose features)") + compute_vif_table(Xb_df, "Task B (12 pure pre-BW features)")
pd.DataFrame(vif_rows).to_csv(os.path.join(TBL_OUT, "Table_S5_Feature_VIF_and_Collinearity.csv"), index=False, encoding="utf-8-sig")

oof_b_store = pd.DataFrame({
    "seg1": bw_v["seg1"], "seg2": bw_v["seg2"], "proc": bw_v["proc"], "stage": bw_v["stage"],
    "run_label": bw_v["run_label"], "rt1_init": rt1_i, "rt1_end": rt1_e,
    "rt2_true": rt2_true, "R_rev_true": rrev_true, "drop_true": drop_true, "z_irr_true": z_true,
})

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
                pm, ps, _ = fit_predict_1d(mfn, lname, Xb[tr], rt2_true[tr], Xb[te], gb[tr], None)
                oof_rt2[te] = np.clip(pm, 0.2, None)
                if ps is not None:
                    oof_lo[te], oof_hi[te] = np.clip(pm - 1.96*ps, 0.1, None), pm + 1.96*ps
            elif paradigm == "Direct-Log":
                pm, ps, _ = fit_predict_1d(mfn, lname, Xb[tr], np.log(rt2_true[tr]), Xb[te], gb[tr], None)
                oof_rt2[te] = np.exp(np.clip(pm, -1.0, 5.0))
                if ps is not None:
                    oof_lo[te], oof_hi[te] = np.exp(np.clip(pm - 1.96*ps, -2.0, 5.0)), np.exp(np.clip(pm + 1.96*ps, -1.0, 5.5))
            elif paradigm == "SA-ARML":
                pm, ps, _ = fit_predict_1d(mfn, lname, Xb[tr], rt2_true[tr] - rt1_i[tr], Xb[te], gb[tr], None)
                oof_rt2[te] = np.clip(rt1_i[te] + pm, 0.2, None)
                if ps is not None:
                    oof_lo[te], oof_hi[te] = np.clip(rt1_i[te] + pm - 1.96*ps, 0.1, None), rt1_i[te] + pm + 1.96*ps
            else:
                pm, ps, _ = fit_predict_1d(mfn, lname, Xb[tr], z_true[tr], Xb[te], gb[tr], None)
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
# 5. COMPLETE 6-LEARNER TRUE OOD MATRIX (LEAVE ALL 3 LATE-AUTUMN O3 RUNS OUT)
# ==============================================================================
ood_a_te = (df_a["proc"] == "O3") & (df_a["stage"] == "Late")
ood_a_tr = ~ood_a_te
ood_b_te = (bw_v["proc"] == "O3") & (bw_v["stage"] == "Late")
ood_b_tr = ~ood_b_te

ood_pred_df = pd.DataFrame({
    "seg_id": df_a.loc[ood_a_te, "seg_id"].values,
    "run_label": df_a.loc[ood_a_te, "run_label"].values,
    "t0": df_a.loc[ood_a_te, "t0"].values,
    "rt_25": rt25[ood_a_te],
    "rt_110_true": rt110_true[ood_a_te],
    "Persistence": rt25[ood_a_te],
    "LinearSlope_dt": rt_lin_dt[ood_a_te],
    "LinearSlope_dv": rt_lin_dv[ood_a_te],
})

# Physics & constant-ratio baselines on Task A2 True OOD (Global + Early-O3-Specific Additive & Ratio!)
med_rat_ood = float(np.median(rt110_true[ood_a_tr] / np.clip(rt25[ood_a_tr], 0.1, None)))
rt_const_ratio_ood = rt25[ood_a_te] * med_rat_ood
early_o3_tr = ood_a_tr & (df_a["proc"] == "O3") & (df_a["stage"] == "Early")
med_rat_eo3 = float(np.median(rt110_true[early_o3_tr] / np.clip(rt25[early_o3_tr], 0.1, None)))
med_add_eo3 = float(np.median(rt110_true[early_o3_tr] - rt25[early_o3_tr]))
rt_eo3_ratio_ood = rt25[ood_a_te] * med_rat_eo3
rt_eo3_add_ood   = rt25[ood_a_te] + med_add_eo3
ood_pred_df["ConstRatio_Anchor"] = rt_const_ratio_ood
ood_pred_df["EarlyO3_ConstAdd"]  = rt_eo3_add_ood
ood_pred_df["EarlyO3_ConstRatio"] = rt_eo3_ratio_ood
for bname, bp in [
    ("Persistence at 25 min", rt25[ood_a_te]),
    (f"Const-Ratio Anchor (Rt25 * {med_rat_ood:.2f}x train med)", rt_const_ratio_ood),
    (f"Early-O3 Const-Ratio (Rt25 * {med_rat_eo3:.2f}x)", rt_eo3_ratio_ood),
    (f"Early-O3 Const-Additive (Rt25 + {med_add_eo3:.2f})", rt_eo3_add_ood),
    ("Linear-Slope 25 min (dRt/dt)", rt_lin_dt[ood_a_te]),
    ("Linear-Slope 25 min (dRt/dv)", rt_lin_dv[ood_a_te]),
]:
    mh_audit_rows.append({
        "Audit_Block": f"True OOD Task A2 (Leave All 3 Late-O3 Runs Out, n={int(ood_a_te.sum())})",
        "Target_Model": bname,
        "R2": round(r2_score(rt110_true[ood_a_te], bp), 3),
        "RMSE": round(root_mean_squared_error(rt110_true[ood_a_te], bp), 3),
        "MAE": round(mean_absolute_error(rt110_true[ood_a_te], bp), 3),
    })

# Complete 6-learner x {Direct-Log, SA-ARML, SA-MRML} on Task A2 True OOD
ood_ridge_alpha = None
for paradigm in ["Direct-Log", "SA-ARML", "SA-MRML"]:
    for lname, mfn in make_learners(42):
        if paradigm == "Direct-Log":
            pm, _, mdl = fit_predict_1d(mfn, lname, Xa[ood_a_tr], np.log(rt110_true[ood_a_tr]), Xa[ood_a_te], ga[ood_a_tr], CURV_COL_A)
            pr_ood = np.exp(np.clip(pm, -1.0, 5.0))
        elif paradigm == "SA-ARML":
            pm, _, mdl = fit_predict_1d(mfn, lname, Xa[ood_a_tr], df_a["dRt_110"].values[ood_a_tr], Xa[ood_a_te], ga[ood_a_tr], CURV_COL_A)
            pr_ood = np.clip(rt25[ood_a_te] + pm, 0.2, None)
        else:
            pm, _, mdl = fit_predict_1d(mfn, lname, Xa[ood_a_tr], df_a["z_110"].values[ood_a_tr], Xa[ood_a_te], ga[ood_a_tr], CURV_COL_A)
            pr_ood = rt25[ood_a_te] * np.exp(np.clip(pm, -1.0, 2.5))
            if lname == "Ridge":
                ood_ridge_alpha = float(mdl.chosen_alpha_)
                neg_z_icv = int(np.sum(pm < 0.0))
        lbl = f"{paradigm}-{lname}" + (f" (inner-CV alpha={int(ood_ridge_alpha)}, neg_z={neg_z_icv}/23)" if (paradigm == "SA-MRML" and lname == "Ridge") else "")
        ood_pred_df[f"{paradigm}-{lname}"] = pr_ood
        mh_audit_rows.append({
            "Audit_Block": f"True OOD Task A2 (Leave All 3 Late-O3 Runs Out, n={int(ood_a_te.sum())})",
            "Target_Model": lbl,
            "R2": round(r2_score(rt110_true[ood_a_te], pr_ood), 3),
            "RMSE": round(root_mean_squared_error(rt110_true[ood_a_te], pr_ood), 3),
            "MAE": round(mean_absolute_error(rt110_true[ood_a_te], pr_ood), 3),
        })

# Explicit Ridge alpha sensitivity (alpha=20 vs alpha=50 + structural non-negativity z>=0 check) on True OOD
cl_ood = FoldQuantileClipper(CURV_COL_A).fit(Xa[ood_a_tr])
sc_ood = StandardScaler().fit(cl_ood.transform(Xa[ood_a_tr]))
for a_fix in (20.0, 50.0):
    m_fix = Ridge(alpha=a_fix).fit(sc_ood.transform(cl_ood.transform(Xa[ood_a_tr])), df_a["z_110"].values[ood_a_tr])
    z_fix = m_fix.predict(sc_ood.transform(cl_ood.transform(Xa[ood_a_te])))
    p_fix = rt25[ood_a_te] * np.exp(np.clip(z_fix, -1.0, 2.5))
    neg_cnt = int(np.sum(z_fix < 0.0))
    mh_audit_rows.append({
        "Audit_Block": f"True OOD Task A2 Ridge Alpha Sensitivity (n={int(ood_a_te.sum())})",
        "Target_Model": f"SA-MRML-Ridge (fixed alpha={int(a_fix)}, neg_z={neg_cnt}/23)",
        "R2": round(r2_score(rt110_true[ood_a_te], p_fix), 3),
        "RMSE": round(root_mean_squared_error(rt110_true[ood_a_te], p_fix), 3),
        "MAE": round(mean_absolute_error(rt110_true[ood_a_te], p_fix), 3),
    })
    if a_fix == 20.0:
        p_nn = rt25[ood_a_te] * np.exp(np.clip(np.maximum(z_fix, 0.0), 0.0, 2.5))
        mh_audit_rows.append({
            "Audit_Block": f"True OOD Task A2 Ridge Alpha Sensitivity (n={int(ood_a_te.sum())})",
            "Target_Model": "SA-MRML-Ridge (fixed alpha=20 + structural max(z,0))",
            "R2": round(r2_score(rt110_true[ood_a_te], p_nn), 3),
            "RMSE": round(root_mean_squared_error(rt110_true[ood_a_te], p_nn), 3),
            "MAE": round(mean_absolute_error(rt110_true[ood_a_te], p_nn), 3),
        })

# Quantitative ET vs RF Leaf-Routing Audit on True OOD (R2-M2 empirical mechanism proof!)
Xtr_o, Xte_o = cl_ood.transform(Xa[ood_a_tr]), cl_ood.transform(Xa[ood_a_te])
ytr_o = df_a["z_110"].values[ood_a_tr]
proc_tr_o = df_a["proc"].values[ood_a_tr]
leaf_audit_rows = []
for m_lbl, m_est in [
    ("SA-MRML-ET (13f, random splits)", ExtraTreesRegressor(n_estimators=350, max_depth=9, min_samples_leaf=2, random_state=42)),
    ("SA-MRML-RF (13f, greedy splits)", RandomForestRegressor(n_estimators=300, max_depth=8, min_samples_leaf=3, random_state=42)),
]:
    m_est.fit(Xtr_o, ytr_o)
    tr_leaves = m_est.apply(Xtr_o)  # (n_tr, n_trees)
    te_leaves = m_est.apply(Xte_o)  # (n_te, n_trees)
    f_o3, f_ps, f_pac = [], [], []
    for t_i in range(tr_leaves.shape[1]):
        for s_i in range(te_leaves.shape[0]):
            members = proc_tr_o[tr_leaves[:, t_i] == te_leaves[s_i, t_i]]
            if len(members):
                f_o3.append(np.mean(members == "O3"))
                f_ps.append(np.mean(members == "PAC+sPAC"))
                f_pac.append(np.mean(members == "PAC"))
    pr_l = rt25[ood_a_te] * np.exp(np.clip(m_est.predict(Xte_o), -1.0, 2.5))
    leaf_audit_rows.append({
        "Model": m_lbl,
        "OOD_R2": round(r2_score(rt110_true[ood_a_te], pr_l), 3),
        "OOD_RMSE": round(float(np.sqrt(mean_squared_error(rt110_true[ood_a_te], pr_l))), 3),
        "OOD_MAE": round(float(mean_absolute_error(rt110_true[ood_a_te], pr_l)), 3),
        "Mean_Pred_z": round(float(np.mean(m_est.predict(Xte_o))), 3),
        "True_Mean_z": round(float(np.mean(df_a["z_110"].values[ood_a_te])), 3),
        "Leaf_Frac_EarlyO3_pct": round(100.0 * float(np.mean(f_o3)), 1),
        "Leaf_Frac_PACl_sPAC_pct": round(100.0 * float(np.mean(f_ps)), 1),
        "Leaf_Frac_PACl_pct": round(100.0 * float(np.mean(f_pac)), 1),
    })

# Additional OOD Stress Test: Leave Highest-Load Flood PACl+sPAC Runs Out (Jul 9-10 & Jul 13-14, n=16)
hi_ps_runs = df_a[df_a["proc"] == "PAC+sPAC"].groupby("run_label")["rt_init"].median().nlargest(2).index.tolist()
ood_ps_te = df_a["run_label"].isin(hi_ps_runs).values
ood_ps_tr = ~ood_ps_te
for m_lbl, mode_p, ln in [
    ("Persistence at 25 min", "Pers", None),
    ("Direct-Log-ET", "Direct-Log", "ET"),
    ("SA-ARML-Huber", "SA-ARML", "Huber"),
    ("SA-MRML-Ridge (inner-CV)", "SA-MRML", "Ridge"),
    ("SA-MRML-ET", "SA-MRML", "ET"),
]:
    if mode_p == "Pers":
        pr_ps = rt25[ood_ps_te]
    else:
        mfn_i = dict(make_learners(42))[ln]
        if mode_p == "Direct-Log":
            pm, _, _ = fit_predict_1d(mfn_i, ln, Xa[ood_ps_tr], np.log(rt110_true[ood_ps_tr]), Xa[ood_ps_te], ga[ood_ps_tr], CURV_COL_A)
            pr_ps = np.exp(np.clip(pm, -1.0, 5.0))
        elif mode_p == "SA-ARML":
            pm, _, _ = fit_predict_1d(mfn_i, ln, Xa[ood_ps_tr], df_a["dRt_110"].values[ood_ps_tr], Xa[ood_ps_te], ga[ood_ps_tr], CURV_COL_A)
            pr_ps = np.clip(rt25[ood_ps_te] + pm, 0.2, None)
        else:
            pm, _, _ = fit_predict_1d(mfn_i, ln, Xa[ood_ps_tr], df_a["z_110"].values[ood_ps_tr], Xa[ood_ps_te], ga[ood_ps_tr], CURV_COL_A)
            pr_ps = rt25[ood_ps_te] * np.exp(np.clip(pm, -1.0, 2.5))
    mh_audit_rows.append({
        "Audit_Block": f"Second OOD Stress Test: Leave 2 Highest-Load PACl+sPAC Runs Out (n={int(ood_ps_te.sum())})",
        "Target_Model": m_lbl,
        "R2": round(r2_score(rt110_true[ood_ps_te], pr_ps), 3),
        "RMSE": round(root_mean_squared_error(rt110_true[ood_ps_te], pr_ps), 3),
        "MAE": round(mean_absolute_error(rt110_true[ood_ps_te], pr_ps), 3),
    })

# Feature-Space Ablations: Pure-Hydraulic 10-Feature (No Doses) & Low-VIF 9-Feature Orthogonal Basis (R2-M4)
FEAT_A_10HYD = FEAT_A[:10]
FEAT_A_9VIF  = ["log_rt_25", "log_dR_early", "dLp_dt_early", "dQ_dt_early", "dTMP_dt_early", "early_curv", "pacl", "spac", "o3"]
for ab_lbl, fcols in [("Pure-Hydraulic 10-Feat (No Doses)", FEAT_A_10HYD), ("Low-VIF 9-Feat Basis (Max VIF<10)", FEAT_A_9VIF)]:
    Xab = df_a[fcols].replace([np.inf, -np.inf], np.nan).fillna(0.0).values
    cc_ab = [fcols.index("early_curv")]
    # 6-fold CV
    oof_ab = np.zeros_like(rt110_true)
    for tr, te in gkf.split(Xab, rt110_true, ga):
        pm, _, _ = fit_predict_1d(make_learners(42)[3][1], "ET", Xab[tr], df_a["z_110"].values[tr], Xab[te], ga[tr], cc_ab)
        oof_ab[te] = rt25[te] * np.exp(np.clip(pm, -1.0, 2.5))
    mh_audit_rows.append({
        "Audit_Block": "Feature Ablation Task A2 (6-Fold CV, n=158)",
        "Target_Model": f"SA-MRML-ET [{ab_lbl}]",
        "R2": round(r2_score(rt110_true, oof_ab), 3),
        "RMSE": round(root_mean_squared_error(rt110_true, oof_ab), 3),
        "MAE": round(mean_absolute_error(rt110_true, oof_ab), 3),
    })
    # True OOD
    pm_o, _, _ = fit_predict_1d(make_learners(42)[3][1], "ET", Xab[ood_a_tr], df_a["z_110"].values[ood_a_tr], Xab[ood_a_te], ga[ood_a_tr], cc_ab)
    pr_o = rt25[ood_a_te] * np.exp(np.clip(pm_o, -1.0, 2.5))
    mh_audit_rows.append({
        "Audit_Block": f"Feature Ablation Task A2 (True OOD, n={int(ood_a_te.sum())})",
        "Target_Model": f"SA-MRML-ET [{ab_lbl}]",
        "R2": round(r2_score(rt110_true[ood_a_te], pr_o), 3),
        "RMSE": round(root_mean_squared_error(rt110_true[ood_a_te], pr_o), 3),
        "MAE": round(mean_absolute_error(rt110_true[ood_a_te], pr_o), 3),
    })

# 20-seed robustness audit on True OOD Task A2 (13-feat vs 15-feat SA-MRML-ET; seeds 0..19)
for feat_lbl, X_mat in [("13f pure dose", Xa), ("15f w/ dummies", Xa15)]:
    s_r2, s_rmse, s_mae = [], [], []
    for sd in range(20):
        cl_s = FoldQuantileClipper(CURV_COL_A).fit(X_mat[ood_a_tr])
        et_s = ExtraTreesRegressor(n_estimators=350, max_depth=9, min_samples_leaf=2, random_state=sd)
        et_s.fit(cl_s.transform(X_mat[ood_a_tr]), df_a["z_110"].values[ood_a_tr])
        p_s = rt25[ood_a_te] * np.exp(np.clip(et_s.predict(cl_s.transform(X_mat[ood_a_te])), -1.0, 2.5))
        s_r2.append(r2_score(rt110_true[ood_a_te], p_s))
        s_rmse.append(root_mean_squared_error(rt110_true[ood_a_te], p_s))
        s_mae.append(mean_absolute_error(rt110_true[ood_a_te], p_s))
    mh_audit_rows.append({
        "Audit_Block": f"True OOD Task A2 20-Seed Robustness (seeds 0-19, n={int(ood_a_te.sum())})",
        "Target_Model": f"SA-MRML-ET ({feat_lbl}; R2 range {min(s_r2):.3f}-{max(s_r2):.3f}, SD {np.std(s_r2):.3f})",
        "R2": round(float(np.median(s_r2)), 3),
        "RMSE": round(float(np.median(s_rmse)), 3),
        "MAE": round(float(np.median(s_mae)), 3),
    })

ood_pred_df.to_csv(os.path.join(DATA_OUT, "oof_ood_predictions.csv"), index=False, encoding="utf-8-sig")

# Complete 6-learner Task B1 True OOD (n_test = 21 hardened late-autumn transitions)
mh_audit_rows.append({
    "Audit_Block": f"True OOD Task B1 (Leave All 3 Late-O3 Runs Out, n={int(ood_b_te.sum())})",
    "Target_Model": "Physics Zero-Drift Baseline",
    "R2": round(r2_score(rt2_true[ood_b_te], rt1_i[ood_b_te]), 3),
    "RMSE": round(root_mean_squared_error(rt2_true[ood_b_te], rt1_i[ood_b_te]), 3),
    "MAE": round(mean_absolute_error(rt2_true[ood_b_te], rt1_i[ood_b_te]), 3),
})
for paradigm in ["Direct-Log", "SA-ARML", "SA-MRML"]:
    for lname, mfn in make_learners(42):
        if paradigm == "Direct-Log":
            pm, _, _ = fit_predict_1d(mfn, lname, Xb[ood_b_tr], np.log(rt2_true[ood_b_tr]), Xb[ood_b_te], gb[ood_b_tr], None)
            pr_ood = np.exp(np.clip(pm, -1.0, 5.0))
        elif paradigm == "SA-ARML":
            pm, _, _ = fit_predict_1d(mfn, lname, Xb[ood_b_tr], (rt2_true - rt1_i)[ood_b_tr], Xb[ood_b_te], gb[ood_b_tr], None)
            pr_ood = np.clip(rt1_i[ood_b_te] + pm, 0.2, None)
        else:
            pm, _, _ = fit_predict_1d(mfn, lname, Xb[ood_b_tr], z_true[ood_b_tr], Xb[ood_b_te], gb[ood_b_tr], None)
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
# 5b. R2-M1/M2/M5 DEEP DIAGNOSTICS TABLE: STRATIFIED CV, CLUSTERED LATE-O3 CV,
#     PER-REGIME DISAGGREGATED ACCURACY, CONFORMAL COVERAGE (REGIME/CHRONO/OOD) & LEAF ROUTING
# ==============================================================================
s7b_rows = []
# (1) StratifiedGroupKFold (6 folds balanced by proc)
sgkf = StratifiedGroupKFold(n_splits=6)
proc_codes = pd.Categorical(df_a["proc"]).codes
oof_sg_et, oof_sg_rg, oof_sg_dir = np.zeros_like(rt110_true), np.zeros_like(rt110_true), np.zeros_like(rt110_true)
for tr, te in sgkf.split(Xa, proc_codes, ga):
    pm, _, _ = fit_predict_1d(make_learners(42)[3][1], "ET", Xa[tr], df_a["z_110"].values[tr], Xa[te], ga[tr], CURV_COL_A)
    oof_sg_et[te] = rt25[te] * np.exp(np.clip(pm, -1.0, 2.5))
    pm, _, _ = fit_predict_1d(make_learners(42)[0][1], "Ridge", Xa[tr], df_a["z_110"].values[tr], Xa[te], ga[tr], CURV_COL_A)
    oof_sg_rg[te] = rt25[te] * np.exp(np.clip(pm, -1.0, 2.5))
    pm, _, _ = fit_predict_1d(make_learners(42)[3][1], "ET", Xa[tr], np.log(rt110_true[tr]), Xa[te], ga[tr], CURV_COL_A)
    oof_sg_dir[te] = np.exp(np.clip(pm, -1.0, 5.0))
for mlbl, pred in [("SA-MRML-ET", oof_sg_et), ("SA-MRML-Ridge", oof_sg_rg), ("Direct-Log-ET", oof_sg_dir)]:
    s7b_rows.append({"Audit_Block": "StratifiedGroupKFold (6-Fold Regime-Balanced CV, n=158)", "Subgroup_or_Model": mlbl,
                     "N": 158, "R2": round(r2_score(rt110_true, pred), 3), "RMSE": round(root_mean_squared_error(rt110_true, pred), 3),
                     "MAE": round(mean_absolute_error(rt110_true, pred), 3), "Extra_Metric": "Balanced proc distribution across all 6 folds"})

# (2) Episode-Clustered CV (all 3 Late-O3 runs merged into ONE cluster -> zero temporal-neighbor leakage!)
ga_ep = np.where((df_a["proc"] == "O3") & (df_a["stage"] == "Late"), "O3_Late_SingleEpisode", ga)
oof_ep_et, oof_ep_rg, oof_ep_dir = np.zeros_like(rt110_true), np.zeros_like(rt110_true), np.zeros_like(rt110_true)
for tr, te in GroupKFold(n_splits=6).split(Xa, rt110_true, ga_ep):
    pm, _, _ = fit_predict_1d(make_learners(42)[3][1], "ET", Xa[tr], df_a["z_110"].values[tr], Xa[te], ga_ep[tr], CURV_COL_A)
    oof_ep_et[te] = rt25[te] * np.exp(np.clip(pm, -1.0, 2.5))
    pm, _, _ = fit_predict_1d(make_learners(42)[0][1], "Ridge", Xa[tr], df_a["z_110"].values[tr], Xa[te], ga_ep[tr], CURV_COL_A)
    oof_ep_rg[te] = rt25[te] * np.exp(np.clip(pm, -1.0, 2.5))
    pm, _, _ = fit_predict_1d(make_learners(42)[3][1], "ET", Xa[tr], np.log(rt110_true[tr]), Xa[te], ga_ep[tr], CURV_COL_A)
    oof_ep_dir[te] = np.exp(np.clip(pm, -1.0, 5.0))
for mlbl, pred in [("SA-MRML-ET", oof_ep_et), ("SA-MRML-Ridge", oof_ep_rg), ("Direct-Log-ET", oof_ep_dir)]:
    s7b_rows.append({"Audit_Block": "Episode-Clustered CV (All 3 Late-O3 Runs in 1 Fold, n=158)", "Subgroup_or_Model": mlbl,
                     "N": 158, "R2": round(r2_score(rt110_true, pred), 3), "RMSE": round(root_mean_squared_error(rt110_true, pred), 3),
                     "MAE": round(mean_absolute_error(rt110_true, pred), 3), "Extra_Metric": "Eliminates cross-fold temporal neighbor leakage in Oct 18-21"})

# (3) 4-Regime Disaggregated Task A2 Accuracy & Cross-Conformal Coverage (R2-M1 & R2-M5)
rgrp_a = np.where(df_a["proc"] == "O3", np.where(df_a["stage"] == "Early", "O3 Early", "O3 Late"), np.where(df_a["proc"] == "PAC", "PACl", "PACl+sPAC"))
for rg in ["PACl", "PACl+sPAC", "O3 Early", "O3 Late"]:
    m = (rgrp_a == rg)
    yt = rt110_true[m]
    p_et = oof_a_store["Rt_SA-MRML-ET"].values[m]
    p_dir = oof_a_store["Rt_Direct-Log-ET"].values[m]
    lo_c, hi_c = oof_a_store["Rt_SA-MRML-ET_cp_lo"].values[m], oof_a_store["Rt_SA-MRML-ET_cp_hi"].values[m]
    p95, nmp, mrw = uq_metrics(yt, lo_c, hi_c)
    s7b_rows.append({
        "Audit_Block": "Per-Regime Task A2 CV & Cross-Conformal Coverage",
        "Subgroup_or_Model": f"{rg}: SA-MRML-ET vs Direct-Log-ET",
        "N": int(m.sum()), "R2": round(r2_score(yt, p_et), 3),
        "RMSE": round(root_mean_squared_error(yt, p_et), 3), "MAE": round(mean_absolute_error(yt, p_et), 3),
        "Extra_Metric": f"Dir-Log MAE={mean_absolute_error(yt, p_dir):.3f} | CP PICP95={p95:.1f}%, MedW={mrw:.0f}%",
    })

# (4) Cross-Conformal Coverage on Chronological Holdout (n=52) & True OOD (n=23) (R2-M5)
for sp_lbl, idx_tr, idx_te in [
    ("Cross-Conformal UQ on 6-Run Chrono Holdout", tr_c, te_c),
    ("Cross-Conformal UQ on True Leave-Hardened-O3 OOD", np.where(ood_a_tr)[0], np.where(ood_a_te)[0]),
]:
    ytr_s = df_a["z_110"].values[idx_tr]
    in_res = np.zeros(len(idx_tr))
    for itr, ite in GroupKFold(n_splits=5).split(Xa[idx_tr], ytr_s, ga[idx_tr]):
        ic = FoldQuantileClipper(CURV_COL_A).fit(Xa[idx_tr][itr])
        im = make_learners(42)[3][1]().fit(ic.transform(Xa[idx_tr][itr]), ytr_s[itr])
        in_res[ite] = np.abs(ytr_s[ite] - im.predict(ic.transform(Xa[idx_tr][ite])))
    q95_s = float(np.quantile(in_res, min(1.0, np.ceil(0.95 * (len(idx_tr) + 1)) / len(idx_tr))))
    pm_s, _, _ = fit_predict_1d(make_learners(42)[3][1], "ET", Xa[idx_tr], ytr_s, Xa[idx_te], ga[idx_tr], CURV_COL_A)
    pr_s = rt25[idx_te] * np.exp(np.clip(pm_s, -1.0, 2.5))
    lo_s = rt25[idx_te] * np.exp(np.clip(pm_s - q95_s, -1.5, 3.0))
    hi_s = rt25[idx_te] * np.exp(np.clip(pm_s + q95_s, -1.0, 3.5))
    p95_s, nmp_s, mrw_s = uq_metrics(rt110_true[idx_te], lo_s, hi_s)
    s7b_rows.append({
        "Audit_Block": sp_lbl, "Subgroup_or_Model": "SA-MRML-ET (+CP)",
        "N": int(len(idx_te)), "R2": round(r2_score(rt110_true[idx_te], pr_s), 3),
        "RMSE": round(root_mean_squared_error(rt110_true[idx_te], pr_s), 3), "MAE": round(mean_absolute_error(rt110_true[idx_te], pr_s), 3),
        "Extra_Metric": f"q95={q95_s:.3f} | PICP95={p95_s:.1f}%, NMPIW={nmp_s:.1f}%, MedW={mrw_s:.0f}%",
    })

# (5) ET vs RF Leaf-Routing Quantitative Mechanism Audit on True OOD (R2-M2)
for lr in leaf_audit_rows:
    s7b_rows.append({
        "Audit_Block": "True OOD Leaf-Routing Mechanism Audit (n=23)",
        "Subgroup_or_Model": lr["Model"], "N": 23, "R2": lr["OOD_R2"],
        "RMSE": lr["OOD_RMSE"], "MAE": lr["OOD_MAE"],
        "Extra_Metric": (
            f"Pred/true mean z={lr['Mean_Pred_z']:.3f}/{lr['True_Mean_z']:.3f}; "
            f"leaf mix: Early-O3={lr['Leaf_Frac_EarlyO3_pct']:.1f}%, "
            f"PACl+sPAC={lr['Leaf_Frac_PACl_sPAC_pct']:.1f}%, PACl={lr['Leaf_Frac_PACl_pct']:.1f}%"
        ),
    })

pd.DataFrame(s7b_rows).to_csv(os.path.join(TBL_OUT, "Table_S7b_CV_Stratified_Clustered_and_PerRegime_Audit.csv"), index=False, encoding="utf-8-sig")

# ==============================================================================
# 6. RUN-CLUSTERED + CYCLE WILCOXON TESTS WITH HOLM-BONFERRONI (Table S8)
# ==============================================================================
w_specs = [
    ("A1_Horizon_V110",  "SA-ARML-ET", "Physics Const-Flow",  v110_true,  oof_a_store, "V_SA-ARML-ET",      "V_base_lin"),
    ("A1_Horizon_V110",  "Direct-ET",  "Physics Const-Flow",  v110_true,  oof_a_store, "V_Direct-ET",       "V_base_lin"),
    ("A1_Horizon_V110",  "SA-ARML-ET", "Direct-ET",           v110_true,  oof_a_store, "V_SA-ARML-ET",      "V_Direct-ET"),
    ("A1_Horizon_V110",  "SA-ARML-ET", "SA-MRML-ET",          v110_true,  oof_a_store, "V_SA-ARML-ET",      "V_SA-MRML-ET"),
    ("A2_Horizon_Rt110", "SA-MRML-ET", "Persistence at 25m",  rt110_true, oof_a_store, "Rt_SA-MRML-ET",     "rt_base_25"),
    ("A2_Horizon_Rt110", "SA-MRML-ET", "Linear-Slope (dRt/dv)", rt110_true, oof_a_store, "Rt_SA-MRML-ET",   "rt_base_lin_dv"),
    ("A2_Horizon_Rt110", "SA-MRML-ET", "Direct-Log-ET",       rt110_true, oof_a_store, "Rt_SA-MRML-ET",     "Rt_Direct-Log-ET"),
    ("A2_Horizon_Rt110", "SA-MRML-ET", "SA-ARML-ET",          rt110_true, oof_a_store, "Rt_SA-MRML-ET",     "Rt_SA-ARML-ET"),
    ("A2_Horizon_Rt110", "SA-MRML-RF", "Direct-Log-RF",       rt110_true, oof_a_store, "Rt_SA-MRML-RF",     "Rt_Direct-Log-RF"),
    ("B1_PostBW_Rt2",    "SA-MRML-RF", "Direct-Log-RF",       rt2_true,   oof_b_store, "Rt2_SA-MRML-RF",    "Rt2_Direct-Log-RF"),
    ("B1_PostBW_Rt2",    "SA-MRML-RF", "Direct-Log-HGBR",     rt2_true,   oof_b_store, "Rt2_SA-MRML-RF",    "Rt2_Direct-Log-HGBR"),
    ("B1_PostBW_Rt2",    "SA-MRML-RF", "Direct-Log-GPR",      rt2_true,   oof_b_store, "Rt2_SA-MRML-RF",    "Rt2_Direct-Log-GPR"),
    ("B1_PostBW_Rt2",    "SA-ARML-RF", "Zero-Drift Baseline", rt2_true,   oof_b_store, "Rt2_SA-ARML-RF",    "rt1_init"),
    ("B1_PostBW_Rt2",    "SA-MRML-RF", "Zero-Drift Baseline", rt2_true,   oof_b_store, "Rt2_SA-MRML-RF",    "rt1_init"),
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
# 7. 13-FEATURE PRIMARY VS 15-FEATURE DUMMY-AUGMENTED TREESHAP AUDIT (Table S9)
# ==============================================================================
oof_r_15 = np.zeros_like(rt110_true)
shap_a2_15 = np.zeros_like(Xa15)
inter_a2_15 = []
for tr, te in gkf.split(Xa15, rt110_true, ga):
    ytr = df_a["z_110"].values[tr]
    cl15 = FoldQuantileClipper(CURV_COL_A).fit(Xa15[tr])
    Xtr15, Xte15 = cl15.transform(Xa15[tr]), cl15.transform(Xa15[te])
    m15 = ExtraTreesRegressor(n_estimators=350, max_depth=9, min_samples_leaf=2, random_state=42).fit(Xtr15, ytr)
    oof_r_15[te] = rt25[te] * np.exp(np.clip(m15.predict(Xte15), -1.0, 2.5))
    ex15 = shap.TreeExplainer(m15, feature_perturbation="tree_path_dependent")
    shap_a2_15[te] = ex15.shap_values(Xte15)
    inter_a2_15.append(ex15.shap_interaction_values(Xte15))

inter_13_mean = np.mean(np.abs(np.concatenate(shap_a2_sarm_et_inter, axis=0)), axis=0)
inter_15_mean = np.mean(np.abs(np.concatenate(inter_a2_15, axis=0)), axis=0)
imp_13 = np.mean(np.abs(shap_a2_sarm_et), axis=0)
imp_15 = np.mean(np.abs(shap_a2_15), axis=0)
rho_13_15, _ = spearmanr(imp_13, imp_15[:len(FEAT_A)])

def top_offdiag(mat, nms, k=3):
    pairs = []
    for i in range(len(nms)):
        for j in range(i + 1, len(nms)):
            pairs.append((float(mat[i, j]), f"{nms[i]} x {nms[j]}"))
    pairs.sort(reverse=True)
    return "; ".join([f"{lbl} ({v*1000:.2f}e-3)" for v, lbl in pairs[:k]])

s9_rows = []
for rank_13, ii in enumerate(np.argsort(imp_13)[::-1], 1):
    rank_15 = int(np.where(np.argsort(imp_15)[::-1] == ii)[0][0]) + 1
    s9_rows.append({
        "Feature": FEAT_A_PRETTY[ii],
        "Rank_13Feat_Primary": rank_13,
        "MeanAbsSHAP_13Feat_e3": round(float(imp_13[ii]) * 1000.0, 2),
        "Rank_15Feat_WithDummies": rank_15,
        "MeanAbsSHAP_15Feat_e3": round(float(imp_15[ii]) * 1000.0, 2),
        "Notes": (
            f"13-feat CV R2={r2_score(rt110_true, oof_a_store['Rt_SA-MRML-ET']):.3f}, MAE={mean_absolute_error(rt110_true, oof_a_store['Rt_SA-MRML-ET']):.3f} | "
            f"15-feat CV R2={r2_score(rt110_true, oof_r_15):.3f}, MAE={mean_absolute_error(rt110_true, oof_r_15):.3f} | "
            f"Spearman rho={rho_13_15:.3f}"
        ) if rank_13 == 1 else (
            f"Top-3 off-diag (13-feat primary): {top_offdiag(inter_13_mean, FEAT_A_PRETTY)}" if rank_13 == 2 else (
                f"Top-3 off-diag (15-feat w/ dummies): {top_offdiag(inter_15_mean, FEAT_A_15_PRETTY)}" if rank_13 == 3 else ""
            )
        ),
    })
# Exact Additive Group SHAP Aggregation (R2-M4: mitigating Darcy collinearity split dilution!)
grp_defs = [
    ("Group: Chemical Doses / Regime Identity (PACl, sPAC, O3)", [10, 11, 12]),
    ("Group: Early Hydraulic Kinetics (6 slope/curv features)", [1, 2, 3, 5, 7, 9]),
    ("Group: 25-min Hydraulic State & Load (Rt, Q, TMP, v25)", [0, 4, 6, 8]),
]
grp_shap_lines = []
for glbl, gidx in grp_defs:
    g_sum_abs = float(np.mean(np.abs(np.sum(shap_a2_sarm_et[:, gidx], axis=1)))) * 1000.0
    g_raw_sum = float(np.sum(imp_13[gidx])) * 1000.0
    grp_shap_lines.append(f"{glbl}: exact |sum phi|={g_sum_abs:.2f}e-3 (sum |phi|={g_raw_sum:.2f}e-3)")
    s9_rows.append({
        "Feature": glbl,
        "Rank_13Feat_Primary": 0,
        "MeanAbsSHAP_13Feat_e3": round(g_sum_abs, 2),
        "Rank_15Feat_WithDummies": 0,
        "MeanAbsSHAP_15Feat_e3": round(g_raw_sum, 2),
        "Notes": "Exact additive Group SHAP (col 3 = mean |sum_j phi_ij|; col 5 = sum_j mean |phi_ij|)",
    })
pd.DataFrame(s9_rows).to_csv(os.path.join(TBL_OUT, "Table_S9_SHAP_DoseOnly_Sensitivity.csv"), index=False, encoding="utf-8-sig")

full_df = pd.DataFrame(full_matrix_rows)
full_df.to_csv(os.path.join(TBL_OUT, "Table_S6_Full_ML_Benchmark_Matrix.csv"), index=False, encoding="utf-8-sig")
full_df.to_csv(os.path.join(TBL_OUT, "Table_3_LeakFree_PGML_Performance.csv"), index=False, encoding="utf-8-sig")

# Save PRIMARY 13-feature OOF TreeSHAP results (ZERO dummy pseudo-interaction!)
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
    shap_a_r_inter_mean=inter_13_mean,
)

# Concise verification summary
print("\n=== [v5 STAGE 2 SUMMARY: 13 PURE DOSE FEATURES + FOLD-QUANTILE CURVATURE CLIPPING] ===")
print(f"  Task A2 SA-MRML-Ridge inner-CV alphas across 6 folds: {ridge_cv_alphas_a2} | True OOD alpha: {ood_ridge_alpha}")
for tsk in ["A1_Horizon_V110 (m3)", "A2_Horizon_Rt110 (10^12 m-1)", "B1_PostBW_Rt2_init (10^12 m-1)"]:
    print(f"\n--- {tsk} (6-Fold CV) ---")
    sub = full_df[(full_df["Task"] == tsk) & (full_df["Validation"] == "6-Fold Run-Grouped CV")]
    print(sub[["Model", "R2", "RMSE", "MAE", "PICP95_pct", "NMPIW_pct", "Med_RelWidth_pct"]].to_string(index=False))

print("\n--- 6-Run Chrono Future Holdout (n=52) ---")
print(full_df[full_df["Validation"] == "Run-Grouped Chrono Future Holdout"][["Task", "Model", "R2", "RMSE", "MAE"]].to_string(index=False))

print("\n--- Multi-Horizon, Short-Cycle Sensitivity & Complete 6-Learner True OOD (Table S7) ---")
print(mh_audit_df.to_string(index=False))

print("\n--- Wilcoxon Tests (Table S8) ---")
print(w_df[["Task", "Model_A", "Model_B", "MAE_A", "MAE_B", "Delta_MAE_pct", "RunCluster_p_Holm", "Cycle_p_Holm"]].to_string(index=False))

print(f"\n--- Primary 13-Feat SHAP vs 15-Feat (Table S9) ---")
print(f"  13-feat CV R2={r2_score(rt110_true, oof_a_store['Rt_SA-MRML-ET']):.3f} vs 15-feat CV R2={r2_score(rt110_true, oof_r_15):.3f} | rho={rho_13_15:.3f}")
print(f"  Top-3 off-diag (13-feat primary): {top_offdiag(inter_13_mean, FEAT_A_PRETTY)}")
print(f"  Top-3 off-diag (15-feat dummies): {top_offdiag(inter_15_mean, FEAT_A_15_PRETTY)}")
print(f"  Max VIF Task A (13-feat): {pd.DataFrame(vif_rows).query('Task.str.startswith(\"Task A\")')['VIF'].max():.2f}")
print(f"  Max VIF Task B (12-feat): {pd.DataFrame(vif_rows).query('Task.str.startswith(\"Task B\")')['VIF'].max():.2f}")
print("\n--- R2 Deep Diagnostics (Stratified CV, Clustered CV, Per-Regime, Conformal Chrono/OOD, Leaf Routing) ---")
print(pd.DataFrame(s7b_rows).to_string(index=False))
print("\n--- Group SHAP Aggregation ---")
for gl in grp_shap_lines:
    print(" ", gl)
print("Stage 2 (v7) COMPLETED cleanly.")
