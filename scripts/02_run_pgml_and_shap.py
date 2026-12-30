"""
02_run_pgml_and_shap.py (v8 — Plan A Definitive: Episode-Clustered Primary CV, Incremental R2(dR),
                              Per-Regime Zero-Parameter Baselines, Symmetric Tree Capacity,
                              Physical-Bounded Mondrian Envelope, Full Dual-OOD, 20-Seed Median/IQR,
                              Short-Cycle Early-Warning & Leave-One-Group-Out Ablation)
====================================================================================================
Reproducible Stage-2 pipeline addressing every Reviewer 2 & Editorial Audit point:
  1. EPISODE-CLUSTERED 6-FOLD CV AS PRIMARY BENCHMARK (all 3 Oct 18-21 late-autumn hardened O3 runs
     merged into ONE cluster across Task A, Task B, Multi-Horizon, UQ, Wilcoxon, SHAP & Replay),
     completely eliminating cross-fold temporal-neighbor leakage from the main benchmark!
     (Standard 18-run GroupKFold & StratifiedGroupKFold archived in Table_S7b for comparison.)
  2. HONEST INCREMENTAL SKILL METRICS: Reports BOTH level-scale R2(Rt,110) AND increment-scale
     R2_Delta = R2(dR_{25->110}) alongside fold-internal Per-Regime Constant-Additive and
     Per-Regime Constant-Ratio zero-parameter baselines across CV and both OOD stress tests.
  3. SYMMETRIC TREE CAPACITY & 20-SEED MEDIAN/IQR REPORTING: Both RF and ET share identical tree
     capacity (n_estimators=300, max_depth=8, min_samples_leaf=3); Late-O3 OOD reports 20-seed
     median + IQR trajectories (saved in oof_ood_predictions.csv) rather than upper-extremum seed 42.
  4. COMPLETE DUAL OOD: (a) Leave-All-3-Late-O3-Runs-Out (n=23 Task A2, n=21 Task B1);
     (b) Leave-2-Highest-Load-PACl+sPAC-Runs-Out (Jul 9-10 & Jul 13-14, n=16; exact runs disclosed
     with all 6 base learners x 3 paradigms + per-regime zero-parameter baselines + R2_Delta).
  5. PHYSICALLY BOUNDED PER-REGIME (MONDRIAN) EMPIRICAL ENVELOPE: Enforces dead-end filtration
     monotonicity L_i = max(Rt,25, ...) eliminating non-physical L_i < Rt,25 intervals, and compares
     Global vs. Mondrian per-regime grouped-run calibration across CV, Temporal Tail Split & OOD.
  6. EXTREME OVERLOAD SHORT-CYCLE 25-MIN EARLY WARNING (Seg 200, 283, 299) + H=90 min RMSE root-cause.
  7. EXPLICIT 9-FEATURE LOW-VIF LIST + LEAVE-ONE-GROUP-OUT CV ABLATION validating Group SHAP.
  8. RENAMES "Chronological Future Holdout" -> "Within-Campaign Temporal Tail Split" & documents exact
     top-3 |dR_irr| jump transitions excluded in Fig. 3d (n=145).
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


def r2_delta(y_true, y_pred, anchor):
    """Incremental fouling R2 strictly on Delta R = Rt,110 - Rt,25 (removes state-anchor variance!)."""
    return float(r2_score(y_true - anchor, y_pred - anchor))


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
    """Symmetric tree capacity for RF and ET (both 300 trees, max_depth=8, min_samples_leaf=3)."""
    return [
        ("Ridge", lambda: Pipeline([("sc", StandardScaler()), ("m", Ridge(alpha=50.0))])),
        ("Huber", lambda: Pipeline([("sc", StandardScaler()), ("m", HuberRegressor(alpha=20.0, max_iter=500))])),
        ("RF",    lambda: RandomForestRegressor(n_estimators=300, max_depth=8, min_samples_leaf=3, random_state=seed)),
        ("ET",    lambda: ExtraTreesRegressor(n_estimators=300, max_depth=8, min_samples_leaf=3, random_state=seed)),
        ("HGBR",  lambda: HistGradientBoostingRegressor(max_iter=150, max_depth=4, learning_rate=0.04, min_samples_leaf=6, l2_regularization=2.0, random_state=seed)),
        ("GPR",   lambda: Pipeline([("sc", StandardScaler()), ("m", GaussianProcessRegressor(kernel=ConstantKernel(1.0)*Matern(length_scale=3.0, nu=1.5)+WhiteKernel(0.05), n_restarts_optimizer=3, random_state=seed, normalize_y=True))])),
    ]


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


# ==============================================================================
# 1. BUILD FIXED-HORIZON DATASETS (ALL 168 VALID CYCLES >=40m; CORE n=158 >=110m)
# ==============================================================================
cyc_map = {int(r.seg_id): r for _, r in cyc.iterrows()}
all_h_rows = []
for sid, g in plc[plc.active].groupby("seg_id"):
    if len(g) < 40 or sid not in cyc_map:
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

df_all40 = pd.DataFrame(all_h_rows).sort_values("t0").reset_index(drop=True)
df_all60 = df_all40[df_all40["dur_min"] >= 60].copy().reset_index(drop=True)
df_a     = df_all40[df_all40["dur_min"] >= 110].copy().reset_index(drop=True)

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
ga_raw = df_a["run_label"].values
# PRIMARY CV GROUPS: Episode-Clustered (all 3 Oct 18-21 late-autumn O3 runs in ONE cluster!)
ga = np.where((df_a["proc"] == "O3") & (df_a["stage"] == "Late"), "O3_Late_SingleEpisode", ga_raw)
gkf = GroupKFold(n_splits=6)

# Within-Campaign Temporal Tail Split (latest 2 COMPLETE runs per campaign; n=52/158)
run_starts = df_a.groupby(["proc", "run_label"])["t0"].min().reset_index().sort_values(["proc", "t0"])
tail_test_runs = set()
for proc, grp in run_starts.groupby("proc"):
    tail_test_runs.update(grp["run_label"].iloc[-2:].tolist())
tr_c = np.where(~df_a["run_label"].isin(tail_test_runs))[0]
te_c = np.where(df_a["run_label"].isin(tail_test_runs))[0]

# Export exact Episode-Clustered 6-Fold CV Assignment Table (Table S2 -> SI Table S3)
run_date_map, run_meta_map = {}, {}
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
        star = "*" if rl in tail_test_runs else ""
        extra = f", {run_meta_map[rl]}" if run_meta_map[rl] else ""
        parts.append(f"{sanitize_run_en(rl)}{star} [{run_date_map[rl]}{extra}, n={cnt}]")
    ep_note = " (All 3 Late-O3 runs clustered in 1 fold)" if "O3_Late_SingleEpisode" in set(ga[te]) else ""
    fold_rows.append({
        "CV_Fold": f"Fold {fold_i}",
        "N_TaskA_Cycles": int(len(te)),
        "Regimes_Included": ", ".join(sorted(sub_te["proc"].unique())) + ep_note,
        "Held_Out_Operating_Runs_with_Dates": "; ".join(parts),
    })
pd.DataFrame(fold_rows).to_csv(os.path.join(TBL_OUT, "Table_S2_CV_Fold_Assignment.csv"), index=False, encoding="utf-8-sig")

# ==============================================================================
# 2. COMPLETE 6 BASE LEARNERS x ALL PARADIGMS (PRIMARY EPISODE-CLUSTERED 6-FOLD CV)
# ==============================================================================
v110_true = df_a["V_110"].values
rt110_true = df_a["rt_110"].values
rt25 = df_a["rt_25"].values
V25 = df_a["V_25"].values
q25 = df_a["q_25"].values
proc_a = df_a["proc"].values
rem110_h = 85.0 / 60.0

# 25-min Empirical Linear-Slope Zero-Parameter Baselines (unified 3-25 min)
rt_lin_dt = rt25 + np.clip(df_a["sl_t25"].values, 0.0, None) * 85.0
dv_const_85 = (np.clip(q25, 0.05, None) * 1000.0 / 11.4) * (85.0 / 60.0)
rt_lin_dv = rt25 + np.clip(df_a["dRt_dv_early"].values, 0.0, None) * dv_const_85

# Fold-internal zero-parameter baselines (Global Const-Ratio + Per-Regime Const-Add & Const-Ratio!)
rt_const_ratio = np.zeros_like(rt110_true)
rt_perreg_add  = np.zeros_like(rt110_true)
rt_perreg_rat  = np.zeros_like(rt110_true)
for tr, te in gkf.split(Xa, rt110_true, ga):
    med_rat_g = float(np.median(rt110_true[tr] / np.clip(rt25[tr], 0.1, None)))
    rt_const_ratio[te] = rt25[te] * med_rat_g
    for pr in np.unique(proc_a[te]):
        m_tr = (proc_a[tr] == pr)
        m_te = te[proc_a[te] == pr]
        if m_tr.sum() > 0:
            rt_perreg_add[m_te] = rt25[m_te] + float(np.median(rt110_true[tr][m_tr] - rt25[tr][m_tr]))
            rt_perreg_rat[m_te] = rt25[m_te] * float(np.median(rt110_true[tr][m_tr] / np.clip(rt25[tr][m_tr], 0.1, None)))
        else:
            rt_perreg_add[m_te] = rt25[m_te] + float(np.median(rt110_true[tr] - rt25[tr]))
            rt_perreg_rat[m_te] = rt25[m_te] * med_rat_g

full_matrix_rows = []
oof_a_store = pd.DataFrame({
    "seg_id": df_a["seg_id"], "proc": df_a["proc"], "stage": df_a["stage"],
    "run_label": df_a["run_label"], "cv_group": ga,
    "V_110_true": v110_true, "rt_110_true": rt110_true,
    "V_base_lin": df_a["V_lin_110"].values, "rt_base_25": rt25,
    "rt_base_const_ratio": rt_const_ratio,
    "rt_base_perreg_add": rt_perreg_add,
    "rt_base_perreg_rat": rt_perreg_rat,
    "rt_base_lin_dt": rt_lin_dt, "rt_base_lin_dv": rt_lin_dv,
})

VAL_PRIMARY = "Episode-Clustered 6-Fold CV"
VAL_TAIL    = "Within-Campaign Temporal Tail Split"

# Physics baselines
full_matrix_rows.append({
    "Task": "A1_Horizon_V110 (m3)", "Validation": VAL_PRIMARY,
    "Paradigm": "Physics", "Base_Learner": "Const-Flow", "Model": "Physics Const-Flow Extrapolation",
    "R2": r2_score(v110_true, df_a["V_lin_110"]), "R2_Delta": r2_delta(v110_true, df_a["V_lin_110"].values, V25),
    "Log_R2": np.nan, "RMSE": root_mean_squared_error(v110_true, df_a["V_lin_110"]),
    "MAE": mean_absolute_error(v110_true, df_a["V_lin_110"]),
    "PICP95_pct": np.nan, "NMPIW_pct": np.nan, "Med_RelWidth_pct": np.nan,
})

for bname, blrn, bp in [
    ("Persistence at 25 min", "Persistence", rt25),
    ("Global Const-Ratio Anchor", "Const-Ratio", rt_const_ratio),
    ("Per-Regime Const-Additive Anchor", "PerReg-Add", rt_perreg_add),
    ("Per-Regime Const-Ratio Anchor", "PerReg-Ratio", rt_perreg_rat),
    ("Linear-Slope 25 min (dRt/dt)", "Linear-Slope-dt", rt_lin_dt),
    ("Linear-Slope 25 min (dRt/dv)", "Linear-Slope-dv", rt_lin_dv),
]:
    full_matrix_rows.append({
        "Task": "A2_Horizon_Rt110 (10^12 m-1)", "Validation": VAL_PRIMARY,
        "Paradigm": "Physics", "Base_Learner": blrn, "Model": bname,
        "R2": r2_score(rt110_true, bp), "R2_Delta": r2_delta(rt110_true, bp, rt25),
        "Log_R2": r2_score(np.log(rt110_true), np.log(np.clip(bp, 0.1, None))),
        "RMSE": root_mean_squared_error(rt110_true, bp),
        "MAE": mean_absolute_error(rt110_true, bp),
        "PICP95_pct": np.nan, "NMPIW_pct": np.nan, "Med_RelWidth_pct": np.nan,
    })

# Primary 13-feature OOF TreeSHAP arrays (Episode-Clustered CV!)
shap_a1_sarm_et = np.zeros_like(Xa)
shap_a1_dir_et  = np.zeros_like(Xa)
shap_a2_sarm_et = np.zeros_like(Xa)
shap_a2_dir_et  = np.zeros_like(Xa)
shap_a2_sarm_et_inter = []

# Global vs Mondrian Per-Regime Physically Lower-Bounded Empirical Envelopes (L_i >= Rt,25!)
oof_a2_et_cp_glob_lo = np.zeros_like(rt110_true)
oof_a2_et_cp_glob_hi = np.zeros_like(rt110_true)
oof_a2_et_cp_mond_lo = np.zeros_like(rt110_true)
oof_a2_et_cp_mond_hi = np.zeros_like(rt110_true)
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
                    oof_lo[te], oof_hi[te] = np.maximum(V25[te], pm - 1.96 * ps), pm + 1.96 * ps
                if lname == "ET":
                    cl = FoldQuantileClipper(CURV_COL_A).fit(Xa[tr])
                    shap_a1_dir_et[te] = shap.TreeExplainer(mdl, feature_perturbation="tree_path_dependent").shap_values(cl.transform(Xa[te]))
            elif paradigm == "SA-ARML":
                ytr = v110_true[tr] - V25[tr]
                pm, ps, mdl = fit_predict_1d(mfn, lname, Xa[tr], ytr, Xa[te], ga[tr], CURV_COL_A)
                oof_v[te] = V25[te] + pm
                if ps is not None:
                    oof_lo[te], oof_hi[te] = np.maximum(V25[te], V25[te] + pm - 1.96 * ps), V25[te] + pm + 1.96 * ps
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
            "Task": "A1_Horizon_V110 (m3)", "Validation": VAL_PRIMARY,
            "Paradigm": paradigm, "Base_Learner": lname, "Model": mname,
            "R2": r2_score(v110_true, oof_v), "R2_Delta": r2_delta(v110_true, oof_v, V25),
            "Log_R2": np.nan, "RMSE": root_mean_squared_error(v110_true, oof_v),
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
                    oof_lo[te], oof_hi[te] = np.maximum(rt25[te], pm - 1.96 * ps), pm + 1.96 * ps
            elif paradigm == "Direct-Log":
                pm, ps, mdl = fit_predict_1d(mfn, lname, Xa[tr], np.log(rt110_true[tr]), Xa[te], ga[tr], CURV_COL_A)
                oof_r[te] = np.exp(np.clip(pm, -1.0, 5.0))
                if ps is not None:
                    oof_lo[te], oof_hi[te] = np.maximum(rt25[te], np.exp(np.clip(pm - 1.96 * ps, -2.0, 5.0))), np.exp(np.clip(pm + 1.96 * ps, -1.0, 5.5))
                if lname == "ET":
                    cl = FoldQuantileClipper(CURV_COL_A).fit(Xa[tr])
                    shap_a2_dir_et[te] = shap.TreeExplainer(mdl, feature_perturbation="tree_path_dependent").shap_values(cl.transform(Xa[te]))
            elif paradigm == "SA-ARML":
                ytr = df_a["dRt_110"].values[tr]
                pm, ps, mdl = fit_predict_1d(mfn, lname, Xa[tr], ytr, Xa[te], ga[tr], CURV_COL_A)
                oof_r[te] = np.clip(rt25[te] + pm, 0.2, None)
                if ps is not None:
                    oof_lo[te], oof_hi[te] = np.maximum(rt25[te], rt25[te] + pm - 1.96 * ps), rt25[te] + pm + 1.96 * ps
            else:  # SA-MRML
                ytr = df_a["z_110"].values[tr]
                pm, ps, mdl = fit_predict_1d(mfn, lname, Xa[tr], ytr, Xa[te], ga[tr], CURV_COL_A)
                if lname == "Ridge":
                    ridge_cv_alphas_a2.append(float(mdl.chosen_alpha_))
                oof_r[te] = rt25[te] * np.exp(np.clip(pm, -1.0, 2.5))
                if ps is not None:
                    oof_lo[te] = np.maximum(rt25[te], rt25[te] * np.exp(np.clip(pm - 1.96 * ps, -1.5, 3.0)))
                    oof_hi[te] = rt25[te] * np.exp(np.clip(pm + 1.96 * ps, -1.0, 3.5))
                if lname == "ET":
                    cl = FoldQuantileClipper(CURV_COL_A).fit(Xa[tr])
                    Xte_c = cl.transform(Xa[te])
                    expl = shap.TreeExplainer(mdl, feature_perturbation="tree_path_dependent")
                    shap_a2_sarm_et[te] = expl.shap_values(Xte_c)
                    shap_a2_sarm_et_inter.append(expl.shap_interaction_values(Xte_c))
                    # Inner 5-fold grouped residual calibration (Global & Per-Regime Mondrian, L_i >= Rt,25!)
                    n_grp_tr = len(np.unique(ga[tr]))
                    in_gkf = GroupKFold(n_splits=min(5, n_grp_tr))
                    in_res = np.zeros(len(tr))
                    for itr, ite in in_gkf.split(Xa[tr], ytr, ga[tr]):
                        ic = FoldQuantileClipper(CURV_COL_A).fit(Xa[tr][itr])
                        im = mfn().fit(ic.transform(Xa[tr][itr]), ytr[itr])
                        in_res[ite] = np.abs(ytr[ite] - im.predict(ic.transform(Xa[tr][ite])))
                    q95_g = float(np.quantile(in_res, min(1.0, np.ceil(0.95 * (len(tr) + 1)) / len(tr))))
                    oof_a2_et_cp_glob_lo[te] = np.maximum(rt25[te], rt25[te] * np.exp(np.clip(pm - q95_g, -1.5, 3.0)))
                    oof_a2_et_cp_glob_hi[te] = rt25[te] * np.exp(np.clip(pm + q95_g, -1.0, 3.5))
                    # Per-regime (Mondrian) calibration strictly inside training fold!
                    for idx_local, idx_global in enumerate(te):
                        pr_cur = proc_a[idx_global]
                        r_pr = in_res[proc_a[tr] == pr_cur]
                        if len(r_pr) >= 10:
                            q95_p = float(np.quantile(r_pr, min(1.0, np.ceil(0.95 * (len(r_pr) + 1)) / len(r_pr))))
                        else:
                            q95_p = q95_g
                        oof_a2_et_cp_mond_lo[idx_global] = max(rt25[idx_global], rt25[idx_global] * np.exp(np.clip(pm[idx_local] - q95_p, -1.5, 3.0)))
                        oof_a2_et_cp_mond_hi[idx_global] = rt25[idx_global] * np.exp(np.clip(pm[idx_local] + q95_p, -1.0, 3.5))

        if lname == "GPR":
            pr, nr, rr = uq_metrics(rt110_true, oof_lo, oof_hi)
            mname = f"{paradigm}-{lname} (+UQ)"
        elif paradigm == "SA-MRML" and lname == "ET":
            # Primary envelope: Mondrian per-regime physical-bounded (L_i >= Rt,25)!
            pr, nr, rr = uq_metrics(rt110_true, oof_a2_et_cp_mond_lo, oof_a2_et_cp_mond_hi)
            mname = "SA-MRML-ET (+Env)"
            oof_a_store["Rt_SA-MRML-ET_cp_lo"] = oof_a2_et_cp_mond_lo
            oof_a_store["Rt_SA-MRML-ET_cp_hi"] = oof_a2_et_cp_mond_hi
            oof_a_store["Rt_SA-MRML-ET_glob_lo"] = oof_a2_et_cp_glob_lo
            oof_a_store["Rt_SA-MRML-ET_glob_hi"] = oof_a2_et_cp_glob_hi
        else:
            pr, nr, rr = np.nan, np.nan, np.nan
            mname = f"{paradigm}-{lname}"

        oof_a_store[f"Rt_{paradigm}-{lname}"] = oof_r
        if lname == "GPR":
            oof_a_store[f"Rt_{paradigm}-{lname}_lo"] = oof_lo
            oof_a_store[f"Rt_{paradigm}-{lname}_hi"] = oof_hi
        full_matrix_rows.append({
            "Task": "A2_Horizon_Rt110 (10^12 m-1)", "Validation": VAL_PRIMARY,
            "Paradigm": paradigm, "Base_Learner": lname, "Model": mname,
            "R2": r2_score(rt110_true, oof_r), "R2_Delta": r2_delta(rt110_true, oof_r, rt25),
            "Log_R2": r2_score(np.log(rt110_true), np.log(oof_r)),
            "RMSE": root_mean_squared_error(rt110_true, oof_r),
            "MAE": mean_absolute_error(rt110_true, oof_r),
            "PICP95_pct": pr, "NMPIW_pct": nr, "Med_RelWidth_pct": rr,
        })

# Within-Campaign Temporal Tail Split (latest 2 runs per campaign; n=52/158)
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
        pm, ps, _ = fit_predict_1d(mfn, lname, Xa[tr_c], v110_true[tr_c], Xa[te_c], ga_raw[tr_c], CURV_COL_A)
        pv, nv, rv = uq_metrics(v110_true[te_c], np.maximum(V25[te_c], pm - 1.96*ps), pm + 1.96*ps) if ps is not None else (np.nan, np.nan, np.nan)
        pred_v = pm
    elif paradigm == "SA-ARML":
        pm, ps, _ = fit_predict_1d(mfn, lname, Xa[tr_c], v110_true[tr_c] - V25[tr_c], Xa[te_c], ga_raw[tr_c], CURV_COL_A)
        pred_v = V25[te_c] + pm
        pv, nv, rv = uq_metrics(v110_true[te_c], np.maximum(V25[te_c], pred_v - 1.96*ps), pred_v + 1.96*ps) if ps is not None else (np.nan, np.nan, np.nan)
    else:
        pm, ps, _ = fit_predict_1d(mfn, lname, Xa[tr_c], df_a["q_rat_110"].values[tr_c], Xa[te_c], ga_raw[tr_c], CURV_COL_A)
        pred_v = V25[te_c] + np.clip(q25[te_c] * pm, 0.05, None) * rem110_h
        if ps is not None:
            pv, nv, rv = uq_metrics(v110_true[te_c], V25[te_c]+np.clip(q25[te_c]*(pm-1.96*ps),0.02,None)*rem110_h, V25[te_c]+np.clip(q25[te_c]*(pm+1.96*ps),0.05,None)*rem110_h)
        else:
            pv = nv = rv = np.nan
    full_matrix_rows.append({
        "Task": "A1_Horizon_V110 (m3)", "Validation": VAL_TAIL,
        "Paradigm": paradigm, "Base_Learner": lname, "Model": f"{paradigm}-{lname}" + (" (+UQ)" if lname=="GPR" else ""),
        "R2": r2_score(v110_true[te_c], pred_v), "R2_Delta": r2_delta(v110_true[te_c], pred_v, V25[te_c]),
        "Log_R2": np.nan, "RMSE": root_mean_squared_error(v110_true[te_c], pred_v), "MAE": mean_absolute_error(v110_true[te_c], pred_v),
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
        pm, ps, _ = fit_predict_1d(mfn, lname, Xa[tr_c], np.log(rt110_true[tr_c]), Xa[te_c], ga_raw[tr_c], CURV_COL_A)
        pred_r = np.exp(pm)
        pr, nr, rr = uq_metrics(rt110_true[te_c], np.maximum(rt25[te_c], np.exp(pm-1.96*ps)), np.exp(pm+1.96*ps)) if ps is not None else (np.nan, np.nan, np.nan)
    elif paradigm == "SA-ARML":
        pm, ps, _ = fit_predict_1d(mfn, lname, Xa[tr_c], df_a["dRt_110"].values[tr_c], Xa[te_c], ga_raw[tr_c], CURV_COL_A)
        pred_r = np.clip(rt25[te_c] + pm, 0.2, None)
        pr = nr = rr = np.nan
    else:
        pm, ps, _ = fit_predict_1d(mfn, lname, Xa[tr_c], df_a["z_110"].values[tr_c], Xa[te_c], ga_raw[tr_c], CURV_COL_A)
        pred_r = rt25[te_c] * np.exp(np.clip(pm, -1.0, 2.5))
        if ps is not None:
            pr, nr, rr = uq_metrics(rt110_true[te_c], np.maximum(rt25[te_c], rt25[te_c]*np.exp(np.clip(pm-1.96*ps,-1.5,3.0))), rt25[te_c]*np.exp(np.clip(pm+1.96*ps,-1.0,3.5)))
        else:
            pr = nr = rr = np.nan
    full_matrix_rows.append({
        "Task": "A2_Horizon_Rt110 (10^12 m-1)", "Validation": VAL_TAIL,
        "Paradigm": paradigm, "Base_Learner": lname, "Model": f"{paradigm}-{lname}" + (" (+UQ)" if lname=="GPR" else ""),
        "R2": r2_score(rt110_true[te_c], pred_r), "R2_Delta": r2_delta(rt110_true[te_c], pred_r, rt25[te_c]),
        "Log_R2": r2_score(np.log(rt110_true[te_c]), np.log(pred_r)),
        "RMSE": root_mean_squared_error(rt110_true[te_c], pred_r), "MAE": mean_absolute_error(rt110_true[te_c], pred_r),
        "PICP95_pct": pr, "NMPIW_pct": nr, "Med_RelWidth_pct": rr,
    })

oof_a_store.to_csv(os.path.join(DATA_OUT, "oof_taskA_cycles.csv"), index=False, encoding="utf-8-sig")

# ==============================================================================
# 3. MULTI-HORIZON OOF FORECASTS (EPISODE-CLUSTERED CV!) + SHORT-CYCLE & SEG 200/283/299 AUDIT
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
        mv_pm, _, _ = fit_predict_1d(make_learners(42)[3][1], "ET", Xa[tr], df_a[f"V_{H}"].values[tr] - V25[tr], Xa[te], ga[tr], CURV_COL_A)
        ov[te] = np.clip(V25[te] + mv_pm, 0.1, None)
        mr_pm, _, _ = fit_predict_1d(make_learners(42)[3][1], "ET", Xa[tr], df_a[f"z_{H}"].values[tr], Xa[te], ga[tr], CURV_COL_A)
        or_[te] = rt25[te] * np.exp(np.clip(mr_pm, -1.0, 2.5))
        y_es = df_a[f"E_pump_{H}"].values[tr] / np.clip(df_a[f"V_{H}"].values[tr], 0.1, None)
        me_pm, _, _ = fit_predict_1d(make_learners(42)[3][1], "ET", Xa[tr], y_es, Xa[te], ga[tr], CURV_COL_A)
        oe[te] = np.clip(me_pm, 0.01, None) * ov[te]

        rv_pm, _, _ = fit_predict_1d(make_learners(42)[0][1], "Ridge", Xa[tr], df_a[f"V_{H}"].values[tr] - V25[tr], Xa[te], ga[tr], CURV_COL_A)
        ov_rg[te] = np.clip(V25[te] + rv_pm, 0.1, None)
        rr_pm, _, _ = fit_predict_1d(make_learners(42)[0][1], "Ridge", Xa[tr], df_a[f"z_{H}"].values[tr], Xa[te], ga[tr], CURV_COL_A)
        or_rg[te] = rt25[te] * np.exp(np.clip(rr_pm, -1.0, 2.5))
        re_pm, _, _ = fit_predict_1d(make_learners(42)[0][1], "Ridge", Xa[tr], y_es, Xa[te], ga[tr], CURV_COL_A)
        oe_rg[te] = np.clip(re_pm, 0.01, None) * ov_rg[te]

    mh_df[f"V_hat_{H}"] = ov; mh_df[f"rt_hat_{H}"] = or_; mh_df[f"E_pump_hat_{H}"] = oe
    mh_df[f"V_hat_ridge_{H}"] = ov_rg; mh_df[f"rt_hat_ridge_{H}"] = or_rg; mh_df[f"E_pump_hat_ridge_{H}"] = oe_rg
    for tlbl, yt, yp, anch in [
        (f"V_{H} (m3) [SA-ARML-ET]", df_a[f"V_{H}"].values, ov, V25),
        (f"Rt_{H} (10^12 m-1) [SA-MRML-ET]", df_a[f"rt_{H}"].values, or_, rt25),
        (f"Rt_{H} (10^12 m-1) [SA-MRML-Ridge]", df_a[f"rt_{H}"].values, or_rg, rt25),
        (f"E_pump_{H} (kWh) [V_hat * e_spec_ET]", df_a[f"E_pump_{H}"].values, oe, None),
    ]:
        mh_audit_rows.append({
            "Audit_Block": f"Multi-Horizon H={H} min (Episode-Clustered CV, n=158)",
            "Target_Model": tlbl,
            "R2": round(r2_score(yt, yp), 3),
            "R2_Delta": round(r2_delta(yt, yp, anch), 3) if anch is not None else np.nan,
            "RMSE": round(root_mean_squared_error(yt, yp), 4),
            "MAE": round(mean_absolute_error(yt, yp), 4),
        })

    # Short-cycle inclusion sensitivity (Episode-Clustered CV!) + root-cause diagnosis for H=90
    if H in (60, 90):
        df_elig = df_all40[df_all40["dur_min"] >= H].copy().reset_index(drop=True)
        Xe = df_elig[FEAT_A].replace([np.inf, -np.inf], np.nan).fillna(0.0).values
        ge = np.where((df_elig["proc"] == "O3") & (df_elig["stage"] == "Late"), "O3_Late_SingleEpisode", df_elig["run_label"].values)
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
            "R2_Delta": round(r2_delta(df_elig[f"V_{H}"].values, ove, V25e), 3),
            "RMSE": round(root_mean_squared_error(df_elig[f"V_{H}"].values, ove), 4),
            "MAE": round(mean_absolute_error(df_elig[f"V_{H}"].values, ove), 4),
        })
        mh_audit_rows.append({
            "Audit_Block": f"Short-Cycle Sensitivity H={H} min (all dur>={H}, n={len(df_elig)})",
            "Target_Model": f"Rt_{H} (10^12 m-1) [SA-MRML-ET, incl. short cycles]",
            "R2": round(r2_score(df_elig[f"rt_{H}"].values, ore), 3),
            "R2_Delta": round(r2_delta(df_elig[f"rt_{H}"].values, ore, rt25e), 3),
            "RMSE": round(root_mean_squared_error(df_elig[f"rt_{H}"].values, ore), 4),
            "MAE": round(mean_absolute_error(df_elig[f"rt_{H}"].values, ore), 4),
        })
        if H == 90:
            added_m = df_elig["dur_min"] < 110
            print("\n--- H=90 Short-Cycle Added Samples Diagnosis ---")
            for idx_add in np.where(added_m)[0]:
                ra = df_elig.iloc[idx_add]
                print(f"  Seg {int(ra['seg_id'])} ({ra['proc']}, dur={int(ra['dur_min'])}m): Rt25={ra['rt_25']:.2f}, True Rt90={ra['rt_90']:.2f}, Pred Rt90={ore[idx_add]:.2f}, err={ore[idx_add]-ra['rt_90']:+.2f}")

# Extreme Overload Short-Cycle 25-min Early-Warning Audit (Seg 200, 283, 299 -> R1-M6, R2-M5!)
short_10 = df_all40[df_all40["dur_min"] < 110].copy().reset_index(drop=True)
X_sh10 = short_10[FEAT_A].replace([np.inf, -np.inf], np.nan).fillna(0.0).values
ew_rows = []
for i_s, r_s in short_10.iterrows():
    sid_s = int(r_s["seg_id"])
    rl_s  = r_s["run_label"]
    # Train strictly on core cycles EXCLUDING this short cycle's own operating run!
    m_tr_s = (df_a["run_label"].values != rl_s)
    pm60, _, _ = fit_predict_1d(make_learners(42)[3][1], "ET", Xa[m_tr_s], df_a["z_60"].values[m_tr_s], X_sh10[i_s:i_s+1], ga[m_tr_s], CURV_COL_A)
    pm90, _, _ = fit_predict_1d(make_learners(42)[3][1], "ET", Xa[m_tr_s], df_a["z_90"].values[m_tr_s], X_sh10[i_s:i_s+1], ga[m_tr_s], CURV_COL_A)
    pm110, _, _ = fit_predict_1d(make_learners(42)[3][1], "ET", Xa[m_tr_s], df_a["z_110"].values[m_tr_s], X_sh10[i_s:i_s+1], ga[m_tr_s], CURV_COL_A)
    r25_s = float(r_s["rt_25"])
    p60_s = float(r25_s * np.exp(np.clip(pm60[0], -1.0, 2.5)))
    p90_s = float(r25_s * np.exp(np.clip(pm90[0], -1.0, 2.5)))
    p110_s = float(r25_s * np.exp(np.clip(pm110[0], -1.0, 2.5)))
    p_lbl_s = {"PAC": "PACl", "PAC+sPAC": "PACl+sPAC", "O3": "O3"}.get(r_s["proc"], r_s["proc"])
    ew_rows.append({
        "Seg_ID": sid_s, "Regime": p_lbl_s, "Dur_min": int(r_s["dur_min"]),
        "Rt_25": round(r25_s, 2), "Rt_act_end": round(float(r_s["rt_act"]), 2),
        "Pred_Rt60_OOF": round(p60_s, 2), "Pred_Rt90_OOF": round(p90_s, 2), "Pred_Rt110_OOF": round(p110_s, 2),
    })
ew_df = pd.DataFrame(ew_rows)
print("\n--- 25-min OOF Early-Warning Audit on All 10 Short Cycles (incl. Seg 200/283/299) ---")
print(ew_df.to_string(index=False))
for sid_key in (200, 283, 299):
    sub_ew = ew_df[ew_df["Seg_ID"] == sid_key]
    if len(sub_ew):
        rr_e = sub_ew.iloc[0]
        mh_audit_rows.append({
            "Audit_Block": "Short-Cycle 25-min OOF Early Warning (Leave-Own-Run-Out)",
            "Target_Model": f"Seg {sid_key} ({rr_e['Regime']}, dur={rr_e['Dur_min']}m): Rt,25={rr_e['Rt_25']} -> Obs end={rr_e['Rt_act_end']}",
            "R2": round(rr_e["Pred_Rt60_OOF"], 2),     # stored cleanly for summary; formatted properly in SI
            "R2_Delta": round(rr_e["Pred_Rt90_OOF"], 2),
            "RMSE": round(rr_e["Pred_Rt110_OOF"], 2),
            "MAE": round(rr_e["Pred_Rt90_OOF"] - rr_e["Rt_act_end"], 2),
        })
ew_df.to_csv(os.path.join(DATA_OUT, "oof_short_cycle_early_warning.csv"), index=False, encoding="utf-8-sig")

# A priori Keep-Set (cyc_set in {120, 180}) for both ET and Ridge (Episode-Clustered CV!)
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
for tlbl, yt, yp, anch in [
    ("V_set (m3) [SA-ARML-ET + cyc_set]", df_a["V_act"].values, ov_set, V25),
    ("V_set (m3) [SA-ARML-Ridge + cyc_set]", df_a["V_act"].values, ov_set_rg, V25),
    ("Rt_set (10^12 m-1) [SA-MRML-ET + cyc_set]", df_a["rt_act"].values, or_set, rt25),
    ("Rt_set (10^12 m-1) [SA-MRML-Ridge + cyc_set]", df_a["rt_act"].values, or_set_rg, rt25),
    ("E_pump_set (kWh) [V_hat_ET * e_spec_ET]", df_a["E_pump_act"].values, oe_set, None),
    ("E_pump_set (kWh) [V_hat_Ridge * e_spec_Ridge]", df_a["E_pump_act"].values, oe_set_rg, None),
]:
    mh_audit_rows.append({
        "Audit_Block": "Keep-Set Horizon (cyc_set in {120,180}, a priori, n=158)",
        "Target_Model": tlbl,
        "R2": round(r2_score(yt, yp), 3),
        "R2_Delta": round(r2_delta(yt, yp, anch), 3) if anch is not None else np.nan,
        "RMSE": round(root_mean_squared_error(yt, yp), 4),
        "MAE": round(mean_absolute_error(yt, yp), 4),
    })
mh_df.to_csv(os.path.join(DATA_OUT, "oof_multih_158.csv"), index=False, encoding="utf-8-sig")

# ==============================================================================
# 4. TASK B: STRICTLY PRE-BACKWASH COMPLETE 6 x 4 BENCHMARK (EPISODE-CLUSTERED CV!)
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
gb_raw = bw_v["run_label"].values
# PRIMARY EPISODE-CLUSTERED CV FOR TASK B TOO (ZERO late-autumn leakage!)
gb = np.where((bw_v["proc"] == "O3") & (bw_v["stage"] == "Late"), "O3_Late_SingleEpisode", gb_raw)
rt1_i, rt1_e = bw_v["rt1_init"].values, bw_v["rt1_end"].values
rt2_true, rrev_true, drop_true, z_true = bw_v["rt2_init"].values, bw_v["R_rev"].values, bw_v["Res_drop_frac"].values, bw_v["z_irr"].values

# Document exact top-3 |Delta R_irr| jump transitions excluded in Fig. 3d (n=145 -> AUDIT-02!)
jump_mag = np.abs(rt2_true - rt1_i)
top3_idx = np.argsort(jump_mag)[-3:][::-1]
print("\n--- Exact Top-3 |Delta R_irr| Transitions Excluded in Fig. 3d (n=145) ---")
for ti in top3_idx:
    rb = bw_v.iloc[ti]
    print(f"  Seg {int(rb['seg1'])}->{int(rb['seg2'])} ({rb['proc']} {rb['stage']}): Rt1_init={rb['rt1_init']:.2f} -> Rt2_init={rb['rt2_init']:.2f} (|dR_irr|={abs(rb['rt2_init']-rb['rt1_init']):.2f})")

vif_rows = compute_vif_table(Xa_df, "Task A (13 physical+dose features)") + compute_vif_table(Xb_df, "Task B (12 pre-backwash features)")
pd.DataFrame(vif_rows).to_csv(os.path.join(TBL_OUT, "Table_S5_Feature_VIF_and_Collinearity.csv"), index=False, encoding="utf-8-sig")

oof_b_store = pd.DataFrame({
    "seg1": bw_v["seg1"], "seg2": bw_v["seg2"], "proc": bw_v["proc"], "stage": bw_v["stage"],
    "run_label": bw_v["run_label"], "cv_group": gb,
    "rt1_init": rt1_i, "rt1_end": rt1_e,
    "rt2_true": rt2_true, "R_rev_true": rrev_true, "drop_true": drop_true, "z_irr_true": z_true,
})

for tsk, yt, yp, l2 in [
    ("B1_PostBW_Rt2_init (10^12 m-1)", rt2_true, rt1_i, r2_score(np.log(rt2_true), np.log(rt1_i))),
    ("B2_Reversible_R_rev (10^12 m-1)", rrev_true, rt1_e - rt1_i, np.nan),
]:
    full_matrix_rows.append({
        "Task": tsk, "Validation": VAL_PRIMARY,
        "Paradigm": "Physics", "Base_Learner": "Zero-Drift", "Model": "Physics Zero-Drift Baseline",
        "R2": r2_score(yt, yp), "R2_Delta": r2_delta(rt2_true, rt1_i, rt1_i) if "B1" in tsk else np.nan,
        "Log_R2": l2, "RMSE": root_mean_squared_error(yt, yp), "MAE": mean_absolute_error(yt, yp),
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
            "Task": "B1_PostBW_Rt2_init (10^12 m-1)", "Validation": VAL_PRIMARY,
            "Paradigm": paradigm, "Base_Learner": lname, "Model": mname,
            "R2": r2_score(rt2_true, oof_rt2), "R2_Delta": r2_delta(rt2_true, oof_rt2, rt1_i),
            "Log_R2": r2_score(np.log(rt2_true), np.log(oof_rt2)),
            "RMSE": root_mean_squared_error(rt2_true, oof_rt2), "MAE": mean_absolute_error(rt2_true, oof_rt2),
            "PICP95_pct": p95, "NMPIW_pct": nmp, "Med_RelWidth_pct": mrw,
        })
        if paradigm == "SA-MRML" and lname in ("RF", "ET", "Huber"):
            oof_rrev = rt1_e - oof_rt2
            full_matrix_rows.append({
                "Task": "B2_Reversible_R_rev (10^12 m-1)", "Validation": VAL_PRIMARY,
                "Paradigm": paradigm, "Base_Learner": lname, "Model": mname,
                "R2": r2_score(rrev_true, oof_rrev), "R2_Delta": np.nan,
                "Log_R2": np.nan, "RMSE": root_mean_squared_error(rrev_true, oof_rrev), "MAE": mean_absolute_error(rrev_true, oof_rrev),
                "PICP95_pct": np.nan, "NMPIW_pct": np.nan, "Med_RelWidth_pct": np.nan,
            })

oof_b_store.to_csv(os.path.join(DATA_OUT, "oof_taskB_backwash.csv"), index=False, encoding="utf-8-sig")

# ==============================================================================
# 5. COMPLETE DUAL OOD: (A) LEAVE ALL 3 LATE-O3 RUNS OUT (n=23 / 21) WITH 20-SEED MED/IQR
#                       (B) LEAVE 2 HIGHEST-LOAD PACl+sPAC RUNS OUT (n=16) ALL 6 LEARNERS!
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

med_rat_ood = float(np.median(rt110_true[ood_a_tr] / np.clip(rt25[ood_a_tr], 0.1, None)))
rt_const_ratio_ood = rt25[ood_a_te] * med_rat_ood
early_o3_tr = ood_a_tr & (df_a["proc"] == "O3") & (df_a["stage"] == "Early")
med_rat_eo3 = float(np.median(rt110_true[early_o3_tr] / np.clip(rt25[early_o3_tr], 0.1, None)))
med_add_eo3 = float(np.median(rt110_true[early_o3_tr] - rt25[early_o3_tr]))
rt_eo3_ratio_ood = rt25[ood_a_te] * med_rat_eo3
rt_eo3_add_ood   = rt25[ood_a_te] + med_add_eo3
ood_pred_df["ConstRatio_Anchor"]  = rt_const_ratio_ood
ood_pred_df["EarlyO3_ConstAdd"]   = rt_eo3_add_ood
ood_pred_df["EarlyO3_ConstRatio"] = rt_eo3_ratio_ood

for bname, bp in [
    ("Persistence at 25 min", rt25[ood_a_te]),
    (f"Global Const-Ratio Anchor ({med_rat_ood:.2f}x train med)", rt_const_ratio_ood),
    (f"Early-O3 Const-Ratio ({med_rat_eo3:.2f}x)", rt_eo3_ratio_ood),
    (f"Early-O3 Const-Additive (+{med_add_eo3:.2f})", rt_eo3_add_ood),
    ("Linear-Slope 25 min (dRt/dt)", rt_lin_dt[ood_a_te]),
    ("Linear-Slope 25 min (dRt/dv)", rt_lin_dv[ood_a_te]),
]:
    mh_audit_rows.append({
        "Audit_Block": f"True OOD Task A2 (Leave All 3 Late-O3 Runs Out, n={int(ood_a_te.sum())})",
        "Target_Model": bname,
        "R2": round(r2_score(rt110_true[ood_a_te], bp), 3),
        "R2_Delta": round(r2_delta(rt110_true[ood_a_te], bp, rt25[ood_a_te]), 3),
        "RMSE": round(root_mean_squared_error(rt110_true[ood_a_te], bp), 3),
        "MAE": round(mean_absolute_error(rt110_true[ood_a_te], bp), 3),
    })

# Complete 6-learner x {Direct-Log, SA-ARML, SA-MRML} on Late-O3 True OOD (20-seed median for RF/ET!)
ood_ridge_alpha = None
for paradigm in ["Direct-Log", "SA-ARML", "SA-MRML"]:
    for lname, _ in make_learners(42):
        seeds_use = list(range(20)) if lname in ("RF", "ET") else [42]
        seed_preds = []
        for sd in seeds_use:
            mfn_sd = dict(make_learners(sd))[lname]
            if paradigm == "Direct-Log":
                pm, _, mdl = fit_predict_1d(mfn_sd, lname, Xa[ood_a_tr], np.log(rt110_true[ood_a_tr]), Xa[ood_a_te], ga_raw[ood_a_tr], CURV_COL_A)
                pr_s = np.exp(np.clip(pm, -1.0, 5.0))
            elif paradigm == "SA-ARML":
                pm, _, mdl = fit_predict_1d(mfn_sd, lname, Xa[ood_a_tr], df_a["dRt_110"].values[ood_a_tr], Xa[ood_a_te], ga_raw[ood_a_tr], CURV_COL_A)
                pr_s = np.clip(rt25[ood_a_te] + pm, 0.2, None)
            else:
                pm, _, mdl = fit_predict_1d(mfn_sd, lname, Xa[ood_a_tr], df_a["z_110"].values[ood_a_tr], Xa[ood_a_te], ga_raw[ood_a_tr], CURV_COL_A)
                pr_s = rt25[ood_a_te] * np.exp(np.clip(pm, -1.0, 2.5))
                if lname == "Ridge":
                    ood_ridge_alpha = float(mdl.chosen_alpha_)
                    neg_z_icv = int(np.sum(pm < 0.0))
            seed_preds.append(pr_s)
        seed_mat = np.array(seed_preds)  # (n_seeds, 23)
        pr_med = np.median(seed_mat, axis=0)
        r2_list = [r2_score(rt110_true[ood_a_te], p) for p in seed_preds]
        dr2_list = [r2_delta(rt110_true[ood_a_te], p, rt25[ood_a_te]) for p in seed_preds]
        rmse_list = [root_mean_squared_error(rt110_true[ood_a_te], p) for p in seed_preds]
        mae_list = [mean_absolute_error(rt110_true[ood_a_te], p) for p in seed_preds]

        ood_pred_df[f"{paradigm}-{lname}"] = pr_med
        if paradigm == "SA-MRML" and lname == "ET":
            ood_pred_df["SA-MRML-ET_q25"] = np.percentile(seed_mat, 25, axis=0)
            ood_pred_df["SA-MRML-ET_q75"] = np.percentile(seed_mat, 75, axis=0)
            ood_pred_df["SA-MRML-ET_min"] = np.min(seed_mat, axis=0)
            ood_pred_df["SA-MRML-ET_max"] = np.max(seed_mat, axis=0)
        lbl = f"{paradigm}-{lname}" + (
            f" (20-seed med; range {min(r2_list):.3f} to {max(r2_list):.3f})" if len(seeds_use) > 1
            else (f" (inner-CV alpha={int(ood_ridge_alpha)}, neg_z={neg_z_icv}/23)" if (paradigm == "SA-MRML" and lname == "Ridge") else "")
        )
        mh_audit_rows.append({
            "Audit_Block": f"True OOD Task A2 (Leave All 3 Late-O3 Runs Out, n={int(ood_a_te.sum())})",
            "Target_Model": lbl,
            "R2": round(float(np.median(r2_list)), 3),
            "R2_Delta": round(float(np.median(dr2_list)), 3),
            "RMSE": round(float(np.median(rmse_list)), 3),
            "MAE": round(float(np.median(mae_list)), 3),
        })

# Explicit Ridge alpha sensitivity (alpha=20 vs 50 + structural max(z,0)) on Late-O3 OOD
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
        "R2_Delta": round(r2_delta(rt110_true[ood_a_te], p_fix, rt25[ood_a_te]), 3),
        "RMSE": round(root_mean_squared_error(rt110_true[ood_a_te], p_fix), 3),
        "MAE": round(mean_absolute_error(rt110_true[ood_a_te], p_fix), 3),
    })
    if a_fix == 20.0:
        p_nn = rt25[ood_a_te] * np.exp(np.clip(np.maximum(z_fix, 0.0), 0.0, 2.5))
        mh_audit_rows.append({
            "Audit_Block": f"True OOD Task A2 Ridge Alpha Sensitivity (n={int(ood_a_te.sum())})",
            "Target_Model": "SA-MRML-Ridge (fixed alpha=20 + structural max(z,0))",
            "R2": round(r2_score(rt110_true[ood_a_te], p_nn), 3),
            "R2_Delta": round(r2_delta(rt110_true[ood_a_te], p_nn, rt25[ood_a_te]), 3),
            "RMSE": round(root_mean_squared_error(rt110_true[ood_a_te], p_nn), 3),
            "MAE": round(mean_absolute_error(rt110_true[ood_a_te], p_nn), 3),
        })

# Quantitative ET vs RF Leaf-Routing Audit under SYMMETRIC capacity (300/8/3) averaged over 20 seeds!
Xtr_o, Xte_o = cl_ood.transform(Xa[ood_a_tr]), cl_ood.transform(Xa[ood_a_te])
ytr_o = df_a["z_110"].values[ood_a_tr]
proc_tr_o = df_a["proc"].values[ood_a_tr]
leaf_audit_rows = []
for m_lbl, cls_tree in [
    ("SA-MRML-ET (13f, symmetric 300/8/3, random splits)", ExtraTreesRegressor),
    ("SA-MRML-RF (13f, symmetric 300/8/3, greedy splits)", RandomForestRegressor),
]:
    r2_l, rmse_l, mae_l, mz_l, fo3_l, fps_l, fpac_l = [], [], [], [], [], [], []
    for sd in range(20):
        m_est = cls_tree(n_estimators=300, max_depth=8, min_samples_leaf=3, random_state=sd).fit(Xtr_o, ytr_o)
        tr_leaves = m_est.apply(Xtr_o)
        te_leaves = m_est.apply(Xte_o)
        f_o3, f_ps, f_pac = [], [], []
        for t_i in range(tr_leaves.shape[1]):
            for s_i in range(te_leaves.shape[0]):
                members = proc_tr_o[tr_leaves[:, t_i] == te_leaves[s_i, t_i]]
                if len(members):
                    f_o3.append(np.mean(members == "O3"))
                    f_ps.append(np.mean(members == "PAC+sPAC"))
                    f_pac.append(np.mean(members == "PAC"))
        z_pr = m_est.predict(Xte_o)
        pr_l = rt25[ood_a_te] * np.exp(np.clip(z_pr, -1.0, 2.5))
        r2_l.append(r2_score(rt110_true[ood_a_te], pr_l))
        rmse_l.append(root_mean_squared_error(rt110_true[ood_a_te], pr_l))
        mae_l.append(mean_absolute_error(rt110_true[ood_a_te], pr_l))
        mz_l.append(float(np.mean(z_pr)))
        fo3_l.append(100.0 * float(np.mean(f_o3)))
        fps_l.append(100.0 * float(np.mean(f_ps)))
        fpac_l.append(100.0 * float(np.mean(f_pac)))
    leaf_audit_rows.append({
        "Model": m_lbl,
        "OOD_R2": round(float(np.median(r2_l)), 3),
        "OOD_RMSE": round(float(np.median(rmse_l)), 3),
        "OOD_MAE": round(float(np.median(mae_l)), 3),
        "Mean_Pred_z": round(float(np.median(mz_l)), 3),
        "True_Mean_z": round(float(np.mean(df_a["z_110"].values[ood_a_te])), 3),
        "Leaf_Frac_EarlyO3_pct": round(float(np.mean(fo3_l)), 1),
        "Leaf_Frac_PACl_sPAC_pct": round(float(np.mean(fps_l)), 1),
        "Leaf_Frac_PACl_pct": round(float(np.mean(fpac_l)), 1),
    })

# SECOND INDEPENDENT OOD STRESS TEST: Leave 2 Highest-Load PACl+sPAC Runs Out (Jul 9-10 & Jul 13-14, n=16)
# COMPLETE 6 LEARNERS x 3 PARADIGMS + PER-REGIME ZERO-PARAMETER BASELINES + R2_Delta!
hi_ps_runs = df_a[df_a["proc"] == "PAC+sPAC"].groupby("run_label")["rt_init"].median().nlargest(2).index.tolist()
hi_ps_desc = ", ".join(f"{sanitize_run_en(r)} [{run_date_map[r]}]" for r in hi_ps_runs)
print(f"\n--- Second OOD Held-Out PACl+sPAC Runs (n=16): {hi_ps_desc} ---")
ood_ps_te = df_a["run_label"].isin(hi_ps_runs).values
ood_ps_tr = ~ood_ps_te
ps_tr_only = ood_ps_tr & (df_a["proc"] == "PAC+sPAC")
ps_add_med = float(np.median(rt110_true[ps_tr_only] - rt25[ps_tr_only]))
ps_rat_med = float(np.median(rt110_true[ps_tr_only] / np.clip(rt25[ps_tr_only], 0.1, None)))

for bname, bp in [
    ("Persistence at 25 min", rt25[ood_ps_te]),
    (f"PACl+sPAC Train Const-Additive (+{ps_add_med:.2f})", rt25[ood_ps_te] + ps_add_med),
    (f"PACl+sPAC Train Const-Ratio ({ps_rat_med:.2f}x)", rt25[ood_ps_te] * ps_rat_med),
    ("Linear-Slope 25 min (dRt/dv)", rt_lin_dv[ood_ps_te]),
]:
    mh_audit_rows.append({
        "Audit_Block": f"Second OOD: Leave 2 High-Load PACl+sPAC Runs Out (Jul 9-10 & Jul 13-14, n={int(ood_ps_te.sum())})",
        "Target_Model": bname,
        "R2": round(r2_score(rt110_true[ood_ps_te], bp), 3),
        "R2_Delta": round(r2_delta(rt110_true[ood_ps_te], bp, rt25[ood_ps_te]), 3),
        "RMSE": round(root_mean_squared_error(rt110_true[ood_ps_te], bp), 3),
        "MAE": round(mean_absolute_error(rt110_true[ood_ps_te], bp), 3),
    })

for mode_p in ["Direct-Log", "SA-ARML", "SA-MRML"]:
    for ln, _ in make_learners(42):
        seeds_use = list(range(20)) if ln in ("RF", "ET") else [42]
        r2_s, dr2_s, rmse_s, mae_s = [], [], [], []
        for sd in seeds_use:
            mfn_i = dict(make_learners(sd))[ln]
            if mode_p == "Direct-Log":
                pm, _, _ = fit_predict_1d(mfn_i, ln, Xa[ood_ps_tr], np.log(rt110_true[ood_ps_tr]), Xa[ood_ps_te], ga_raw[ood_ps_tr], CURV_COL_A)
                pr_ps = np.exp(np.clip(pm, -1.0, 5.0))
            elif mode_p == "SA-ARML":
                pm, _, _ = fit_predict_1d(mfn_i, ln, Xa[ood_ps_tr], df_a["dRt_110"].values[ood_ps_tr], Xa[ood_ps_te], ga_raw[ood_ps_tr], CURV_COL_A)
                pr_ps = np.clip(rt25[ood_ps_te] + pm, 0.2, None)
            else:
                pm, _, _ = fit_predict_1d(mfn_i, ln, Xa[ood_ps_tr], df_a["z_110"].values[ood_ps_tr], Xa[ood_ps_te], ga_raw[ood_ps_tr], CURV_COL_A)
                pr_ps = rt25[ood_ps_te] * np.exp(np.clip(pm, -1.0, 2.5))
            r2_s.append(r2_score(rt110_true[ood_ps_te], pr_ps))
            dr2_s.append(r2_delta(rt110_true[ood_ps_te], pr_ps, rt25[ood_ps_te]))
            rmse_s.append(root_mean_squared_error(rt110_true[ood_ps_te], pr_ps))
            mae_s.append(mean_absolute_error(rt110_true[ood_ps_te], pr_ps))
        mh_audit_rows.append({
            "Audit_Block": f"Second OOD: Leave 2 High-Load PACl+sPAC Runs Out (Jul 9-10 & Jul 13-14, n={int(ood_ps_te.sum())})",
            "Target_Model": f"{mode_p}-{ln}" + (" (20-seed med)" if len(seeds_use) > 1 else ""),
            "R2": round(float(np.median(r2_s)), 3),
            "R2_Delta": round(float(np.median(dr2_s)), 3),
            "RMSE": round(float(np.median(rmse_s)), 3),
            "MAE": round(float(np.median(mae_s)), 3),
        })

# Feature-Space Ablations (Explicit 9-feature list + Leave-One-Group-Out CV!)
FEAT_A_10HYD = FEAT_A[:10]
FEAT_A_9VIF  = ["log_rt_25", "log_dR_early", "dLp_dt_early", "dQ_dt_early", "dTMP_dt_early", "early_curv", "pacl", "spac", "o3"]
FEAT_A_NOKIN = ["log_rt_25", "q_25", "tmp_25", "v_spec_25", "pacl", "spac", "o3"]  # Drop 6 early kinetics
FEAT_A_NOSTA = ["log_dR_early", "dRt_dv_early", "dLp_dt_early", "dQ_dt_early", "dTMP_dt_early", "early_curv", "pacl", "spac", "o3"]  # Drop 4 25-min state/load
for ab_lbl, fcols in [
    ("Drop Doses: Pure-Hydraulic 10-Feat", FEAT_A_10HYD),
    ("Drop Early Kinetics (6 feat): 7-Feat State+Doses", FEAT_A_NOKIN),
    ("Drop 25-min State/Load (4 feat): 9-Feat Kinetics+Doses", FEAT_A_NOSTA),
    ("Low-VIF 9-Feat Basis (lnRt25, dlnRt, dLp, dQ, dTMP, curv, 3 doses; max VIF<10)", FEAT_A_9VIF),
]:
    Xab = df_a[fcols].replace([np.inf, -np.inf], np.nan).fillna(0.0).values
    cc_ab = [fcols.index("early_curv")] if "early_curv" in fcols else None
    oof_ab = np.zeros_like(rt110_true)
    for tr, te in gkf.split(Xab, rt110_true, ga):
        pm, _, _ = fit_predict_1d(make_learners(42)[3][1], "ET", Xab[tr], df_a["z_110"].values[tr], Xab[te], ga[tr], cc_ab)
        oof_ab[te] = rt25[te] * np.exp(np.clip(pm, -1.0, 2.5))
    mh_audit_rows.append({
        "Audit_Block": "Feature & Leave-Group-Out Ablation (Episode-Clustered CV, n=158)",
        "Target_Model": f"SA-MRML-ET [{ab_lbl}]",
        "R2": round(r2_score(rt110_true, oof_ab), 3),
        "R2_Delta": round(r2_delta(rt110_true, oof_ab, rt25), 3),
        "RMSE": round(root_mean_squared_error(rt110_true, oof_ab), 3),
        "MAE": round(mean_absolute_error(rt110_true, oof_ab), 3),
    })
    pm_o, _, _ = fit_predict_1d(make_learners(42)[3][1], "ET", Xab[ood_a_tr], df_a["z_110"].values[ood_a_tr], Xab[ood_a_te], ga_raw[ood_a_tr], cc_ab)
    pr_o = rt25[ood_a_te] * np.exp(np.clip(pm_o, -1.0, 2.5))
    mh_audit_rows.append({
        "Audit_Block": f"Feature & Leave-Group-Out Ablation (Late-O3 OOD, n={int(ood_a_te.sum())})",
        "Target_Model": f"SA-MRML-ET [{ab_lbl}]",
        "R2": round(r2_score(rt110_true[ood_a_te], pr_o), 3),
        "R2_Delta": round(r2_delta(rt110_true[ood_a_te], pr_o, rt25[ood_a_te]), 3),
        "RMSE": round(root_mean_squared_error(rt110_true[ood_a_te], pr_o), 3),
        "MAE": round(mean_absolute_error(rt110_true[ood_a_te], pr_o), 3),
    })

# 20-seed robustness audit (13f vs 15f under symmetric 300/8/3)
for feat_lbl, X_mat in [("13f physical+dose", Xa), ("15f w/ regime dummies", Xa15)]:
    s_r2, s_dr2, s_rmse, s_mae = [], [], [], []
    for sd in range(20):
        cl_s = FoldQuantileClipper(CURV_COL_A).fit(X_mat[ood_a_tr])
        et_s = ExtraTreesRegressor(n_estimators=300, max_depth=8, min_samples_leaf=3, random_state=sd)
        et_s.fit(cl_s.transform(X_mat[ood_a_tr]), df_a["z_110"].values[ood_a_tr])
        p_s = rt25[ood_a_te] * np.exp(np.clip(et_s.predict(cl_s.transform(X_mat[ood_a_te])), -1.0, 2.5))
        s_r2.append(r2_score(rt110_true[ood_a_te], p_s))
        s_dr2.append(r2_delta(rt110_true[ood_a_te], p_s, rt25[ood_a_te]))
        s_rmse.append(root_mean_squared_error(rt110_true[ood_a_te], p_s))
        s_mae.append(mean_absolute_error(rt110_true[ood_a_te], p_s))
    mh_audit_rows.append({
        "Audit_Block": f"True OOD Task A2 20-Seed Robustness (seeds 0-19, n={int(ood_a_te.sum())})",
        "Target_Model": f"SA-MRML-ET ({feat_lbl}; R2 range {min(s_r2):.3f}-{max(s_r2):.3f}, SD {np.std(s_r2):.3f})",
        "R2": round(float(np.median(s_r2)), 3),
        "R2_Delta": round(float(np.median(s_dr2)), 3),
        "RMSE": round(float(np.median(s_rmse)), 3),
        "MAE": round(float(np.median(s_mae)), 3),
    })

ood_pred_df.to_csv(os.path.join(DATA_OUT, "oof_ood_predictions.csv"), index=False, encoding="utf-8-sig")

# Complete 6-learner Task B1 True OOD (n_test = 21 hardened late-autumn transitions)
mh_audit_rows.append({
    "Audit_Block": f"True OOD Task B1 (Leave All 3 Late-O3 Runs Out, n={int(ood_b_te.sum())})",
    "Target_Model": "Physics Zero-Drift Baseline",
    "R2": round(r2_score(rt2_true[ood_b_te], rt1_i[ood_b_te]), 3),
    "R2_Delta": round(r2_delta(rt2_true[ood_b_te], rt1_i[ood_b_te], rt1_i[ood_b_te]), 3),
    "RMSE": round(root_mean_squared_error(rt2_true[ood_b_te], rt1_i[ood_b_te]), 3),
    "MAE": round(mean_absolute_error(rt2_true[ood_b_te], rt1_i[ood_b_te]), 3),
})
for paradigm in ["Direct-Log", "SA-ARML", "SA-MRML"]:
    for lname, mfn in make_learners(42):
        if paradigm == "Direct-Log":
            pm, _, _ = fit_predict_1d(mfn, lname, Xb[ood_b_tr], np.log(rt2_true[ood_b_tr]), Xb[ood_b_te], gb_raw[ood_b_tr], None)
            pr_ood = np.exp(np.clip(pm, -1.0, 5.0))
        elif paradigm == "SA-ARML":
            pm, _, _ = fit_predict_1d(mfn, lname, Xb[ood_b_tr], (rt2_true - rt1_i)[ood_b_tr], Xb[ood_b_te], gb_raw[ood_b_tr], None)
            pr_ood = np.clip(rt1_i[ood_b_te] + pm, 0.2, None)
        else:
            pm, _, _ = fit_predict_1d(mfn, lname, Xb[ood_b_tr], z_true[ood_b_tr], Xb[ood_b_te], gb_raw[ood_b_tr], None)
            pr_ood = rt1_i[ood_b_te] * np.exp(np.clip(pm, -1.5, 1.5))
        mh_audit_rows.append({
            "Audit_Block": f"True OOD Task B1 (Leave All 3 Late-O3 Runs Out, n={int(ood_b_te.sum())})",
            "Target_Model": f"{paradigm}-{lname}",
            "R2": round(r2_score(rt2_true[ood_b_te], pr_ood), 3),
            "R2_Delta": round(r2_delta(rt2_true[ood_b_te], pr_ood, rt1_i[ood_b_te]), 3),
            "RMSE": round(root_mean_squared_error(rt2_true[ood_b_te], pr_ood), 3),
            "MAE": round(mean_absolute_error(rt2_true[ood_b_te], pr_ood), 3),
        })

mh_audit_df = pd.DataFrame(mh_audit_rows)
mh_audit_df.to_csv(os.path.join(TBL_OUT, "Table_S7_MultiHorizon_and_OOD_Audit.csv"), index=False, encoding="utf-8-sig")

# ==============================================================================
# 5b. DEEP CV, PER-REGIME, MONDRIAN VS GLOBAL PHYSICAL ENVELOPE & LEAF ROUTING (Table S7b)
# ==============================================================================
s7b_rows = []
# (1) Legacy Standard 18-Run GroupKFold & StratifiedGroupKFold (for comparison against primary Episode-Clustered CV)
for cv_lbl, splitter, grp_arr in [
    ("Standard 18-Run GroupKFold (Comparison; Late-O3 Split)", GroupKFold(n_splits=6), ga_raw),
    ("StratifiedGroupKFold (Regime-Balanced 6-Fold)", StratifiedGroupKFold(n_splits=6), ga_raw),
]:
    proc_codes = pd.Categorical(df_a["proc"]).codes
    oof_et, oof_rg, oof_dir = np.zeros_like(rt110_true), np.zeros_like(rt110_true), np.zeros_like(rt110_true)
    y_sp = proc_codes if isinstance(splitter, StratifiedGroupKFold) else rt110_true
    for tr, te in splitter.split(Xa, y_sp, grp_arr):
        pm, _, _ = fit_predict_1d(make_learners(42)[3][1], "ET", Xa[tr], df_a["z_110"].values[tr], Xa[te], grp_arr[tr], CURV_COL_A)
        oof_et[te] = rt25[te] * np.exp(np.clip(pm, -1.0, 2.5))
        pm, _, _ = fit_predict_1d(make_learners(42)[0][1], "Ridge", Xa[tr], df_a["z_110"].values[tr], Xa[te], grp_arr[tr], CURV_COL_A)
        oof_rg[te] = rt25[te] * np.exp(np.clip(pm, -1.0, 2.5))
        pm, _, _ = fit_predict_1d(make_learners(42)[3][1], "ET", Xa[tr], np.log(rt110_true[tr]), Xa[te], grp_arr[tr], CURV_COL_A)
        oof_dir[te] = np.exp(np.clip(pm, -1.0, 5.0))
    for mlbl, pred in [("SA-MRML-ET", oof_et), ("SA-MRML-Ridge", oof_rg), ("Direct-Log-ET", oof_dir)]:
        s7b_rows.append({
            "Audit_Block": cv_lbl, "Subgroup_or_Model": mlbl,
            "N": 158, "R2": round(r2_score(rt110_true, pred), 3),
            "RMSE": round(root_mean_squared_error(rt110_true, pred), 3),
            "MAE": round(mean_absolute_error(rt110_true, pred), 3),
            "Extra_Metric": f"R2(dR)={r2_delta(rt110_true, pred, rt25):.3f}",
        })

# (2) 4-Regime Disaggregated Primary Episode-Clustered CV + Mondrian vs Global Physical-Bounded Envelope!
rgrp_a = np.where(df_a["proc"] == "O3", np.where(df_a["stage"] == "Early", "O3 Early", "O3 Late"), np.where(df_a["proc"] == "PAC", "PACl", "PACl+sPAC"))
p95_g, nmp_g, mrw_g = uq_metrics(rt110_true, oof_a2_et_cp_glob_lo, oof_a2_et_cp_glob_hi)
p95_m, nmp_m, mrw_m = uq_metrics(rt110_true, oof_a2_et_cp_mond_lo, oof_a2_et_cp_mond_hi)
s7b_rows.append({
    "Audit_Block": "Empirical Grouped-Run Envelope (Physical L_i >= Rt,25, n=158)",
    "Subgroup_or_Model": "Global vs Mondrian Per-Regime Envelope",
    "N": 158, "R2": round(r2_score(rt110_true, oof_a_store["Rt_SA-MRML-ET"]), 3),
    "RMSE": round(root_mean_squared_error(rt110_true, oof_a_store["Rt_SA-MRML-ET"]), 3),
    "MAE": round(mean_absolute_error(rt110_true, oof_a_store["Rt_SA-MRML-ET"]), 3),
    "Extra_Metric": f"Global: PICP={p95_g:.1f}%, MedW={mrw_g:.0f}% | Mondrian: PICP={p95_m:.1f}%, NMPIW={nmp_m:.1f}%, MedW={mrw_m:.0f}%",
})
for rg in ["PACl", "PACl+sPAC", "O3 Early", "O3 Late"]:
    m = (rgrp_a == rg)
    yt = rt110_true[m]
    p_et  = oof_a_store["Rt_SA-MRML-ET"].values[m]
    p_add = rt_perreg_add[m]
    lo_m, hi_m = oof_a2_et_cp_mond_lo[m], oof_a2_et_cp_mond_hi[m]
    lo_g, hi_g = oof_a2_et_cp_glob_lo[m], oof_a2_et_cp_glob_hi[m]
    p95m, _, mrwm = uq_metrics(yt, lo_m, hi_m)
    p95g, _, mrwg = uq_metrics(yt, lo_g, hi_g)
    s7b_rows.append({
        "Audit_Block": "Per-Regime Episode-Clustered CV & Mondrian Envelope",
        "Subgroup_or_Model": f"{rg}: SA-MRML-ET vs PerReg-Add",
        "N": int(m.sum()), "R2": round(r2_score(yt, p_et), 3),
        "RMSE": round(root_mean_squared_error(yt, p_et), 3), "MAE": round(mean_absolute_error(yt, p_et), 3),
        "Extra_Metric": f"R2(dR)={r2_delta(yt, p_et, rt25[m]):.3f} | PerReg-Add MAE={mean_absolute_error(yt, p_add):.3f} | Mondrian PICP={p95m:.1f}% (MedW={mrwm:.0f}%, Glob={p95g:.1f}%)",
    })

# (3) Empirical Envelope on Within-Campaign Temporal Tail Split & Late-O3 OOD (Physical L_i >= Rt,25)
for sp_lbl, idx_tr, idx_te in [
    ("Physical-Bounded Envelope on Temporal Tail Split", tr_c, te_c),
    ("Physical-Bounded Envelope on True Late-O3 OOD", np.where(ood_a_tr)[0], np.where(ood_a_te)[0]),
]:
    ytr_s = df_a["z_110"].values[idx_tr]
    in_res = np.zeros(len(idx_tr))
    for itr, ite in GroupKFold(n_splits=5).split(Xa[idx_tr], ytr_s, ga_raw[idx_tr]):
        ic = FoldQuantileClipper(CURV_COL_A).fit(Xa[idx_tr][itr])
        im = make_learners(42)[3][1]().fit(ic.transform(Xa[idx_tr][itr]), ytr_s[itr])
        in_res[ite] = np.abs(ytr_s[ite] - im.predict(ic.transform(Xa[idx_tr][ite])))
    q95_g = float(np.quantile(in_res, min(1.0, np.ceil(0.95 * (len(idx_tr) + 1)) / len(idx_tr))))
    pm_s, _, _ = fit_predict_1d(make_learners(42)[3][1], "ET", Xa[idx_tr], ytr_s, Xa[idx_te], ga_raw[idx_tr], CURV_COL_A)
    pr_s = rt25[idx_te] * np.exp(np.clip(pm_s, -1.0, 2.5))
    lo_s, hi_s = np.zeros(len(idx_te)), np.zeros(len(idx_te))
    for ii_loc, ii_glob in enumerate(idx_te):
        r_pr = in_res[proc_a[idx_tr] == proc_a[ii_glob]]
        q95_p = float(np.quantile(r_pr, min(1.0, np.ceil(0.95 * (len(r_pr) + 1)) / len(r_pr)))) if len(r_pr) >= 10 else q95_g
        lo_s[ii_loc] = max(rt25[ii_glob], rt25[ii_glob] * np.exp(np.clip(pm_s[ii_loc] - q95_p, -1.5, 3.0)))
        hi_s[ii_loc] = rt25[ii_glob] * np.exp(np.clip(pm_s[ii_loc] + q95_p, -1.0, 3.5))
    p95_s, nmp_s, mrw_s = uq_metrics(rt110_true[idx_te], lo_s, hi_s)
    s7b_rows.append({
        "Audit_Block": sp_lbl, "Subgroup_or_Model": "SA-MRML-ET (+Mondrian Env)",
        "N": int(len(idx_te)), "R2": round(r2_score(rt110_true[idx_te], pr_s), 3),
        "RMSE": round(root_mean_squared_error(rt110_true[idx_te], pr_s), 3), "MAE": round(mean_absolute_error(rt110_true[idx_te], pr_s), 3),
        "Extra_Metric": f"Mondrian L>=Rt25: PICP={p95_s:.1f}%, NMPIW={nmp_s:.1f}%, MedW={mrw_s:.0f}%",
    })

# (4) Symmetric 300/8/3 20-Seed Leaf-Routing Audit
for lr in leaf_audit_rows:
    s7b_rows.append({
        "Audit_Block": "True OOD Leaf-Routing Audit (20-seed, symmetric 300/8/3, n=23)",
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
# 6. EPISODE-CLUSTERED (N=16 CLUSTERS) + CYCLE WILCOXON TESTS WITH HOLM-BONFERRONI (Table S8)
# ==============================================================================
w_specs = [
    ("A1_Horizon_V110",  "SA-ARML-ET", "Physics Const-Flow",      v110_true,  oof_a_store, "V_SA-ARML-ET",      "V_base_lin"),
    ("A1_Horizon_V110",  "SA-ARML-ET", "Direct-ET",               v110_true,  oof_a_store, "V_SA-ARML-ET",      "V_Direct-ET"),
    ("A1_Horizon_V110",  "SA-ARML-ET", "SA-MRML-ET",              v110_true,  oof_a_store, "V_SA-ARML-ET",      "V_SA-MRML-ET"),
    ("A2_Horizon_Rt110", "SA-MRML-ET", "Persistence at 25m",      rt110_true, oof_a_store, "Rt_SA-MRML-ET",     "rt_base_25"),
    ("A2_Horizon_Rt110", "SA-MRML-ET", "Global Const-Ratio",      rt110_true, oof_a_store, "Rt_SA-MRML-ET",     "rt_base_const_ratio"),
    ("A2_Horizon_Rt110", "SA-MRML-ET", "Per-Regime Const-Add",    rt110_true, oof_a_store, "Rt_SA-MRML-ET",     "rt_base_perreg_add"),
    ("A2_Horizon_Rt110", "SA-MRML-ET", "Linear-Slope (dRt/dv)",   rt110_true, oof_a_store, "Rt_SA-MRML-ET",     "rt_base_lin_dv"),
    ("A2_Horizon_Rt110", "SA-MRML-ET", "Direct-Log-ET",           rt110_true, oof_a_store, "Rt_SA-MRML-ET",     "Rt_Direct-Log-ET"),
    ("A2_Horizon_Rt110", "SA-MRML-ET", "SA-ARML-ET",              rt110_true, oof_a_store, "Rt_SA-MRML-ET",     "Rt_SA-ARML-ET"),
    ("A2_Horizon_Rt110", "SA-MRML-RF", "Direct-Log-RF",           rt110_true, oof_a_store, "Rt_SA-MRML-RF",     "Rt_Direct-Log-RF"),
    ("B1_PostBW_Rt2",    "SA-MRML-RF", "Direct-Log-RF",           rt2_true,   oof_b_store, "Rt2_SA-MRML-RF",    "Rt2_Direct-Log-RF"),
    ("B1_PostBW_Rt2",    "SA-MRML-ET", "Zero-Drift Baseline",     rt2_true,   oof_b_store, "Rt2_SA-MRML-ET",    "rt1_init"),
    ("B1_PostBW_Rt2",    "SA-ARML-RF", "Zero-Drift Baseline",     rt2_true,   oof_b_store, "Rt2_SA-ARML-RF",    "rt1_init"),
    ("B1_PostBW_Rt2",    "SA-MRML-RF", "Zero-Drift Baseline",     rt2_true,   oof_b_store, "Rt2_SA-MRML-RF",    "rt1_init"),
]

w_rows = []
for tsk, ma, mb, yt, st_df, ca, cb in w_specs:
    ea = np.abs(yt - st_df[ca].values)
    eb = np.abs(yt - st_df[cb].values)
    _, p_cyc = wilcoxon(ea, eb, alternative="two-sided")
    # Cluster strictly at Episode-Cluster level (N=16 independent clusters: 15 normal runs + 1 Late-O3 episode!)
    tmp = pd.DataFrame({"grp": st_df["cv_group"].values, "ea": ea, "eb": eb}).groupby("grp").mean()
    stat_r, p_run = wilcoxon(tmp["ea"].values, tmp["eb"].values, alternative="two-sided")
    w_rows.append({
        "Task": tsk, "Model_A": ma, "Model_B": mb,
        "MAE_A": round(float(ea.mean()), 3), "MAE_B": round(float(eb.mean()), 3),
        "Delta_MAE_pct": round(100.0 * (ea.mean() - eb.mean()) / eb.mean(), 1),
        "N_Clusters": int(len(tmp)), "Cluster_W": float(stat_r),
        "Cluster_p_raw": float(p_run), "Cycle_p_raw": float(p_cyc),
    })

w_df = pd.DataFrame(w_rows)
w_df["RunCluster_p_Holm"] = holm_bonferroni(w_df["Cluster_p_raw"].values)
w_df["Cycle_p_Holm"] = holm_bonferroni(w_df["Cycle_p_raw"].values)
w_df.to_csv(os.path.join(TBL_OUT, "Table_S8_Wilcoxon_Significance_Tests.csv"), index=False, encoding="utf-8-sig")

# ==============================================================================
# 7. PRIMARY 13-FEATURE EPISODE-CLUSTERED TREESHAP + GROUP SHAP + LEAVE-GROUP-OUT (Table S9)
# ==============================================================================
oof_r_15 = np.zeros_like(rt110_true)
shap_a2_15 = np.zeros_like(Xa15)
inter_a2_15 = []
for tr, te in gkf.split(Xa15, rt110_true, ga):
    ytr = df_a["z_110"].values[tr]
    cl15 = FoldQuantileClipper(CURV_COL_A).fit(Xa15[tr])
    Xtr15, Xte15 = cl15.transform(Xa15[tr]), cl15.transform(Xa15[te])
    m15 = ExtraTreesRegressor(n_estimators=300, max_depth=8, min_samples_leaf=3, random_state=42).fit(Xtr15, ytr)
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
            f"13-feat Ep-CV R2={r2_score(rt110_true, oof_a_store['Rt_SA-MRML-ET']):.3f}, MAE={mean_absolute_error(rt110_true, oof_a_store['Rt_SA-MRML-ET']):.3f} | "
            f"15-feat Ep-CV R2={r2_score(rt110_true, oof_r_15):.3f} | Spearman rho={rho_13_15:.3f}"
        ) if rank_13 == 1 else (
            f"Top-3 off-diag (13-feat): {top_offdiag(inter_13_mean, FEAT_A_PRETTY)}" if rank_13 == 2 else (
                f"Top-3 off-diag (15-feat): {top_offdiag(inter_15_mean, FEAT_A_15_PRETTY)}" if rank_13 == 3 else ""
            )
        ),
    })

grp_defs = [
    ("Group: Chemical Doses / Regime Identity (3 feat)", [10, 11, 12], "Drop Doses: Pure-Hydraulic 10-Feat"),
    ("Group: Early Hydraulic Kinetics (6 feat)", [1, 2, 3, 5, 7, 9], "Drop Early Kinetics (6 feat): 7-Feat State+Doses"),
    ("Group: 25-min Hydraulic State & Load (4 feat)", [0, 4, 6, 8], "Drop 25-min State/Load (4 feat): 9-Feat Kinetics+Doses"),
]
base_cv_mae = mean_absolute_error(rt110_true, oof_a_store["Rt_SA-MRML-ET"])
for glbl, gidx, ab_key in grp_defs:
    g_sum_abs = float(np.mean(np.abs(np.sum(shap_a2_sarm_et[:, gidx], axis=1)))) * 1000.0
    g_raw_sum = float(np.sum(imp_13[gidx])) * 1000.0
    ab_row = mh_audit_df[(mh_audit_df["Audit_Block"].str.contains("Episode-Clustered CV")) & (mh_audit_df["Target_Model"].str.contains(ab_key, regex=False))].iloc[0]
    dmae_ab = float(ab_row["MAE"]) - base_cv_mae
    s9_rows.append({
        "Feature": glbl,
        "Rank_13Feat_Primary": 0,
        "MeanAbsSHAP_13Feat_e3": round(g_sum_abs, 2),
        "Rank_15Feat_WithDummies": 0,
        "MeanAbsSHAP_15Feat_e3": round(g_raw_sum, 2),
        "Notes": f"Leave-group-out Ep-CV R2={ab_row['R2']:.3f}, MAE={ab_row['MAE']:.3f} (Delta MAE={dmae_ab:+.3f})",
    })
pd.DataFrame(s9_rows).to_csv(os.path.join(TBL_OUT, "Table_S9_SHAP_DoseOnly_Sensitivity.csv"), index=False, encoding="utf-8-sig")

full_df = pd.DataFrame(full_matrix_rows)
full_df.to_csv(os.path.join(TBL_OUT, "Table_S6_Full_ML_Benchmark_Matrix.csv"), index=False, encoding="utf-8-sig")
full_df.to_csv(os.path.join(TBL_OUT, "Table_3_LeakFree_PGML_Performance.csv"), index=False, encoding="utf-8-sig")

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

# Concise summary output
print("\n=== [v8 STAGE 2 SUMMARY: EPISODE-CLUSTERED PRIMARY CV, SYMMETRIC 300/8/3, R2_Delta, MONDRIAN ENV] ===")
print(f"  Ridge inner-CV alphas: CV={ridge_cv_alphas_a2} | Late-O3 OOD={ood_ridge_alpha}")
for tsk in ["A1_Horizon_V110 (m3)", "A2_Horizon_Rt110 (10^12 m-1)", "B1_PostBW_Rt2_init (10^12 m-1)"]:
    print(f"\n--- {tsk} ({VAL_PRIMARY}) ---")
    sub = full_df[(full_df["Task"] == tsk) & (full_df["Validation"] == VAL_PRIMARY)]
    print(sub[["Model", "R2", "R2_Delta", "RMSE", "MAE", "PICP95_pct", "NMPIW_pct", "Med_RelWidth_pct"]].to_string(index=False))

print("\n--- Multi-Horizon, Short-Cycle, Dual-OOD & Feature Ablation (Table S7) ---")
print(mh_audit_df.to_string(index=False))

print("\n--- Deep CV, Per-Regime, Mondrian Envelope & Leaf Routing (Table S7b) ---")
print(pd.DataFrame(s7b_rows).to_string(index=False))

print("\n--- Episode-Clustered Wilcoxon (N=16 clusters, Table S8) ---")
print(w_df[["Task", "Model_A", "Model_B", "MAE_A", "MAE_B", "Delta_MAE_pct", "RunCluster_p_Holm", "Cycle_p_Holm"]].to_string(index=False))

print("\n--- Group SHAP + Leave-Group-Out Validation (Table S9 bottom 3 rows) ---")
print(pd.DataFrame(s9_rows).tail(3)[["Feature", "MeanAbsSHAP_13Feat_e3", "MeanAbsSHAP_15Feat_e3", "Notes"]].to_string(index=False))
