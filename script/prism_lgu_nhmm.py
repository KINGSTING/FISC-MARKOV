import re
import warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp
from scipy.stats import norm
from sklearn.preprocessing import StandardScaler
from hmmlearn.hmm import GaussianHMM

warnings.filterwarnings("ignore")

# ==============================================================================
# 1. STANDARDIZED GEOGRAPHIC NORMALIZATION
# ==============================================================================
def norm_name(s):
    if pd.isna(s):
        return ""
    s = str(s).lower().strip()
    s = s.replace("city of ", "").replace("municipality of ", "")
    s = s.replace("sto.", "santo").replace("sta.", "santa")
    s = re.sub(r"[^a-z0-9 ]", "", s)
    return re.sub(r"\s+", " ", s).strip()

def build_lgu_key(df, prov_col, lgu_col):
    p_norm = df[prov_col].map(norm_name)
    l_norm = df[lgu_col].map(norm_name)
    return p_norm, l_norm, p_norm + "::" + l_norm

def coalesce_cols(df, col_names):
    """Coalesces an explicit ordered list of columns into a clean float64 Series."""
    existing = [c for c in col_names if c in df.columns]
    if not existing:
        return pd.Series(np.nan, index=df.index, dtype="float64")
    s = pd.to_numeric(df[existing[0]], errors="coerce").astype("float64")
    for c in existing[1:]:
        s = s.fillna(pd.to_numeric(df[c], errors="coerce").astype("float64"))
    return s

# ==============================================================================
# 2. LOAD & RESOLVE CANONICAL ARI (ALL 17 YEARS: 2009-2025)
# ==============================================================================
print("Loading ARI panel...")
ari_raw = pd.read_parquet("data/LGF/ARI/lgu_ari_2009_2025.parquet")

ari = pd.DataFrame({
    "fiscal_year": ari_raw["fiscal_year"].astype(int),
    "region": ari_raw["REGION"],
    "province": ari_raw["PROVINCE"],
    "lgu": ari_raw["LGU NAME"],
    "lgutype": ari_raw["LGU TYPE"],
})

# Exact column mapping from lgu_ari_2009_2025.parquet schema (29,083 rows across 2009-2025)
ari["lsr"] = coalesce_cols(ari_raw, [
    "LOCALLY SOURCED REVENUE (LSR) | TOTAL LOCALLY - SOURCED REVENUE (LSR)",
    "LOCALLY SOURCED REVENUE (LSR) | TOTAL LSR",
])
ari["interest_income"] = coalesce_cols(ari_raw, [
    "INTEREST INCOME | TOTAL LOCALLY - SOURCED REVENUE (LSR)",
    "INTEREST INCOME | TOTAL LSR",
])
ari["nta"] = coalesce_cols(ari_raw, [
    "INTERNAL REVENUE ALLOTMENT (IRA) | TOTAL LOCALLY - SOURCED REVENUE (LSR)",
    "NATIONAL TAX ALLOTMENT\n(NTA) | TOTAL LOCALLY - SOURCED REVENUE (LSR)",
    "NATIONAL TAX ALLOTMENT\n(NTA) | TOTAL LSR",
])
ari["tot_other_shares"] = coalesce_cols(ari_raw, [
    "OTHER SHARES FROM NATIONAL TAX COLLECTION | TOTAL OTHER SHARES FROM NATIONAL TAX COLLECTION",
])
ari["ari_reported"] = coalesce_cols(ari_raw, [
    "ANNUAL REGULAR INCOME (ARI) | TOTAL OTHER SHARES FROM NATIONAL TAX COLLECTION",
])
ari["lsr_dep_src"] = coalesce_cols(ari_raw, [
    "LSR DEPENDENCY | TOTAL OTHER SHARES FROM NATIONAL TAX COLLECTION",
])

# Exact ARI accounting identity (ARI Doc §5.3)
ari["ari_calc"] = (
    ari["lsr"].fillna(0)
    + ari["nta"].fillna(0)
    + ari["tot_other_shares"].fillna(0)
    + ari["interest_income"].fillna(0)
)
ari.loc[ari["lsr"].isna() & ari["nta"].isna(), "ari_calc"] = np.nan
ari["ari"] = ari["ari_reported"].fillna(ari["ari_calc"])

ari = ari[ari["province"].notna() & ari["lgu"].notna()].copy()
ari = ari[~ari["lgu"].str.upper().str.contains("TOTAL|GRAND", na=False)]
ari["province_norm"], ari["lgu_norm"], ari["lgu_key"] = build_lgu_key(ari, "province", "lgu")
ari = ari[ari["province_norm"] != ari["lgu_norm"]].copy()
ari = ari.drop_duplicates(subset=["lgu_key", "fiscal_year"])

# Emission 1: Local Revenue Effort (LRE = LSR / ARI)
ari["LRE"] = (ari["lsr"] / ari["ari"].replace(0, np.nan)).fillna(ari["lsr_dep_src"]).clip(0, 1)
print(
    f"ARI LRE summary -> non-null: {ari['LRE'].notna().sum()}, "
    f"mean: {ari['LRE'].mean():.4f}, median: {ari['LRE'].median():.4f}"
)

# ==============================================================================
# 3. LOAD & RESOLVE CANONICAL SRE (2009-2025)
# ==============================================================================
print("Loading SRE panel...")
sre_raw = pd.read_parquet("data/LGF/SRE/lgu_finance_1992_2025.parquet")
sre_raw = sre_raw[sre_raw["fiscal_year"].between(2009, 2025)].copy()

col_curr_exp = "TOTAL CURRENT OPERATING EXPENDITURES | TOTAL EXTERNAL SOURCES | TOTAL SOCIAL SERVICES | Total"
col_cap_out = "NON-OPERATING EXPENDITURES | CAPITAL/ INVESTMENT EXPENDITURES | TOTAL CAPITAL/ INVESTMENT EXPENDITURES | TOTAL SOCIAL SERVICES | Total"
col_non_op = "NON-OPERATING EXPENDITURES | TOTAL NON-OPERATING EXPENDITURES | TOTAL DEBT SERVICE (Principal Cost) | TOTAL SOCIAL SERVICES | Total"
col_fund_avail = "FUND/ CASH AVAILABLE | TOTAL NON-OPERATING EXPENDITURES | TOTAL DEBT SERVICE (Principal Cost) | TOTAL SOCIAL SERVICES | Total"

sre = pd.DataFrame({
    "fiscal_year": sre_raw["fiscal_year"].astype(int),
    "province": sre_raw["PROVINCE"],
    "lgu": sre_raw["LGU NAME"],
    "source_units": sre_raw["source_units"].astype(str),
    "curr_exp": pd.to_numeric(sre_raw[col_curr_exp], errors="coerce").astype("float64"),
    "cap_outlay": pd.to_numeric(sre_raw[col_cap_out], errors="coerce").astype("float64"),
    "non_op_exp": pd.to_numeric(sre_raw[col_non_op], errors="coerce").astype("float64"),
    "fund_avail": pd.to_numeric(sre_raw[col_fund_avail], errors="coerce").astype("float64"),
})

unit_mult = sre["source_units"].str.lower().map(
    lambda u: 1e6 if "million" in u else (1e3 if "thousand" in u else 1.0)
).astype("float64")
for col in ["curr_exp", "cap_outlay", "non_op_exp", "fund_avail"]:
    sre[col] = sre[col] * unit_mult

sre = sre[sre["province"].notna() & sre["lgu"].notna()].copy()
sre = sre[~sre["lgu"].str.upper().str.contains("TOTAL|GRAND", na=False)]
sre["province_norm"], sre["lgu_norm"], sre["lgu_key"] = build_lgu_key(sre, "province", "lgu")
sre = sre.drop_duplicates(subset=["lgu_key", "fiscal_year"])

sre["tot_exp"] = sre["curr_exp"].fillna(0) + sre["non_op_exp"].fillna(0)
sre.loc[sre["curr_exp"].isna() & sre["non_op_exp"].isna(), "tot_exp"] = np.nan

# Emission 2: Expenditure Execution Rate (EER) & Emission 3: Capital Outlay Share (COS)
sre["EER"] = (sre["tot_exp"] / sre["fund_avail"].replace(0, np.nan)).clip(0, 2.5)
sre["COS"] = (sre["cap_outlay"] / sre["tot_exp"].replace(0, np.nan)).clip(0, 1.0)

# ==============================================================================
# 4. MERGE POVERTY COVARIATES & BUILD BALANCED 17-YEAR PANEL
# ==============================================================================
pov = pd.read_parquet("data/PSA/Poverty/Poverty_Thresholds_Incidence/subnational_poverty_incidence_2018_2023.parquet")
pov_prov = pov[(pov["geo_level"] == "Province") & (pov["fiscal_year"] == 2018)].copy()
pov_prov["province_norm"] = pov_prov["geo_name"].map(norm_name)
pov_prov["fam_pov_pct"] = pd.to_numeric(pov_prov["fam_pov_pct"], errors="coerce").astype("float64")
pov_map = pov_prov.set_index("province_norm")["fam_pov_pct"].to_dict()

panel = pd.merge(
    ari[["lgu_key", "province_norm", "lgu_norm", "region", "lgutype", "fiscal_year", "LRE", "lsr", "nta", "ari"]],
    sre[["lgu_key", "fiscal_year", "EER", "COS", "tot_exp", "cap_outlay"]],
    on=["lgu_key", "fiscal_year"],
    how="inner",
).sort_values(["lgu_key", "fiscal_year"])

panel["baseline_pov_pct"] = panel["province_norm"].map(pov_map).astype("float64")
panel["baseline_pov_pct"] = panel["baseline_pov_pct"].fillna(panel["baseline_pov_pct"].median())
panel["post_2022"] = (panel["fiscal_year"] >= 2022).astype("float64")

features = ["LRE", "EER", "COS"]
panel = panel.dropna(subset=features).copy()

yr_counts = panel.groupby("lgu_key")["fiscal_year"].count()
max_T = yr_counts.max()
balanced_keys = yr_counts[yr_counts == max_T].index
panel = panel[panel["lgu_key"].isin(balanced_keys)].sort_values(["lgu_key", "fiscal_year"]).reset_index(drop=True)

N_lgu = len(balanced_keys)
print(f"\nBalanced Panel Constructed: {N_lgu} LGUs x {max_T} years = {len(panel)} LGU-years | Features: {features}")

scaler = StandardScaler()
X_scaled = scaler.fit_transform(panel[features].to_numpy(dtype=np.float64))
lengths = [max_T] * N_lgu

# ==============================================================================
# 5. MODEL SELECTION (BIC & ICL FOR K = 2, 3, 4, 5)
# ==============================================================================
print("\n=== Model Selection (Gaussian HMM) ===")
models = {}
for K_cand in [2, 3, 4, 5]:
    hmm = GaussianHMM(n_components=K_cand, covariance_type="full", n_iter=500, tol=1e-4, random_state=42)
    hmm.fit(X_scaled, lengths)
    logL = hmm.score(X_scaled, lengths)
    D = len(features)
    n_params = (K_cand - 1) + K_cand * (K_cand - 1) + K_cand * D + K_cand * D * (D + 1) // 2
    bic = -2 * logL + n_params * np.log(len(panel))
    post = hmm.predict_proba(X_scaled, lengths)
    entropy = -np.sum(post * np.log(np.clip(post, 1e-12, 1.0)))
    icl = bic + 2 * entropy
    models[K_cand] = hmm
    print(f"K={K_cand} | LogL={logL:,.1f} | BIC={bic:,.1f} | ICL={icl:,.1f}")

raw_hmm = models[3]
unscaled_means = scaler.inverse_transform(raw_hmm.means_)
order = np.argsort(unscaled_means[:, 0])

best_hmm = GaussianHMM(n_components=3, covariance_type="full")
best_hmm.startprob_ = raw_hmm.startprob_[order]
best_hmm.transmat_ = raw_hmm.transmat_[np.ix_(order, order)]
best_hmm.means_ = raw_hmm.means_[order]
best_hmm.covars_ = raw_hmm.covars_[order]

panel["hmm_state"] = best_hmm.predict(X_scaled, lengths)
post_probs = best_hmm.predict_proba(X_scaled, lengths)
for k in range(3):
    panel[f"prob_state_{k}"] = post_probs[:, k]

centroids = pd.DataFrame(scaler.inverse_transform(best_hmm.means_), columns=features)
centroids.index = ["State 0 (Transfer-Dependent)", "State 1 (Transitional/Strained)", "State 2 (Autonomous Growth)"]
print("\n=== K=3 Canonical Regime Centroids (Unscaled Ratios) ===")
print(centroids.round(4))

# ==============================================================================
# 6. COVARIATE NON-HOMOGENEOUS HMM (NHMM) ESTIMATION + HESSIAN STD ERRORS
# ==============================================================================
K = 3
X_3d = np.asarray(X_scaled, dtype=np.float64).reshape(N_lgu, max_T, len(features))
D_2d = panel["post_2022"].to_numpy(dtype=np.float64).reshape(N_lgu, max_T)
pov_arr = panel["baseline_pov_pct"].to_numpy(dtype=np.float64)
pov_std = (pov_arr - pov_arr.mean()) / pov_arr.std()
P_2d = pov_std.reshape(N_lgu, max_T)

log_B = np.zeros((N_lgu, max_T, K), dtype=np.float64)
for k in range(K):
    diff = X_3d - best_hmm.means_[k]
    cov = best_hmm.covars_[k] + 1e-6 * np.eye(len(features))
    inv_cov = np.linalg.inv(cov)
    sign, logdet = np.linalg.slogdet(cov)
    mahal = np.einsum("itd,de,ite->it", diff, inv_cov, diff)
    log_B[:, :, k] = -0.5 * (len(features) * np.log(2 * np.pi) + logdet + mahal)

log_pi0 = np.log(np.clip(best_hmm.startprob_, 1e-12, 1.0))

def nhmm_neg_loglik(params):
    W = params.reshape(K, K - 1, 3)
    W_full = np.concatenate([np.zeros((K, 1, 3)), W], axis=1)
    Z = np.stack([np.ones((N_lgu, max_T - 1)), D_2d[:, 1:], P_2d[:, 1:]], axis=-1)
    logits = np.einsum("itc,jkc->itjk", Z, W_full)
    log_A = logits - logsumexp(logits, axis=-1, keepdims=True)

    alpha = log_pi0[None, :] + log_B[:, 0, :]
    for t in range(1, max_T):
        alpha = logsumexp(alpha[:, :, None] + log_A[:, t - 1, :, :], axis=1) + log_B[:, t, :]

    total_ll = np.sum(logsumexp(alpha, axis=1))
    return -total_ll + 0.5 * np.sum(W ** 2)

init_params = np.zeros(K * (K - 1) * 3, dtype=np.float64)
res = minimize(nhmm_neg_loglik, init_params, method="BFGS", options={"maxiter": 300})
W_opt = res.x.reshape(K, K - 1, 3)
SE_opt = np.sqrt(np.maximum(np.diag(res.hess_inv), 1e-12)).reshape(K, K - 1, 3)
W_full = np.concatenate([np.zeros((K, 1, 3)), W_opt], axis=1)

print("\n=== NHMM Multinomial Logit Coefficients (Reference Destination: State 0) ===")
cov_names = ["Intercept (alpha)", "Post-2022 Break (beta)", "Poverty Z-Score (gamma)"]
for j in range(K):
    for idx_k, k in enumerate([1, 2]):
        for c_idx, cname in enumerate(cov_names):
            est = W_opt[j, idx_k, c_idx]
            se = SE_opt[j, idx_k, c_idx]
            z = est / se
            pval = 2 * (1 - norm.cdf(abs(z)))
            print(f"From S{j} -> S{k} | {cname:24s}: coef={est:+.4f} (SE={se:.4f}, z={z:+.2f}, p={pval:.4f})")

def get_transition_matrix(post22_val, pov_z_val):
    z = np.array([1.0, post22_val, pov_z_val])
    logits = np.einsum("jkc,c->jk", W_full, z)
    exp_l = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    return exp_l / exp_l.sum(axis=1, keepdims=True)

P_pre_avg = get_transition_matrix(0.0, 0.0)
P_post_avg = get_transition_matrix(1.0, 0.0)
P_post_highpov = get_transition_matrix(1.0, 1.5)

print("\n=== NHMM Transition Matrix: Pre-2022 (Mean Poverty) ===")
print(np.round(P_pre_avg, 4))
print("\n=== NHMM Transition Matrix: Post-2022 (Mean Poverty) ===")
print(np.round(P_post_avg, 4))
print("\n=== NHMM Transition Matrix: Post-2022 (High Poverty +1.5 SD) ===")
print(np.round(P_post_highpov, 4))

# ==============================================================================
# 7. EXPECTED HITTING TIMES TO AUTONOMOUS STATE (STATE 2)
# ==============================================================================
target_state = 2

def expected_hitting_times(P, target):
    idx = [s for s in range(P.shape[0]) if s != target]
    Q = P[np.ix_(idx, idx)]
    tau = np.linalg.solve(np.eye(len(idx)) - Q, np.ones(len(idx)))
    return {f"State {s} -> State {target}": round(float(t), 2) for s, t in zip(idx, tau)}

print(f"\n=== Expected Hitting Times (Years to Reach Autonomous State {target_state}) ===")
print("Pre-2022 (Avg Poverty)        :", expected_hitting_times(P_pre_avg, target_state))
print("Post-2022 (Avg Poverty)       :", expected_hitting_times(P_post_avg, target_state))
print("Post-2022 (High Poverty +1.5SD):", expected_hitting_times(P_post_highpov, target_state))

# ==============================================================================
# 8. OUT-OF-MODEL EXTERNAL VALIDATION (SEF BURN RATE)
# ==============================================================================
sef_raw = pd.read_parquet("data/LGF/SEF/lgu_sef_2009_2025.parquet")
inc_sef = sef_raw[sef_raw["source_sheet"] == "Income"].copy()
exp_sef = sef_raw[sef_raw["source_sheet"] == "Expenditures"].copy()
exp_cols = [c for c in exp_sef.columns if str(c).startswith("Expenditures |")]
exp_sef["sef_spent"] = exp_sef[exp_cols].sum(axis=1, skipna=True)

sef_tidy = pd.merge(
    inc_sef[["fiscal_year", "Province", "LGU Name", "Income | RPT Collections (SEF)"]],
    exp_sef[["fiscal_year", "Province", "LGU Name", "sef_spent"]],
    on=["fiscal_year", "Province", "LGU Name"],
    how="inner",
)
_, _, sef_tidy["lgu_key"] = build_lgu_key(sef_tidy, "Province", "LGU Name")
sef_tidy["sef_util"] = (sef_tidy["sef_spent"] / sef_tidy["Income | RPT Collections (SEF)"].replace(0, np.nan)).clip(0, 2.0)

val_df = panel.merge(sef_tidy[["lgu_key", "fiscal_year", "sef_util"]], on=["lgu_key", "fiscal_year"], how="left")
print("\n=== External Validation: Mean SEF Utilization Rate by Latent State ===")
print(val_df.groupby("hmm_state")["sef_util"].agg(["count", "mean", "median"]).round(3))

val_df.to_csv("prism_lgu_regime_scorecard.csv", index=False)
print("\nSaved finalized scorecard to prism_lgu_regime_scorecard.csv")