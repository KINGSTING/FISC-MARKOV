import re
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, kruskal

def norm_name(s):
    if pd.isna(s):
        return ""
    s = str(s).lower().strip()
    s = s.replace("city of ", "").replace("municipality of ", "")
    s = s.replace("sto.", "santo").replace("sta.", "santa")
    s = re.sub(r"[^a-z0-9 ]", "", s)
    return re.sub(r"\s+", " ", s).strip()

# 1. Load your NHMM scorecard and PSA poverty dataset
df = pd.read_csv("prism_lgu_regime_scorecard.csv")
pov = pd.read_parquet("data/PSA/Poverty/Poverty_Thresholds_Incidence/subnational_poverty_incidence_2018_2023.parquet")

# Map both Province and HUC poverty rates (2018, 2021, 2023 waves)
pov_sub = pov[pov["geo_level"].isin(["Province", "HUC"])].copy()
pov_sub["geo_norm"] = pov_sub["geo_name"].map(norm_name)
pov_sub["fam_pov_pct"] = pd.to_numeric(pov_sub["fam_pov_pct"], errors="coerce")

# Create HUC-aware poverty lookup (checks lgu_norm first for HUCs, then province_norm)
huc_map_18 = pov_sub[(pov_sub["geo_level"] == "HUC") & (pov_sub["fiscal_year"] == 2018)].set_index("geo_norm")["fam_pov_pct"].to_dict()
prov_map_18 = pov_sub[(pov_sub["geo_level"] == "Province") & (pov_sub["fiscal_year"] == 2018)].set_index("geo_norm")["fam_pov_pct"].to_dict()

df["pov_2018_exact"] = df["lgu_norm"].map(huc_map_18).fillna(df["province_norm"].map(prov_map_18))
df["log_lsr_per_nta"] = np.log1p(df["lsr"] / df["nta"].replace(0, np.nan))

# 2. Cross-sectional & panel correlations with 2018 baseline poverty
valid = df.dropna(subset=["pov_2018_exact", "LRE", "EER", "COS"]).copy()
print(f"=== Bivariate Correlations with Family Poverty Incidence (N = {len(valid):,} LGU-years) ===")
for col, label in [
    ("LRE", "Local Revenue Effort (LSR / ARI)"),
    ("log_lsr_per_nta", "Log(1 + LSR / NTA)"),
    ("EER", "Expenditure Execution Rate (EER)"),
    ("COS", "Capital Outlay Share (COS)"),
    ("prob_state_2", "Posterior Prob. Autonomous State 2"),
]:
    sub = valid.dropna(subset=[col])
    r_p, p_p = pearsonr(sub["pov_2018_exact"], sub[col])
    r_s, p_s = spearmanr(sub["pov_2018_exact"], sub[col])
    print(f"{label:36s} | Pearson r = {r_p:+.4f} (p={p_p:.2e}) | Spearman rho = {r_s:+.4f} (p={p_s:.2e})")

# 3. Direct Wave-Matched Correlations (2018, 2021, 2023)
wave_df = df[df["fiscal_year"].isin([2018, 2021, 2023])].copy()
huc_wave = pov_sub[pov_sub["geo_level"] == "HUC"].set_index(["geo_norm", "fiscal_year"])["fam_pov_pct"]
prov_wave = pov_sub[pov_sub["geo_level"] == "Province"].set_index(["geo_norm", "fiscal_year"])["fam_pov_pct"]

wave_df["pov_contemp"] = [
    huc_wave.get((l, y), prov_wave.get((p, y), np.nan))
    for l, p, y in zip(wave_df["lgu_norm"], wave_df["province_norm"], wave_df["fiscal_year"])
]
wave_valid = wave_df.dropna(subset=["pov_contemp", "LRE"])
r_w, p_w = pearsonr(wave_valid["pov_contemp"], wave_valid["LRE"])
rho_w, ps_w = spearmanr(wave_valid["pov_contemp"], wave_valid["LRE"])
print(f"\n=== Contemporaneous Wave-Matched (2018, 2021, 2023; N = {len(wave_valid):,}) ===")
print(f"Contemporaneous Poverty vs. LRE      | Pearson r = {r_w:+.4f} (p={p_w:.2e}) | Spearman rho = {rho_w:+.4f} (p={ps_w:.2e})")

# 4. Poverty Distribution Across NHMM Latent States
print("\n=== Family Poverty Incidence (%) by NHMM Latent Fiscal Regime ===")
summary = valid.groupby("hmm_state")["pov_2018_exact"].agg(["count", "mean", "median", "std"]).round(2)
print(summary)

groups = [g["pov_2018_exact"].values for _, g in valid.groupby("hmm_state")]
kw_stat, kw_p = kruskal(*groups)
print(f"Kruskal-Wallis Test Across Regimes   | H = {kw_stat:,.2f}, p = {kw_p:.2e}")
