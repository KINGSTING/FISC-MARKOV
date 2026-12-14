"""
Regenerate IEEE TCSS Vector Figures with Clustered 95% CIs & Delta-Method Uncertainty Bands
Reads outputs from results/revision_diagnostics/ and saves to figures/.
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

os.makedirs("figures", exist_ok=True)
plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.5,
    "axes.labelsize": 8.5,
    "axes.titlesize": 9,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

df = pd.read_parquet("results/revision_diagnostics/prism_lgu_revised_panel.parquet")
coefs = pd.read_csv("results/revision_diagnostics/table_nhmm_clustered_coefs.csv")

# ------------------------------------------------------------------------------
# FIGURE 1: Longitudinal Regime Occupancy (2009-2025)
# ------------------------------------------------------------------------------
occ = df.groupby(["year", "state"]).size().unstack(fill_value=0)
occ_pct = occ.div(occ.sum(axis=1), axis=0) * 100.0

fig, ax = plt.subplots(figsize=(3.5, 2.35))
colors = ["#c0392b", "#d9822b", "#1f618d"]
labels = [
    "S0: Transfer-Dep. & Cap.-Starved",
    "S1: Transitional / Recurrent-Constr.",
    "S2: Capital-Investing / Self-Reliant",
]
ax.stackplot(occ_pct.index, occ_pct[0], occ_pct[1], occ_pct[2], labels=labels, colors=colors, alpha=0.88)
ax.axvline(2022, color="#111111", linestyle="--", linewidth=1.2)
ax.text(2021.75, 91, "Mandanas-Garcia\n(FY 2022)", fontsize=7, fontweight="bold", ha="right", color="#111111")
ax.set_xlim(2009, 2025)
ax.set_ylim(0, 100)
ax.set_ylabel("Share of LGUs (%)")
ax.set_xlabel("Fiscal Year")
ax.legend(loc="lower left", framealpha=0.92)
plt.tight_layout()
plt.savefig("figures/fig1_trajectories.pdf", dpi=300, bbox_inches="tight")
plt.close()

# ------------------------------------------------------------------------------
# FIGURE 2: Forest Plot of Province-Clustered Transition Covariates
# ------------------------------------------------------------------------------
sub_c = coefs[coefs["Covariate"].isin(["Post2022", "PovZ"])].copy()
sub_c["Label"] = sub_c["Trans"] + " (" + sub_c["Covariate"].replace({"Post2022": "Post-2022", "PovZ": "Poverty Z"}) + ")"
sub_c = sub_c.iloc[::-1].reset_index(drop=True)

fig, ax = plt.subplots(figsize=(3.5, 2.7))
y_pos = np.arange(len(sub_c))
c_pts = ["#1f618d" if c == "Post2022" else "#b03a2e" for c in sub_c["Covariate"]]

ax.axvline(0, color="#333333", linestyle="--", linewidth=0.9)
for i, row in sub_c.iterrows():
    ax.errorbar(
        row["Coef"], i, xerr=1.96 * row["SE_Cluster"],
        fmt="o", color=c_pts[i], ecolor=c_pts[i], elinewidth=1.2, capsize=2.5, markersize=4
    )
ax.set_yticks(y_pos)
ax.set_yticklabels(sub_c["Label"], fontsize=7.2)
ax.set_xlabel("Log-Odds Coef. (95% Province-Clustered CI)")
plt.tight_layout()
plt.savefig("figures/fig2_forest.pdf", dpi=300, bbox_inches="tight")
plt.close()

# ------------------------------------------------------------------------------
# FIGURE 3: Expected Hitting Times Across Poverty Z-Scores with 95% CI Ribbons
# ------------------------------------------------------------------------------
W = np.zeros((3, 2, 3))
SE_W = np.zeros((3, 2, 3))
trans_map = {"S0->S1": (0, 0), "S0->S2": (0, 1), "S1->S1": (1, 0), "S1->S2": (1, 1), "S2->S1": (2, 0), "S2->S2": (2, 1)}
cov_map = {"Intercept": 0, "Post2022": 1, "PovZ": 2}
for _, r in coefs.iterrows():
    j, k_idx = trans_map[r["Trans"]]
    p_idx = cov_map[r["Covariate"]]
    W[j, k_idx, p_idx] = r["Coef"]
    SE_W[j, k_idx, p_idx] = r["SE_Cluster"]

V_diag = np.diag(SE_W.ravel() ** 2)

def tau_curve(post_val, pov_grid):
    means_0, lo_0, hi_0 = [], [], []
    w0 = W.ravel()
    eps = 1e-5
    def _tau0(wf, zv):
        Wm = wf.reshape(3, 2, 3)
        Q = np.zeros((2, 2))
        for j in [0, 1]:
            e1, e2 = np.dot(Wm[j, 0], zv), np.dot(Wm[j, 1], zv)
            den = 1.0 + np.exp(e1) + np.exp(e2)
            Q[j, 0], Q[j, 1] = 1.0 / den, np.exp(e1) / den
        return np.linalg.solve(np.eye(2) - Q, np.ones(2))[0]

    for pz in pov_grid:
        zv = np.array([1.0, post_val, pz])
        t_hat = _tau0(w0, zv)
        J = np.zeros(len(w0))
        for m in range(len(w0)):
            dw = np.zeros_like(w0)
            dw[m] = eps
            J[m] = (_tau0(w0 + dw, zv) - _tau0(w0 - dw, zv)) / (2 * eps)
        se = np.sqrt(max(J @ V_diag @ J, 1e-12))
        means_0.append(t_hat)
        lo_0.append(max(0.0, t_hat - 1.96 * se))
        hi_0.append(t_hat + 1.96 * se)
    return np.array(means_0), np.array(lo_0), np.array(hi_0)

pov_grid = np.linspace(-1.5, 2.0, 50)
m_pre, lo_pre, hi_pre = tau_curve(0.0, pov_grid)
m_post, lo_post, hi_post = tau_curve(1.0, pov_grid)

fig, ax = plt.subplots(figsize=(3.5, 2.35))
ax.plot(pov_grid, m_pre, color="#7f8c8d", linestyle="--", linewidth=1.4, label="Pre-2022 (IRA Era)")
ax.fill_between(pov_grid, lo_pre, hi_pre, color="#7f8c8d", alpha=0.18)
ax.plot(pov_grid, m_post, color="#1f618d", linewidth=1.6, label="Post-2022 (Mandanas-Garcia)")
ax.fill_between(pov_grid, lo_post, hi_post, color="#1f618d", alpha=0.20)
ax.axvline(1.5, color="#b03a2e", linestyle=":", linewidth=1.0)
ax.text(1.53, 18.5, "+1.5 SD\nPoverty", fontsize=7, color="#b03a2e", fontweight="bold")
ax.set_xlabel("Baseline Family Poverty Incidence (Z-Score)")
ax.set_ylabel(r"Expected Hitting Time $\tau_{0 \to 2}$ (Years)")
ax.legend(loc="upper left", framealpha=0.92)
plt.tight_layout()
plt.savefig("figures/fig3_hitting_curves.pdf", dpi=300, bbox_inches="tight")
plt.close()
print("Regenerated figures/fig1_trajectories.pdf, fig2_forest.pdf, and fig3_hitting_curves.pdf successfully.")