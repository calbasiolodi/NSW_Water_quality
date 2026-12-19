"""PCA comparison of PHREEQC-CBE-passed NSW hydrogeochemistry.
Run through python run.py.
Raw concentrations; no imputation, log/CLR feature transform or zero replacement.
pH and SO4 are plot annotations only (not PCA variables).
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import FuncNorm
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, RobustScaler

FEATURES = ["Na", "K", "Mg", "Ca", "Cl", "HCO3"]
GROUPS = [
    ("pH <= 6.9", "^", 15),
    ("6.9 < pH <= 7.1", "o", 12),
    ("pH >= 7.2", "s", 8),
    ("7.1 < pH < 7.2", "x", 14),
]

def run(path, out):
    out.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(path, low_memory=False)
    values = data[FEATURES + ["pH", "SO4", "pct_err"]].apply(pd.to_numeric, errors="coerce")
    values = values.replace([np.inf, -np.inf], np.nan)
    valid = values.notna().all(axis=1) & values.pct_err.abs().le(5)
    if not valid.all():
        raise ValueError(f"{(~valid).sum()} incomplete or failed-CBE rows; inspect the input.")
    if (values[FEATURES + ["SO4"]] < 0).any().any():
        raise ValueError("Negative concentration found.")
    X = values[FEATURES]
    ph = values.pH.to_numpy()
    so4 = values.SO4.to_numpy()
    group = np.select(
        [ph <= 6.9, (ph > 6.9) & (ph <= 7.1), ph >= 7.2, (ph > 7.1) & (ph < 7.2)],
        [g[0] for g in GROUPS], default="Unclassified")
    assert not (group == "Unclassified").any()
    counts = {label: int((group == label).sum()) for label, _, _ in GROUPS}
    print("Samples:", len(X), "pH counts:", counts, "zero predictors:", int(X.eq(0).sum().sum()))
    pcs = [f"PC{i+1}" for i in range(len(FEATURES))]
    score_df = data[["No", "Date", "Type", "pH", "SO4", "pct_err"]].copy()
    score_df.insert(0, "source_row", data.index)
    score_df["pH_class"] = group
    results = {}
    summary = []
    coeff = []
    for name, scaler in [("StandardScaler", StandardScaler()), ("RobustScaler", RobustScaler())]:
        pipe = make_pipeline(scaler, PCA(svd_solver="full"))
        scores = pipe.fit_transform(X)
        pca = pipe[-1]
        evr = pca.explained_variance_ratio_
        results[name] = (scores, evr)
        for i, pc in enumerate(pcs):
            score_df[f"{name}_{pc}"] = scores[:, i]
            summary.append({"scaler":name, "PC":pc, "variance_percent":evr[i]*100,
                            "cumulative_percent":evr[:i+1].sum()*100})
        correlations = np.corrcoef(X.to_numpy().T, scores.T)[:len(FEATURES), len(FEATURES):]
        for i, var in enumerate(FEATURES):
            for j, pc in enumerate(pcs):
                coeff.append({"scaler":name, "variable":var, "PC":pc,
                              "eigenvector_coefficient":pca.components_[j, i],
                              "variable_score_correlation":correlations[i, j]})
        print(name, "variance:", np.round(evr[:2]*100, 2), "PC1+2:", np.round(evr[:2].sum()*100,2))
        print(pd.DataFrame(pca.components_[:2].T, index=FEATURES, columns=pcs[:2]).round(3))
        print("score range:", scores[:,:2].min(axis=0), scores[:,:2].max(axis=0))
    score_df.to_csv(out / "pca_scores.csv", index=False)
    pd.DataFrame(summary).to_csv(out / "explained_variance.csv", index=False)
    pd.DataFrame(coeff).to_csv(out / "pca_loadings.csv", index=False)

    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":11, "axes.spines.top":False,
                         "axes.spines.right":False, "axes.titleweight":"bold"})
    norm = FuncNorm((np.log1p, np.expm1), vmin=0, vmax=float(so4.max()))
    cmap = "viridis"
    legend = [Line2D([],[],marker=m, linestyle="none", color="#424242", markersize=7,
                     label=f"{label} (n={counts[label]:,})") for label,m,_ in GROUPS]

    # Full extent and central detail in one comparison figure: identical data and colors.
    fig, axs = plt.subplots(2, 2, figsize=(13.3, 10.3))
    fig.subplots_adjust(left=.085, right=.855, top=.815, bottom=.09, hspace=.37, wspace=.31)
    fig.suptitle("NSW hydrogeochemistry | PCA scaler comparison",
                 fontsize=19, fontweight="bold", y=.977)
    fig.text(.5,.932, f"PHREEQC |CBE| <= 5%  •  {len(X):,} samples  •  "
             "Na, K, Mg, Ca, Cl, HCO3  •  no pH, sulfate or TDSc in PCA",
             ha="center", fontsize=10.5, color="#424242")
    fig.legend(handles=legend, loc="upper center", bbox_to_anchor=(.5,.905),
               ncol=4, frameon=False, fontsize=9.5, columnspacing=1.2)
    for col, (name, (scores, evr)) in enumerate(results.items()):
        for row in range(2):
            ax = axs[row,col]
            ax.axhline(0, color="#b4b7bd", ls="--", lw=.7, zorder=0)
            ax.axvline(0, color="#b4b7bd", ls="--", lw=.7, zorder=0)
            # Plot common high-pH squares first; then acid / near-neutral symbols.
            for i in [2, 1, 0, 3]:
                label, marker, size = GROUPS[i]
                indices = np.flatnonzero(group == label)
                idx = indices[np.argsort(so4[indices])]
                style = {"linewidths":.7} if marker == "x" else {"linewidths":0}
                ax.scatter(scores[idx,0], scores[idx,1], c=so4[idx], norm=norm, cmap=cmap,
                           s=size if row==0 else size*1.35, marker=marker, alpha=.68,
                           rasterized=True, **style)
            ax.set_xlabel(f"PC1 ({evr[0]*100:.1f}%)")
            ax.set_ylabel(f"PC2 ({evr[1]*100:.1f}%)")
            ax.grid(color="#eceef1", lw=.6)
            ax.set_axisbelow(True)
            if row == 0:
                ax.set_title(f"{name}  |  full extent\nPC1 + PC2: {evr[:2].sum()*100:.1f}%",
                             fontsize=12)
            else:
                low, high = np.quantile(scores[:,:2], [.025,.975], axis=0)
                margin = .04 * (high-low)
                ax.set_xlim(low[0]-margin[0],high[0]+margin[0])
                ax.set_ylim(low[1]-margin[1],high[1]+margin[1])
                ax.set_title("Central detail (2.5–97.5th percentile per axis)", fontsize=11)
    cax = fig.add_axes([.884,.26,.019,.47])
    cbar = fig.colorbar(ScalarMappable(norm=norm,cmap=cmap), cax=cax)
    ticks = [0,1,10,100,1000,10000]
    cbar.set_ticks([v for v in ticks if v <= so4.max()])
    cbar.set_ticklabels([f"{v:,}" for v in ticks if v <= so4.max()])
    cbar.set_label("SO$_4$ concentration (mg/L)\nlog(1 + concentration) colour scale", labelpad=12)
    fig.text(.085,.027,"Top: all observations. Bottom: same PCA, enlarged central region; no data removed from PCA. "
             "Axes have independent score units.", fontsize=9, color="#555555")
    fig.savefig(out / "NSW_PCA_no_TDSc_standard_vs_robust.png", dpi=250, facecolor="white")
    plt.close(fig)
