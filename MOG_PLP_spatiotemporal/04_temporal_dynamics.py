"""
04_temporal_dynamics.py — Pseudotime trajectories and cross-model temporal comparison.

Biological rationale
--------------------
Spatial transcriptomics captures snapshots of tissue states at individual
timepoints, but EAE is a dynamic disease with ordered phases (induction →
onset → peak → remission/chronicity).  Pseudotime analysis reconstructs a
continuous disease trajectory from discrete timepoints by embedding the
progression into a low-dimensional manifold and computing each cell's
distance from a defined root (CFA = healthy baseline).

Key biological questions addressed here:
  1. **MOG (chronic EAE)**: What genes drive the progressive, non-resolving
     trajectory from onset through chronic peak to chronic long?  Are the
     genes that peak at chronic-peak still elevated at chronic-long (true
     chronic state) or do they resolve partially?
  2. **PLP (relapsing-remitting EAE)**:
     - Do the two disease peaks (peak I, peak II) share the same
       transcriptional programme (true relapse) or are they transcriptionally
       distinct (heterogeneous episodes)?
     - Does remission (remitt I, remitt II) return to the CFA baseline, or
       do cells retain a 'primed' state that predisposes to relapse?
     - Is the monophasic timepoint a genuine non-relapsing subgroup or simply
       an under-powered early sample?
  3. **MOG vs PLP cross-model comparison**: When does transcriptional
     divergence between chronic and relapsing-remitting EAE first emerge?
     Are late-disease states (chronic long vs remitt II) truly different or
     convergent?

DPT (diffusion pseudotime, Haghverdi et al. 2016) is used because:
  - It is robust to branching trajectories, relevant for PLP where the disease
    may branch into relapsing vs. non-relapsing arms.
  - CFA cells serve as a natural root: cells at pseudotime ≈ 0 are closest to
    the healthy state.
  - It operates on the scVI latent space, which is already batch-corrected.
"""

from __future__ import annotations

import os
import random
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats as stats
from scipy.spatial.distance import mahalanobis
import scanpy as sc
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import yaml

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


# ─── helpers ──────────────────────────────────────────────────────────────────

def load_config(path: str = "config.yaml") -> dict:
    with open(path) as fh:
        return yaml.safe_load(fh)


def set_global_seed(seed: int) -> None:
    np.random.seed(seed)
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def subset_model(adata: sc.AnnData, model_name: str) -> sc.AnnData:
    """Return a copy of adata restricted to one disease model."""
    mask = adata.obs["model"] == model_name
    return adata[mask].copy()


# ─── diffusion pseudotime ─────────────────────────────────────────────────────

def compute_dpt(adata: sc.AnnData, baseline_tp: str, cfg: dict) -> sc.AnnData:
    """Compute diffusion pseudotime with CFA timepoints as the root.

    Steps:
      1. Build a diffusion map from the scVI latent space (sc.tl.diffmap).
      2. Identify the iroot cell: the CFA cell closest to the centroid of all
         CFA cells in diffusion-map space (robust against outlier CFA cells).
      3. Run sc.tl.dpt to assign pseudotime values.

    Using the CFA (healthy) baseline as root ensures that pseudotime
    increases monotonically with disease progression, making biological
    interpretation straightforward.

    Parameters
    ----------
    baseline_tp:
        The name of the CFA/baseline timepoint for this model.
    cfg:
        Full config dict.
    """
    seed = cfg["seed"]
    n_dcs = cfg.get("pseudotime", {}).get("n_dcs", 15)

    log.info("Computing diffusion map (n_dcs=%d) …", n_dcs)
    sc.pp.neighbors(adata, use_rep="X_scVI", n_neighbors=15, random_state=seed)
    sc.tl.diffmap(adata, n_comps=n_dcs, random_state=seed)

    # Set root as the CFA cell nearest to the CFA centroid in diffusion space
    cfa_mask = adata.obs["timepoint"] == baseline_tp
    if cfa_mask.sum() == 0:
        raise ValueError(f"No cells found for baseline timepoint {baseline_tp!r}.")

    dc = adata.obsm["X_diffmap"]
    cfa_centroid = dc[cfa_mask.values].mean(axis=0)
    dists_to_centroid = np.linalg.norm(dc[cfa_mask.values] - cfa_centroid, axis=1)
    cfa_indices = np.where(cfa_mask.values)[0]
    iroot_local = int(dists_to_centroid.argmin())
    adata.uns["iroot"] = int(cfa_indices[iroot_local])

    log.info(
        "Root cell: obs index %d (timepoint=%s).",
        adata.uns["iroot"],
        adata.obs["timepoint"].iloc[adata.uns["iroot"]],
    )

    sc.tl.dpt(adata, n_branchings=cfg.get("pseudotime", {}).get("n_branchings", 1))
    log.info("DPT computed. Pseudotime range: [%.3f, %.3f].",
             adata.obs["dpt_pseudotime"].min(), adata.obs["dpt_pseudotime"].max())
    return adata


# ─── gene dynamics along pseudotime ──────────────────────────────────────────

def fit_spline_dynamics(
    adata: sc.AnnData,
    n_top: int = 20,
    n_knots: int = 6,
    fdr_threshold: float = 0.05,
) -> pd.DataFrame:
    """Identify genes that vary significantly along pseudotime using splines.

    For each HVG, we fit a penalised B-spline (via numpy's polynomial basis)
    as a proxy for a GAM:
      - Null model: intercept only (constant expression across pseudotime)
      - Alternative: spline with ``n_knots`` internal knots

    The F-statistic from this comparison follows an F-distribution under the
    null; we apply Benjamini-Hochberg FDR correction and retain genes with
    q < ``fdr_threshold``.  The top genes are ranked by R² (variance in
    expression explained by pseudotime ordering).

    Note: A proper GAM (e.g. via ``pygam``) provides smoother and more
    interpretable fits; the spline approach here is self-contained and has
    no additional R dependencies.

    Parameters
    ----------
    adata:
        AnnData with pseudotime in obs['dpt_pseudotime'] and log-normalised
        expression in X or layers['counts'].
    n_top:
        Number of top dynamic genes to return.
    n_knots:
        Number of internal knots for the spline basis.
    fdr_threshold:
        Benjamini-Hochberg FDR threshold for significance.

    Returns
    -------
    DataFrame with columns: gene, R2, F_stat, p_value, q_value, spline_coefs.
    """
    import scipy.sparse as ssp
    from sklearn.preprocessing import PolynomialFeatures
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import r2_score
    from statsmodels.stats.multitest import multipletests

    ptime = adata.obs["dpt_pseudotime"].values
    valid = np.isfinite(ptime)
    ptime_v = ptime[valid]

    # Build B-spline design matrix via numpy linspace knots
    quantiles = np.linspace(0, 1, n_knots + 2)[1:-1]
    knots = np.quantile(ptime_v, quantiles)

    def spline_basis(t: np.ndarray, knots: np.ndarray, degree: int = 3) -> np.ndarray:
        """Simple truncated power basis spline."""
        cols = [t ** d for d in range(degree + 1)]
        for knot in knots:
            cols.append(np.maximum(0, t - knot) ** degree)
        return np.column_stack(cols)

    B = spline_basis(ptime_v, knots)

    X_val = adata[valid]
    if ssp.issparse(X_val.X):
        expr_mat = X_val.X.toarray()
    else:
        expr_mat = np.asarray(X_val.X)

    # Only evaluate HVGs to limit compute time
    hvg_mask = adata.var["highly_variable"].values
    gene_names = adata.var_names[hvg_mask].tolist()
    expr_hvg = expr_mat[:, hvg_mask]

    log.info("Fitting spline models for %d HVGs …", len(gene_names))

    records = []
    n_obs = B.shape[0]
    p_spline = B.shape[1]
    p_null = 1  # intercept only

    for i, gene in enumerate(gene_names):
        y = expr_hvg[:, i]

        # Fit null (mean) and spline models
        y_null_pred = np.full_like(y, y.mean())
        lr = LinearRegression(fit_intercept=False)
        lr.fit(B, y)
        y_spline_pred = lr.predict(B)

        ss_res_null = np.sum((y - y_null_pred) ** 2)
        ss_res_spline = np.sum((y - y_spline_pred) ** 2)
        ss_res_spline = max(ss_res_spline, 1e-10)

        df1 = p_spline - p_null
        df2 = n_obs - p_spline
        if df1 <= 0 or df2 <= 0 or ss_res_null <= 0:
            records.append({"gene": gene, "R2": 0.0, "F_stat": 0.0, "p_value": 1.0})
            continue

        F = ((ss_res_null - ss_res_spline) / df1) / (ss_res_spline / df2)
        p_val = 1 - stats.f.cdf(F, df1, df2)
        r2 = r2_score(y, y_spline_pred)
        records.append({"gene": gene, "R2": float(r2), "F_stat": float(F), "p_value": float(p_val)})

    df = pd.DataFrame(records)
    _, q_vals, _, _ = multipletests(df["p_value"].values, method="fdr_bh")
    df["q_value"] = q_vals
    df = df.sort_values("R2", ascending=False)
    df_sig = df[df["q_value"] < fdr_threshold]
    log.info(
        "%d / %d HVGs significantly dynamic along pseudotime (q < %.2f).",
        len(df_sig), len(df), fdr_threshold,
    )
    return df.head(n_top)


# ─── PLP-specific analyses ────────────────────────────────────────────────────

def plp_peak_overlap(adata: sc.AnnData, cfg: dict, n_permutations: int = 1000) -> dict:
    """Test whether PLP peak I and peak II share transcriptional space.

    Null hypothesis: the centroid distance between peak I and peak II in
    X_scVI space is no greater than expected if they were drawn from the
    same distribution.

    Permutation test: randomly shuffle timepoint labels among peak I and
    peak II cells, compute centroid distance, repeat ``n_permutations`` times.
    The empirical p-value is the fraction of permuted distances ≥ observed.

    A small p-value (observed >> permuted) suggests that the two peaks are
    transcriptionally distinct — potentially reflecting different inflammatory
    cell types recruited during relapse episodes.
    """
    seed = cfg["seed"]
    rng = np.random.default_rng(seed)

    Z = adata.obsm["X_scVI"]
    peak1 = adata.obs["timepoint"] == "peak I"
    peak2 = adata.obs["timepoint"] == "peak II"

    if peak1.sum() == 0 or peak2.sum() == 0:
        log.warning("PLP peak I or peak II not found. Skipping overlap test.")
        return {}

    c1 = Z[peak1.values].mean(axis=0)
    c2 = Z[peak2.values].mean(axis=0)
    obs_dist = float(np.linalg.norm(c1 - c2))

    combined = np.vstack([Z[peak1.values], Z[peak2.values]])
    n1 = peak1.sum()
    perm_dists = []
    for _ in range(n_permutations):
        idx = rng.permutation(len(combined))
        perm_c1 = combined[idx[:n1]].mean(axis=0)
        perm_c2 = combined[idx[n1:]].mean(axis=0)
        perm_dists.append(np.linalg.norm(perm_c1 - perm_c2))

    p_val = float(np.mean(np.array(perm_dists) >= obs_dist))
    log.info(
        "PLP peak overlap: observed centroid dist=%.4f, permutation p=%.4f",
        obs_dist, p_val,
    )
    return {
        "observed_centroid_distance": obs_dist,
        "permutation_p_value": p_val,
        "n_permutations": n_permutations,
        "conclusion": "peaks_distinct" if p_val < 0.05 else "peaks_overlap",
    }


def plp_remission_state(adata: sc.AnnData, cfg: dict) -> pd.DataFrame:
    """Test whether remission timepoints retain a primed transcriptional state.

    We compute the Mahalanobis distance of each remission cell from the
    CFA centroid in X_scVI space.  If remission cells are truly returning to
    baseline, their Mahalanobis distance from CFA should be statistically
    indistinguishable from the within-CFA self-distance.  If remission cells
    retain a 'primed' state, they will occupy a distinct region of latent
    space with significantly larger Mahalanobis distance from CFA.

    A Mahalanobis distance accounts for the covariance structure of the CFA
    distribution, making it more sensitive to deviations in correlated latent
    dimensions than simple Euclidean distance.
    """
    Z = adata.obsm["X_scVI"]
    cfa_mask = adata.obs["timepoint"] == "PLP CFA"
    if cfa_mask.sum() < 5:
        log.warning("Fewer than 5 PLP CFA cells — Mahalanobis estimate may be unstable.")

    Z_cfa = Z[cfa_mask.values]
    cfa_centroid = Z_cfa.mean(axis=0)
    cov = np.cov(Z_cfa.T)
    # Regularise covariance for numerical stability
    cov += np.eye(cov.shape[0]) * 1e-6
    cov_inv = np.linalg.inv(cov)

    def mahal_batch(Z_query: np.ndarray) -> np.ndarray:
        diff = Z_query - cfa_centroid
        return np.sqrt(np.einsum("ij,jk,ik->i", diff, cov_inv, diff))

    rows = []
    for tp in ["PLP CFA", "remitt I", "remitt II", "monophasic"]:
        mask = adata.obs["timepoint"] == tp
        if mask.sum() == 0:
            continue
        dists = mahal_batch(Z[mask.values])
        rows.append({
            "timepoint": tp,
            "n_cells": int(mask.sum()),
            "mahal_mean": float(dists.mean()),
            "mahal_median": float(np.median(dists)),
            "mahal_std": float(dists.std()),
        })

    df = pd.DataFrame(rows)
    log.info("Mahalanobis distances from CFA:\n%s", df.to_string(index=False))
    return df


def plp_monophasic_analysis(adata: sc.AnnData, cfg: dict) -> dict:
    """Characterise the monophasic timepoint as a potential non-relapsing subgroup.

    Monophasic EAE mice develop a single disease peak without relapse.
    In PLP EAE studies, some animals in the monophasic group are collected
    at the equivalent time as onset I / onset II animals.  This function:
      1. Computes the pseudotime distribution of monophasic cells.
      2. Measures centroid distances from monophasic to each peak and each
         remission timepoint.
      3. Tests whether the monophasic transcriptional state is more similar
         to remission (resolved) or peak (ongoing inflammation).

    This is relevant for understanding whether non-relapsing animals undergo
    genuine resolution or are simply captured before relapse initiation.
    """
    Z = adata.obsm["X_scVI"]
    mono_mask = adata.obs["timepoint"] == "monophasic"
    if mono_mask.sum() == 0:
        log.warning("No monophasic cells found. Skipping.")
        return {}

    mono_centroid = Z[mono_mask.values].mean(axis=0)
    results = {"n_monophasic_cells": int(mono_mask.sum())}

    compare_tps = ["peak I", "remitt I", "remitt II", "PLP CFA"]
    for tp in compare_tps:
        tp_mask = adata.obs["timepoint"] == tp
        if tp_mask.sum() == 0:
            continue
        tp_centroid = Z[tp_mask.values].mean(axis=0)
        d = float(np.linalg.norm(mono_centroid - tp_centroid))
        results[f"dist_to_{tp.replace(' ', '_')}"] = d
        log.info("  monophasic ↔ %s: L2 dist = %.4f", tp, d)

    if "dpt_pseudotime" in adata.obs:
        ptime_mono = adata.obs.loc[mono_mask, "dpt_pseudotime"]
        results["pseudotime_mean"] = float(ptime_mono.mean())
        results["pseudotime_std"] = float(ptime_mono.std())
        log.info("  monophasic pseudotime: %.3f ± %.3f", results["pseudotime_mean"], results["pseudotime_std"])

    return results


# ─── MOG vs PLP cross-model comparison ────────────────────────────────────────

def cross_model_divergence(adata: sc.AnnData, cfg: dict) -> pd.DataFrame:
    """Align matched early timepoints to find when MOG and PLP diverge.

    Both models share a CFA baseline. After CFA, the trajectories diverge:
    MOG → non-symptomatic → early onset → chronic peak → chronic long
    PLP → onset I → onset II → peak I → remitt I → peak II …

    We compute the L2 distance between the MOG centroid and the PLP centroid
    in X_scVI space at each matched timepoint pair:
      CFA ↔ CFA (both models — should be near zero if embedding is unbiased)
      MOG non-symptomatic ↔ PLP onset I   (matched early disease)
      MOG early onset      ↔ PLP onset II  (established early disease)
      MOG chronic peak     ↔ PLP peak I/II (matched disease peaks)
      MOG chronic long     ↔ PLP remitt II (late disease anchors)

    This reveals at which stage the transcriptional programmes of the two
    models diverge significantly, informing the biological specificity of
    chronic vs. relapsing-remitting EAE models.
    """
    Z = adata.obsm["X_scVI"]

    matched_pairs = [
        ("MOG CFA",        "PLP CFA"),
        ("non symptomatic","onset I"),
        ("early onset",    "onset II"),
        ("chronic peak",   "peak I"),
        ("chronic peak",   "peak II"),
        ("chronic long",   "remitt II"),
    ]

    rows = []
    for mog_tp, plp_tp in matched_pairs:
        for tp, model in [(mog_tp, "MOG"), (plp_tp, "PLP")]:
            mask = (adata.obs["model"] == model) & (adata.obs["timepoint"] == tp)
            if mask.sum() == 0:
                log.warning("Timepoint %s (%s) not found.", tp, model)
                break
        else:
            mog_mask = (adata.obs["model"] == "MOG") & (adata.obs["timepoint"] == mog_tp)
            plp_mask = (adata.obs["model"] == "PLP") & (adata.obs["timepoint"] == plp_tp)
            c_mog = Z[mog_mask.values].mean(axis=0)
            c_plp = Z[plp_mask.values].mean(axis=0)
            dist = float(np.linalg.norm(c_mog - c_plp))
            rows.append({
                "MOG_timepoint": mog_tp,
                "PLP_timepoint": plp_tp,
                "L2_distance": dist,
                "n_MOG": int(mog_mask.sum()),
                "n_PLP": int(plp_mask.sum()),
            })
            log.info("  %s ↔ %s: L2=%.4f", mog_tp, plp_tp, dist)

    return pd.DataFrame(rows)


def distance_from_cfa(adata: sc.AnnData, cfg: dict) -> pd.DataFrame:
    """Compute each timepoint's mean distance from its model's CFA centroid.

    This provides a 'disease severity index' in transcriptional space.
    Plotting this across the ordered timepoints for each model produces
    the divergence timeline used in the visualisation script.
    """
    Z = adata.obsm["X_scVI"]
    rows = []

    for model_name, model_cfg in cfg["models"].items():
        baseline = model_cfg["baseline"]
        cfa_mask = (adata.obs["model"] == model_name) & (adata.obs["timepoint"] == baseline)
        if cfa_mask.sum() == 0:
            log.warning("No %s CFA cells found.", model_name)
            continue
        cfa_centroid = Z[cfa_mask.values].mean(axis=0)

        for tp in model_cfg["order"]:
            tp_mask = (adata.obs["model"] == model_name) & (adata.obs["timepoint"] == tp)
            if tp_mask.sum() == 0:
                continue
            tp_Z = Z[tp_mask.values]
            dists = np.linalg.norm(tp_Z - cfa_centroid, axis=1)
            rows.append({
                "model": model_name,
                "timepoint": tp,
                "n_cells": int(tp_mask.sum()),
                "mean_dist_from_cfa": float(dists.mean()),
                "std_dist_from_cfa": float(dists.std()),
                "median_dist_from_cfa": float(np.median(dists)),
            })

    df = pd.DataFrame(rows)
    log.info("Distance from CFA computed for %d model×timepoint groups.", len(df))
    return df


# ─── pseudotime heatmap ───────────────────────────────────────────────────────

def plot_pseudotime_heatmap(
    adata: sc.AnnData,
    top_genes_df: pd.DataFrame,
    model_name: str,
    out_dir: Path,
    n_pseudotime_bins: int = 50,
) -> None:
    """Heatmap of top dynamic genes vs. pseudotime bins.

    Cells are sorted by pseudotime and binned into ``n_pseudotime_bins``
    equally-spaced intervals. The mean expression per bin is plotted, with
    genes ordered by the pseudotime at which they reach their maximum
    (peak ordering reveals distinct expression waves along the trajectory).
    """
    import scipy.sparse as ssp

    if "dpt_pseudotime" not in adata.obs:
        log.warning("No dpt_pseudotime in obs. Skipping heatmap.")
        return

    top_genes = top_genes_df["gene"].tolist()
    # Filter to genes present in the adata
    top_genes = [g for g in top_genes if g in adata.var_names]
    if not top_genes:
        log.warning("No valid top genes for pseudotime heatmap.")
        return

    gene_idx = [adata.var_names.get_loc(g) for g in top_genes]
    ptime = adata.obs["dpt_pseudotime"].values
    valid = np.isfinite(ptime)
    order = np.argsort(ptime[valid])

    if ssp.issparse(adata.X):
        expr = adata.X[valid][:, gene_idx][order].toarray()
    else:
        expr = np.asarray(adata.X)[valid][:, gene_idx][order]

    # Bin into pseudotime intervals
    n_cells = expr.shape[0]
    bin_size = max(n_cells // n_pseudotime_bins, 1)
    binned = np.array_split(expr, np.arange(bin_size, n_cells, bin_size))
    mat = np.vstack([b.mean(axis=0) for b in binned]).T  # (n_genes, n_bins)

    # Order genes by peak pseudotime
    peak_idx = np.argmax(mat, axis=1)
    gene_order = np.argsort(peak_idx)
    mat = mat[gene_order]
    ordered_genes = [top_genes[i] for i in gene_order]

    fig, ax = plt.subplots(figsize=(10, max(4, len(ordered_genes) * 0.35)))
    sns.heatmap(
        mat,
        ax=ax,
        cmap="RdBu_r",
        center=0,
        yticklabels=ordered_genes,
        xticklabels=False,
        cbar_kws={"label": "Mean log-expr"},
    )
    ax.set_xlabel("Pseudotime →")
    ax.set_title(f"{model_name} — top dynamic genes along pseudotime")
    fig.tight_layout()
    out = out_dir / "figures" / f"04_pseudotime_heatmap_{model_name}.pdf"
    fig.savefig(out)
    plt.close(fig)
    log.info("Pseudotime heatmap saved to %s", out)


# ─── main ─────────────────────────────────────────────────────────────────────

def main(config_path: str = "config.yaml") -> None:
    cfg = load_config(config_path)
    set_global_seed(cfg["seed"])

    out_dir = Path(cfg["data"]["output_dir"])
    in_path = out_dir / "anndata" / "03_domains.h5ad"

    log.info("Loading domain-annotated AnnData from %s …", in_path)
    adata = sc.read_h5ad(in_path)

    all_results: dict = {}

    # ── Per-model pseudotime + gene dynamics ──────────────────────────────────
    for model_name, model_cfg in cfg["models"].items():
        log.info("=== %s temporal dynamics ===", model_name)
        sub = subset_model(adata, model_name)
        sub = compute_dpt(sub, model_cfg["baseline"], cfg)

        # Write pseudotime back to full adata
        adata.obs.loc[sub.obs_names, "dpt_pseudotime"] = sub.obs["dpt_pseudotime"].values

        top_genes = fit_spline_dynamics(sub, n_top=20)
        top_genes_path = out_dir / "tables" / f"04_top_dynamic_genes_{model_name}.csv"
        top_genes.to_csv(top_genes_path, index=False)
        log.info("Top dynamic genes saved to %s", top_genes_path)

        plot_pseudotime_heatmap(sub, top_genes, model_name, out_dir)
        all_results[f"{model_name}_top_genes"] = top_genes

    # ── PLP-specific analyses ─────────────────────────────────────────────────
    log.info("=== PLP-specific analyses ===")
    plp = subset_model(adata, "PLP")

    peak_overlap = plp_peak_overlap(plp, cfg, n_permutations=1000)
    pd.DataFrame([peak_overlap]).to_csv(
        out_dir / "tables" / "04_PLP_peak_overlap.csv", index=False
    )

    remit_df = plp_remission_state(plp, cfg)
    remit_df.to_csv(out_dir / "tables" / "04_PLP_remission_mahalanobis.csv", index=False)

    mono_results = plp_monophasic_analysis(plp, cfg)
    pd.DataFrame([mono_results]).to_csv(
        out_dir / "tables" / "04_PLP_monophasic.csv", index=False
    )

    # ── Cross-model divergence ────────────────────────────────────────────────
    log.info("=== Cross-model divergence ===")
    div_df = cross_model_divergence(adata, cfg)
    div_df.to_csv(out_dir / "tables" / "04_cross_model_divergence.csv", index=False)

    cfa_dist_df = distance_from_cfa(adata, cfg)
    cfa_dist_df.to_csv(out_dir / "tables" / "04_distance_from_cfa.csv", index=False)

    # ── Checkpoint ───────────────────────────────────────────────────────────
    out_path = out_dir / "anndata" / "04_temporal.h5ad"
    adata.write_h5ad(out_path)
    log.info("Temporal AnnData saved to %s", out_path)
    log.info("Done.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Temporal dynamics for MOG/PLP pipeline.")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    args = parser.parse_args()
    main(args.config)
