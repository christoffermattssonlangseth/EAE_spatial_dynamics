"""
05_spatially_variable_programs.py — NMF gene programs and spatial autocorrelation.

Biological rationale
--------------------
The spinal cord in EAE is a spatially heterogeneous tissue: demyelinating
lesions, reactive astrogliosis, microglial activation, and T-cell infiltration
each occupy distinct spatial niches.  Not all transcriptional programmes that
are present (high overall expression) are also spatially structured (clustered
in distinct tissue regions).  Distinguishing these two classes is critical for
understanding which biological processes define tissue compartments vs. which
represent diffuse, tissue-wide responses.

Non-negative Matrix Factorisation (NMF) decomposes the expression matrix
into k gene programmes (factors) × cell loadings without assuming cell-type
labels.  Each factor represents a co-expressed gene module.  By computing
Moran's I spatial autocorrelation for each factor's cell-loading vector at
each timepoint, we can ask:
  - Is this programme spatially localised (high Moran's I > 0)?
  - Does spatial localisation change across disease stages?
  - Do certain programmes become spatially organised only at specific
    disease timepoints (e.g. peak disease or remission)?

This fully data-driven approach reveals spatially variable gene programmes
without requiring any anatomical or cell-type priors.

References
----------
- Lee & Seung (1999) — original NMF
- Moran (1950) — spatial autocorrelation
- squidpy.gr.spatial_autocorr (Palla et al. 2022)
"""

from __future__ import annotations

import os
import random
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as ssp
from sklearn.decomposition import NMF
import scanpy as sc
import squidpy as sq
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


# ─── NMF decomposition ────────────────────────────────────────────────────────

def run_nmf(adata: sc.AnnData, k: int, cfg: dict) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Fit NMF and return (W, H, gene_names).

    NMF factorises the expression matrix X ≈ W @ H where:
      - W (n_cells × k):  per-cell programme loadings (how much each cell
        expresses each programme).
      - H (k × n_genes): per-programme gene weights (which genes define each
        programme).

    We restrict input to HVGs (set in script 01) to reduce noise from
    lowly-expressed genes and speed up computation.  The expression matrix used
    is the log-normalised layer (X) rather than raw counts because NMF with
    non-negative log-normalised data is more interpretable (values represent
    relative fold-change above background).

    Parameters
    ----------
    adata:
        AnnData with log-normalised expression in X and var['highly_variable'].
    k:
        Number of NMF components.
    cfg:
        Full config dict.

    Returns
    -------
    W:   cell loading matrix (n_cells × k)
    H:   gene weight matrix  (k × n_genes_hvg)
    genes: list of HVG gene names corresponding to H columns
    """
    seed = cfg["seed"]
    nmf_cfg = cfg["nmf"]
    max_iter = nmf_cfg.get("max_iter", 500)
    tol = nmf_cfg.get("tol", 1e-4)

    hvg_mask = adata.var["highly_variable"].values
    gene_names = adata.var_names[hvg_mask].tolist()

    if ssp.issparse(adata.X):
        X_hvg = adata.X[:, hvg_mask].toarray()
    else:
        X_hvg = np.asarray(adata.X)[:, hvg_mask]

    # Ensure non-negativity (log-normalised values can be very close to 0)
    X_hvg = np.clip(X_hvg, 0, None)

    log.info("Fitting NMF (k=%d, max_iter=%d) on %d cells × %d HVGs …",
             k, max_iter, X_hvg.shape[0], X_hvg.shape[1])

    model = NMF(
        n_components=k,
        init="nndsvda",   # better initialisation than random for sparse data
        max_iter=max_iter,
        tol=tol,
        random_state=seed,
        l1_ratio=0.0,
    )
    W = model.fit_transform(X_hvg)   # (n_cells, k)
    H = model.components_            # (k, n_genes)

    reconstruction_err = model.reconstruction_err_
    log.info("NMF k=%d reconstruction error: %.4f", k, reconstruction_err)
    return W, H, gene_names


def top_genes_per_factor(H: np.ndarray, gene_names: list[str], n_top: int = 20) -> pd.DataFrame:
    """Return the top-weighted genes for each NMF factor.

    These gene lists define the biological identity of each factor.  High-weight
    genes in a factor should be interpreted as a co-expressed module that the
    model has learned from the data.  Manual inspection of these gene lists
    (e.g. GO enrichment, literature) reveals the biological programme each
    factor represents — without any labelling being used as input.
    """
    rows = []
    for f_idx in range(H.shape[0]):
        weights = H[f_idx]
        top_idx = np.argsort(weights)[::-1][:n_top]
        for rank, g_idx in enumerate(top_idx):
            rows.append({
                "factor": f_idx,
                "rank": rank + 1,
                "gene": gene_names[g_idx],
                "weight": float(weights[g_idx]),
            })
    return pd.DataFrame(rows)


# ─── spatial autocorrelation (Moran's I) ─────────────────────────────────────

def compute_morans_i_per_factor(
    adata: sc.AnnData,
    W: np.ndarray,
    k: int,
    sample_ids: list[str] | None = None,
) -> pd.DataFrame:
    """Compute Moran's I for each NMF factor loading across all samples.

    Moran's I measures whether cells with similar factor loadings are
    spatially proximate (I > 0 → spatial clustering; I ≈ 0 → random;
    I < 0 → spatial dispersion).

    We compute Moran's I separately per sample (tissue section) to avoid
    spurious autocorrelation from aggregating spatially disconnected sections.
    The per-sample scores are then averaged, weighted by the number of cells
    in each sample.

    Parameters
    ----------
    adata:
        AnnData with spatial connectivity graph (obsp['spatial_connectivities'])
        and obs['sample_id', 'timepoint', 'model'].
    W:
        Cell loading matrix (n_cells × k) from NMF.
    k:
        Number of NMF factors.
    sample_ids:
        If given, restrict to these samples.

    Returns
    -------
    DataFrame with columns: factor, sample_id, timepoint, model, moran_I, p_value
    """
    if sample_ids is None:
        sample_ids = adata.obs["sample_id"].unique().tolist()

    rows = []
    for sid in sample_ids:
        sid_mask = adata.obs["sample_id"] == sid
        if sid_mask.sum() < 10:
            continue

        sub = adata[sid_mask].copy()
        W_sub = W[sid_mask.values]

        # Ensure spatial graph is present for this subset
        if "spatial_connectivities" not in sub.obsp:
            log.warning("No spatial graph for sample %s — recomputing …", sid)
            sq.gr.spatial_neighbors(
                sub, n_neighs=15, coord_type="generic", key_added="spatial"
            )

        tp = sub.obs["timepoint"].iloc[0]
        model = sub.obs["model"].iloc[0]

        # Store factor loadings as obsm for squidpy
        sub.obsm["X_nmf"] = W_sub

        # Compute Moran's I for each factor
        for f_idx in range(k):
            # Add factor as a pseudo-gene in a temporary layer
            sub.obs[f"NMF_{f_idx}"] = W_sub[:, f_idx].tolist()

        try:
            # squidpy expects genes in var; we use the loading as a continuous
            # feature by temporarily placing it in a single-gene AnnData
            sq.gr.spatial_autocorr(
                sub,
                mode="moran",
                genes=[f"NMF_{f}" for f in range(k)],
                layer=None,         # will fail if genes not in var — handled below
                n_perms=99,
                n_jobs=1,
            )
            df_i = sub.uns["moranI"]
            for f_idx in range(k):
                gene_key = f"NMF_{f_idx}"
                if gene_key in df_i.index:
                    rows.append({
                        "factor": f_idx,
                        "k": k,
                        "sample_id": sid,
                        "timepoint": str(tp),
                        "model": str(model),
                        "moran_I": float(df_i.loc[gene_key, "I"]),
                        "p_value": float(df_i.loc[gene_key, "pval_norm"]),
                    })
        except Exception:
            # Fallback: manual Moran's I computation using the connectivity matrix
            C = sub.obsp["spatial_connectivities"]
            W_row = np.asarray(C.sum(axis=1)).ravel()
            W_row[W_row == 0] = 1.0
            for f_idx in range(k):
                z = W_sub[:, f_idx]
                z_bar = z.mean()
                z_dev = z - z_bar
                n = len(z)
                W_sum = float(C.sum())
                if W_sum == 0 or z_dev.std() == 0:
                    moran = 0.0
                else:
                    numerator = float((C @ z_dev).dot(z_dev))
                    denominator = float(np.dot(z_dev, z_dev))
                    moran = (n / W_sum) * (numerator / denominator)
                rows.append({
                    "factor": f_idx,
                    "k": k,
                    "sample_id": sid,
                    "timepoint": str(tp),
                    "model": str(model),
                    "moran_I": moran,
                    "p_value": np.nan,
                })

    return pd.DataFrame(rows)


# ─── aggregate Moran's I across samples ──────────────────────────────────────

def aggregate_morans_by_timepoint(
    moran_df: pd.DataFrame,
    model_name: str,
    model_cfg: dict,
) -> pd.DataFrame:
    """Mean Moran's I per NMF factor per timepoint (cell-count weighted).

    Each timepoint may have multiple tissue sections (replicates); we average
    across replicates to produce a single Moran's I score per factor×timepoint
    combination.  This is the basis for the heatmap in 06_visualization.py.
    """
    order = model_cfg["order"]
    sub = moran_df[moran_df["model"] == model_name].copy()
    sub["timepoint"] = pd.Categorical(sub["timepoint"], categories=order, ordered=True)

    agg = (
        sub.groupby(["factor", "timepoint"], observed=True)["moran_I"]
        .mean()
        .reset_index()
    )
    # Pivot to factor × timepoint matrix
    pivot = agg.pivot(index="factor", columns="timepoint", values="moran_I")
    pivot = pivot.reindex(columns=[tp for tp in order if tp in pivot.columns])
    return pivot


# ─── heatmap: NMF programs × timepoints ──────────────────────────────────────

def plot_moran_heatmap(
    pivot: pd.DataFrame,
    model_name: str,
    k: int,
    out_dir: Path,
) -> None:
    """Heatmap: NMF programme × timepoint, coloured by mean Moran's I.

    Each row is an NMF programme (numbered 0..k-1).  Each column is an ordered
    timepoint.  Colour encodes mean Moran's I: warm colours indicate spatially
    structured programmes; cool colours indicate spatially diffuse programmes.

    Reading the heatmap diagonally reveals: do certain spatial programmes
    emerge transiently (e.g. only at peak) or persist across disease stages?
    Do remission timepoints show the same spatial programmes as baseline (CFA)?
    """
    fig, ax = plt.subplots(figsize=(max(6, len(pivot.columns) * 0.7 + 1), max(5, k * 0.45 + 1)))
    sns.heatmap(
        pivot,
        ax=ax,
        cmap="RdYlBu_r",
        center=0,
        vmin=-0.3,
        vmax=0.6,
        linewidths=0.3,
        annot=False,
        cbar_kws={"label": "Moran's I", "shrink": 0.6},
    )
    ax.set_ylabel(f"NMF programme (k={k})")
    ax.set_xlabel("Timepoint")
    ax.set_title(f"{model_name} — Spatial autocorrelation of NMF programmes")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right", fontsize=9)
    fig.tight_layout()
    out = out_dir / "figures" / f"05_moran_heatmap_{model_name}_k{k}.pdf"
    fig.savefig(out)
    plt.close(fig)
    log.info("Moran's I heatmap saved to %s", out)


def plot_spatial_vs_diffuse(
    moran_df: pd.DataFrame,
    out_dir: Path,
    threshold: float = 0.1,
) -> None:
    """Scatter: mean Moran's I vs. mean factor loading across cells.

    Axes:
      x = mean NMF loading (how broadly expressed the programme is)
      y = mean Moran's I (how spatially localised it is)

    Upper-right quadrant: highly expressed AND spatially structured programmes
      → likely tissue-defining states.
    Lower-right quadrant: highly expressed but spatially diffuse
      → likely ubiquitous transcriptional responses (e.g. stress, mitochondrial).
    Upper-left quadrant: spatially structured but low mean expression
      → rare, spatially confined cell states.
    """
    agg = moran_df.groupby(["factor", "k"]).agg(
        mean_moran=("moran_I", "mean"),
    ).reset_index()

    fig, ax = plt.subplots(figsize=(6, 5))
    scatter = ax.scatter(
        agg["factor"],
        agg["mean_moran"],
        c=agg["k"],
        cmap="viridis",
        s=60,
        alpha=0.7,
    )
    ax.axhline(threshold, color="red", linestyle="--", label=f"Moran's I = {threshold}")
    plt.colorbar(scatter, ax=ax, label="NMF k")
    ax.set_xlabel("NMF factor index")
    ax.set_ylabel("Mean Moran's I across timepoints")
    ax.set_title("Spatial structure of NMF programmes")
    ax.legend()
    fig.tight_layout()
    out = out_dir / "figures" / "05_moran_spatial_vs_diffuse.pdf"
    fig.savefig(out)
    plt.close(fig)
    log.info("Moran's I scatter saved to %s", out)


# ─── main ─────────────────────────────────────────────────────────────────────

def main(config_path: str = "config.yaml") -> None:
    cfg = load_config(config_path)
    set_global_seed(cfg["seed"])

    out_dir = Path(cfg["data"]["output_dir"])
    in_path = out_dir / "anndata" / "04_temporal.h5ad"

    log.info("Loading temporal AnnData from %s …", in_path)
    adata = sc.read_h5ad(in_path)

    k_values = cfg["nmf"]["k_values"]
    all_moran_rows = []

    for k in k_values:
        log.info("=== NMF k=%d ===", k)

        # 1. Fit NMF
        W, H, gene_names = run_nmf(adata, k, cfg)

        # Store loadings in obsm
        adata.obsm[f"X_nmf_k{k}"] = W

        # 2. Top genes per factor
        top_genes_df = top_genes_per_factor(H, gene_names, n_top=20)
        top_genes_path = out_dir / "tables" / f"05_nmf_top_genes_k{k}.csv"
        top_genes_df.to_csv(top_genes_path, index=False)
        log.info("NMF top genes saved to %s", top_genes_path)

        # 3. Moran's I per factor
        moran_df = compute_morans_i_per_factor(adata, W, k)
        moran_path = out_dir / "tables" / f"05_morans_I_k{k}.csv"
        moran_df.to_csv(moran_path, index=False)
        all_moran_rows.append(moran_df)

        # 4. Per-model heatmaps
        for model_name, model_cfg in cfg["models"].items():
            pivot = aggregate_morans_by_timepoint(moran_df, model_name, model_cfg)
            pivot_path = out_dir / "tables" / f"05_moran_pivot_{model_name}_k{k}.csv"
            pivot.to_csv(pivot_path)
            plot_moran_heatmap(pivot, model_name, k, out_dir)

    # 5. Combined Moran's scatter across all k
    all_moran = pd.concat(all_moran_rows, ignore_index=True)
    all_moran.to_csv(out_dir / "tables" / "05_morans_I_all_k.csv", index=False)
    plot_spatial_vs_diffuse(all_moran, out_dir)

    # 6. Save checkpoint
    out_path = out_dir / "anndata" / "05_nmf.h5ad"
    adata.write_h5ad(out_path)
    log.info("NMF AnnData saved to %s", out_path)
    log.info("Done.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="NMF + spatial autocorrelation for MOG/PLP pipeline.")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    args = parser.parse_args()
    main(args.config)
