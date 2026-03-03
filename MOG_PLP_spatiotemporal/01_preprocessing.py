"""
01_preprocessing.py — Load, QC, normalise, and spatially embed all samples.

Biological rationale
--------------------
10x Xenium data deliver targeted gene-panel measurements with spatial (x, y)
coordinates for every detected transcript. Before any biological inference the
data must be:

  1. Aggregated across all samples while preserving replicate identity —
     collapsing replicates at this stage would mask within-timepoint variance
     that is biologically meaningful.
  2. Filtered for low-quality cells (low counts ≈ incomplete capture; very high
     counts ≈ doublets or ambient contamination).
  3. Normalised to remove library-size effects that would otherwise dominate any
     downstream embedding.
  4. Reduced to a set of highly-variable genes (HVGs) so that technical and
     lowly-expressed genes do not dilute the signal of interest.
  5. Equipped with a spatial neighbourhood graph per sample so that downstream
     tools (squidpy, CellCharter) can leverage tissue topology.

No cell-type or anatomical-compartment labels are introduced at any stage.
All biological structure is left to emerge from the data.
"""

from __future__ import annotations

import os
import glob
import random
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
import squidpy as sq
import yaml

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

# ─── helpers ──────────────────────────────────────────────────────────────────

def load_config(path: str = "config.yaml") -> dict:
    with open(path) as fh:
        return yaml.safe_load(fh)


def set_global_seed(seed: int) -> None:
    """Ensure reproducibility across numpy and Python random."""
    np.random.seed(seed)
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def ordered_timepoint_category(series: pd.Series, order: list[str]) -> pd.Categorical:
    """Return a pandas Categorical with a biologically meaningful order.

    Alphabetical sorting of timepoints (e.g. 'chronic long' before 'chronic
    peak') produces misleading figures and erroneous trajectory roots. All
    timepoints must be ordered as defined in config.yaml.
    """
    return pd.Categorical(series, categories=order, ordered=True)


# ─── loading ──────────────────────────────────────────────────────────────────

def load_samples(input_dir: str, models_cfg: dict) -> sc.AnnData:
    """Load every .h5ad file from *input_dir* and concatenate them.

    Expected filename convention: {model}_{timepoint}_{replicate}.h5ad
    Each file must contain obs columns: timepoint, model, sample_id.
    If those columns are absent they are inferred from the filename.

    Replicates are preserved as distinct rows in obs — they are NEVER
    silently collapsed. Downstream variance partitioning explicitly accounts
    for replicate structure via the scVI batch key.

    Parameters
    ----------
    input_dir:
        Directory containing per-sample .h5ad files.
    models_cfg:
        The ``models`` block from config.yaml, used to validate timepoint labels
        and assign ordered categorical dtype.

    Returns
    -------
    Concatenated AnnData with obs['model'], obs['timepoint'], obs['sample_id']
    all populated and correctly typed.
    """
    h5ad_paths = sorted(glob.glob(os.path.join(input_dir, "*.h5ad")))
    if not h5ad_paths:
        raise FileNotFoundError(f"No .h5ad files found in {input_dir!r}")

    adatas = []
    all_timepoints: dict[str, list[str]] = {m: cfg["order"] for m, cfg in models_cfg.items()}

    for path in h5ad_paths:
        log.info("Loading %s", path)
        adata = sc.read_h5ad(path)

        # ── infer metadata from filename if obs columns are missing ──────────
        stem = Path(path).stem  # e.g. "MOG_chronic_peak_rep1"
        for col in ("model", "timepoint", "sample_id"):
            if col not in adata.obs.columns:
                log.warning(
                    "%s missing obs[%r] — inferring from filename. "
                    "Provide explicit metadata for reliable results.",
                    path, col,
                )
                if col == "sample_id":
                    adata.obs["sample_id"] = stem
                elif col == "model":
                    model_guess = next(
                        (m for m in models_cfg if stem.upper().startswith(m)), "UNKNOWN"
                    )
                    adata.obs["model"] = model_guess
                elif col == "timepoint":
                    adata.obs["timepoint"] = "UNKNOWN"

        adata.obs["sample_id"] = adata.obs["sample_id"].astype(str)
        adatas.append(adata)

    log.info("Concatenating %d samples", len(adatas))
    combined = sc.concat(adatas, join="outer", label="sample_file", keys=h5ad_paths, index_unique="-")

    # ── assign ordered categorical dtype to timepoints ──────────────────────
    # Build a global order that places MOG timepoints before PLP timepoints;
    # within each model the disease-relevant order from config is respected.
    global_order = []
    for m, cfg in models_cfg.items():
        for tp in cfg["order"]:
            if tp not in global_order:
                global_order.append(tp)

    present = [tp for tp in global_order if tp in combined.obs["timepoint"].unique()]
    combined.obs["timepoint"] = ordered_timepoint_category(combined.obs["timepoint"], present)
    combined.obs["model"] = combined.obs["model"].astype("category")
    combined.obs["sample_id"] = combined.obs["sample_id"].astype("category")

    log.info(
        "Combined dataset: %d cells × %d genes, %d samples",
        *combined.shape,
        combined.obs["sample_id"].nunique(),
    )
    return combined


# ─── QC filtering ─────────────────────────────────────────────────────────────

def run_qc(adata: sc.AnnData, cfg: dict) -> sc.AnnData:
    """Filter cells based on per-cell count and gene thresholds.

    Low-count cells in Xenium data often represent incomplete transcript
    capture (e.g. nuclear fragments) or background signal rather than true
    cellular entities. Very high count cells are frequently doublets or
    regions of ambient contamination. Both classes distort latent-space
    geometry and must be removed before embedding.

    Thresholds are intentionally configurable because optimal values vary
    between tissue types and gene-panel sizes.
    """
    sc.pp.calculate_qc_metrics(adata, percent_top=None, log1p=False, inplace=True)

    n_before = adata.n_obs
    min_c = cfg["preprocessing"]["min_counts"]
    min_g = cfg["preprocessing"]["min_genes"]
    max_c = cfg["preprocessing"]["max_counts"]

    adata = adata[
        (adata.obs["total_counts"] >= min_c)
        & (adata.obs["n_genes_by_counts"] >= min_g)
        & (adata.obs["total_counts"] <= max_c)
    ].copy()

    log.info(
        "QC filtering: %d → %d cells (removed %d; min_counts=%d, min_genes=%d, max_counts=%d)",
        n_before, adata.n_obs, n_before - adata.n_obs, min_c, min_g, max_c,
    )
    return adata


# ─── normalisation ────────────────────────────────────────────────────────────

def normalise(adata: sc.AnnData, method: str) -> sc.AnnData:
    """Normalise raw counts to remove library-size confounding.

    Two strategies are supported:

    ``scran``:  Pooling-based size-factor estimation (Lun et al. 2016).
        More robust for datasets with marked zero-inflation and unequal
        library sizes — both common in Xenium targeted panels.  Requires
        ``rpy2`` and the Bioconductor ``scran`` package.

    ``scanpy``: Median-based total-count normalisation followed by log1p.
        Simpler and fully Python-native; adequate when library-size variance
        is moderate.

    The raw counts are stored in ``adata.layers['counts']`` before any
    transformation so that scVI (which requires raw integer counts) can
    always access the original data.
    """
    import scipy.sparse as ssp

    adata.layers["counts"] = adata.X.copy()

    if method == "scran":
        try:
            import rpy2.robjects as ro
            from rpy2.robjects.packages import importr
            from rpy2.robjects import numpy2ri, pandas2ri
            numpy2ri.activate()
            pandas2ri.activate()

            scran = importr("scran")
            bioc = importr("BiocParallel")

            log.info("Running scran pooling-based normalisation …")
            if ssp.issparse(adata.X):
                mat = adata.X.T.toarray()
            else:
                mat = adata.X.T

            size_factors = scran.calculateSumFactors(
                ro.r.matrix(mat, nrow=mat.shape[0]),
                clusters=adata.obs["sample_id"].to_numpy(),
                min_mean=0.1,
                BPPARAM=bioc.SerialParam(),
            )
            adata.obs["size_factors"] = np.array(size_factors)
            adata.X = ssp.diags(1.0 / adata.obs["size_factors"].values) @ (
                adata.X if ssp.issparse(adata.X) else ssp.csr_matrix(adata.X)
            )
            sc.pp.log1p(adata)
            log.info("scran normalisation complete.")

        except Exception as exc:
            log.warning(
                "scran failed (%s) — falling back to scanpy normalise_total + log1p.", exc
            )
            adata.X = adata.layers["counts"].copy()
            sc.pp.normalize_total(adata, target_sum=1e4)
            sc.pp.log1p(adata)

    else:  # "scanpy"
        log.info("Running scanpy normalize_total + log1p …")
        sc.pp.normalize_total(adata, target_sum=1e4)
        sc.pp.log1p(adata)

    return adata


# ─── HVG selection ────────────────────────────────────────────────────────────

def select_hvgs(adata: sc.AnnData, n_top_genes: int) -> sc.AnnData:
    """Select highly variable genes (HVGs) compatible with scVI.

    scVI requires HVGs to be selected *before* training and expects raw
    counts in ``adata.layers['counts']``.  We use the ``seurat_v3``
    flavour of ``sc.pp.highly_variable_genes`` which operates on raw
    counts (not log-normalised values) and therefore does not require
    the log-normalised layer.  HVG selection is performed across all
    batches jointly with ``batch_key='sample_id'`` to avoid selecting
    genes that are variable only in one sample.

    The ``adata.var['highly_variable']`` boolean mask produced here is
    subsequently used by scVI to subset the input feature space.
    """
    log.info("Selecting %d HVGs (seurat_v3, batch_key=sample_id) …", n_top_genes)
    sc.pp.highly_variable_genes(
        adata,
        n_top_genes=n_top_genes,
        flavor="seurat_v3",
        layer="counts",
        batch_key="sample_id",
        subset=False,  # keep all genes; mark HVGs in adata.var
    )
    n_hvg = adata.var["highly_variable"].sum()
    log.info("%d HVGs selected.", n_hvg)
    return adata


# ─── spatial graphs ───────────────────────────────────────────────────────────

def build_spatial_graphs(adata: sc.AnnData, cfg: dict) -> sc.AnnData:
    """Construct spatial neighbourhood graphs for each sample independently.

    Spatial graphs encode the tissue topology: which cells are physically
    adjacent. This is used downstream by squidpy (Moran's I, neighbourhood
    enrichment) and CellCharter (neighbourhood aggregation before GMM
    clustering).

    Two graph variants are built:
    - **kNN graph** (k = ``spatial.n_neighbors``): connects each cell to its
      k nearest spatial neighbours. Stable and robust to local density
      variation.
    - **Distance-based graph** (radius = ``spatial.radius``, if specified):
      connects cells within a fixed radius in micrometres. Biologically
      interpretable because the radius can be set to reflect known cell-cell
      interaction distances.

    Graphs are built *per sample* to avoid spurious edges connecting cells
    from different tissue sections, which would introduce artificial
    topology that does not reflect real tissue structure.

    The spatial coordinates are expected to be stored in
    ``adata.obsm['spatial']`` as an (n_cells, 2) array of (x, y) positions
    in micrometres.
    """
    sp_cfg = cfg["spatial"]
    n_nb = sp_cfg["n_neighbors"]
    coord_type = sp_cfg.get("coord_type", "generic")
    radius = sp_cfg.get("radius", None)

    sample_ids = adata.obs["sample_id"].unique().tolist()
    log.info("Building spatial graphs for %d samples …", len(sample_ids))

    all_connectivities = []
    all_distances = []
    obs_order = []

    for sid in sample_ids:
        mask = adata.obs["sample_id"] == sid
        sub = adata[mask].copy()

        if "spatial" not in sub.obsm:
            log.warning("Sample %s missing obsm['spatial'] — skipping graph.", sid)
            continue

        # kNN spatial graph
        sq.gr.spatial_neighbors(
            sub,
            n_neighs=n_nb,
            coord_type=coord_type,
            library_key="sample_id",
            key_added="spatial_knn",
        )

        # Distance-based graph (optional)
        if radius is not None:
            sq.gr.spatial_neighbors(
                sub,
                radius=radius,
                coord_type=coord_type,
                library_key="sample_id",
                key_added="spatial_radius",
            )

        # Write connectivity back to the sub-AnnData so we can later
        # reconstruct it on the full object (CellCharter expects
        # obsp['spatial_connectivities'] on the full adata).
        all_connectivities.append(sub.obsp["spatial_knn_connectivities"])
        all_distances.append(sub.obsp["spatial_knn_distances"])
        obs_order.append(sub.obs_names.tolist())

    # Re-assemble the block-diagonal connectivity matrices so that
    # each cell's neighbours are drawn only from its own sample.
    import scipy.sparse as ssp
    from scipy.sparse import block_diag

    flat_order = [name for block in obs_order for name in block]
    reindex = adata.obs_names.get_indexer(flat_order)

    conn_bd = block_diag(all_connectivities, format="csr")
    dist_bd = block_diag(all_distances, format="csr")

    # Permute rows/cols back to the original adata cell order
    perm = np.argsort(reindex)
    inv_perm = np.argsort(perm)
    conn_bd = conn_bd[inv_perm][:, inv_perm]
    dist_bd = dist_bd[inv_perm][:, inv_perm]

    adata.obsp["spatial_connectivities"] = conn_bd
    adata.obsp["spatial_distances"] = dist_bd
    adata.uns["spatial_neighbors"] = {
        "connectivities_key": "spatial_connectivities",
        "distances_key": "spatial_distances",
        "params": {"n_neighbors": n_nb, "coord_type": coord_type},
    }

    log.info("Spatial graphs built (kNN, k=%d).", n_nb)
    return adata


# ─── main ─────────────────────────────────────────────────────────────────────

def main(config_path: str = "config.yaml") -> None:
    cfg = load_config(config_path)
    set_global_seed(cfg["seed"])

    out_dir = Path(cfg["data"]["output_dir"])
    (out_dir / "anndata").mkdir(parents=True, exist_ok=True)
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)
    (out_dir / "tables").mkdir(parents=True, exist_ok=True)

    # 1. Load
    adata = load_samples(cfg["data"]["input_dir"], cfg["models"])

    # 2. QC
    adata = run_qc(adata, cfg)

    # 3. Normalise
    adata = normalise(adata, cfg["preprocessing"]["normalization"])

    # 4. HVG selection
    adata = select_hvgs(adata, cfg["preprocessing"]["n_top_genes"])

    # 5. Spatial graphs
    adata = build_spatial_graphs(adata, cfg)

    # 6. Save QC summary
    qc_cols = [c for c in adata.obs.columns if c in (
        "total_counts", "n_genes_by_counts", "sample_id", "model", "timepoint",
    )]
    qc_df = adata.obs[qc_cols].copy()
    qc_path = out_dir / "tables" / "01_qc_metrics.csv"
    qc_df.to_csv(qc_path)
    log.info("QC metrics saved to %s", qc_path)

    # 7. Checkpoint
    out_path = out_dir / "anndata" / "01_preprocessed.h5ad"
    adata.write_h5ad(out_path)
    log.info("Preprocessed AnnData saved to %s", out_path)
    log.info("Done — %d cells, %d genes (%d HVGs).",
             adata.n_obs, adata.n_vars, adata.var["highly_variable"].sum())


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Preprocessing step for MOG/PLP spatial pipeline.")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    args = parser.parse_args()
    main(args.config)
