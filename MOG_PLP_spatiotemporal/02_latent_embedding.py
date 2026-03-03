"""
02_latent_embedding.py — scVI latent space + optional BANKSY neighbourhood augmentation.

Biological rationale
--------------------
Single-cell RNA data from spatially resolved experiments face two confounds
that must be disentangled before biological patterns can be interpreted:

  1. **Technical batch effects** introduced by different tissue sections,
     capture chips, or experiment dates. scVI (Lopez et al. 2018) models
     these effects explicitly via a hierarchical VAE that separates a shared
     biological latent space from per-batch nuisance variables.

  2. **Cell-intrinsic vs. tissue-context signal.** A single cell's
     transcriptome reflects both its own gene-expression programme and
     paracrine signals received from surrounding cells. The BANKSY approach
     (Singhal et al. 2024) augments each cell's latent vector with a
     weighted average of its spatial neighbours' latent vectors, allowing
     the embedding to capture neighbourhood context without requiring
     pre-labelled cell types.

Both MOG and PLP samples are embedded jointly in the same latent space to
enable direct cross-model comparisons. The CFA (healthy) timepoints from
both models serve as shared anchors.

No cell-type or compartment annotations are introduced at any step.
"""

from __future__ import annotations

import os
import random
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as ssp
import scanpy as sc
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
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


# ─── scVI training ────────────────────────────────────────────────────────────

def train_scvi(adata: sc.AnnData, cfg: dict) -> sc.AnnData:
    """Train a scVI model and store the latent representation in obsm['X_scVI'].

    scVI is a deep generative model that learns a low-dimensional latent
    representation of gene expression while explicitly modelling:
      - Negative-binomial count noise (appropriate for UMI data)
      - Library-size variation per cell
      - Sample/batch effects via the ``batch_key`` encoder input

    Categorical covariates (``model``, ``timepoint``) are passed to the
    decoder to improve reconstruction fidelity, but the latent space is
    actively disentangled from them.  This ensures that the 20-dimensional
    latent space captures shared biological variation across disease models
    and timepoints rather than confounded technical differences.

    The model is saved to disk so that latent vectors can be regenerated
    exactly with the same seed.

    Parameters
    ----------
    adata:
        Preprocessed AnnData with ``layers['counts']`` and
        ``var['highly_variable']`` set by script 01.
    cfg:
        Full config dict.

    Returns
    -------
    AnnData with ``obsm['X_scVI']`` (n_cells × n_latent) populated.
    """
    import scvi

    scvi_cfg = cfg["scvi"]
    seed = cfg["seed"]

    scvi.settings.seed = seed
    scvi.settings.num_threads = min(8, os.cpu_count() or 4)

    log.info("Setting up scVI AnnData …")
    scvi.model.SCVI.setup_anndata(
        adata,
        layer="counts",
        batch_key=scvi_cfg["batch_key"],
        categorical_covariate_keys=scvi_cfg.get("categorical_covariates", []),
    )

    model = scvi.model.SCVI(
        adata,
        n_latent=scvi_cfg["n_latent"],
        n_layers=scvi_cfg.get("n_layers", 2),
        gene_likelihood="nb",
        latent_distribution="normal",
    )

    log.info(
        "Training scVI: n_latent=%d, n_epochs=%d, batch_key=%s …",
        scvi_cfg["n_latent"], scvi_cfg["n_epochs"], scvi_cfg["batch_key"],
    )
    model.train(
        max_epochs=scvi_cfg["n_epochs"],
        early_stopping=scvi_cfg.get("early_stopping", True),
        early_stopping_patience=scvi_cfg.get("early_stopping_patience", 30),
        plan_kwargs={"lr": 1e-3},
    )

    # Save model weights
    model_dir = Path(cfg["data"]["output_dir"]) / "models" / "scVI"
    model_dir.mkdir(parents=True, exist_ok=True)
    model.save(str(model_dir), overwrite=True)
    log.info("scVI model saved to %s", model_dir)

    adata.obsm["X_scVI"] = model.get_latent_representation()
    log.info("scVI latent representation stored in obsm['X_scVI'] (%d dims).", scvi_cfg["n_latent"])
    return adata


# ─── BANKSY neighbourhood augmentation ───────────────────────────────────────

def banksy_augment(adata: sc.AnnData, cfg: dict) -> sc.AnnData:
    """Augment the scVI latent vectors with spatial neighbourhood context.

    Inspired by BANKSY (Singhal et al. 2024), this function constructs a
    'neighbourhood-aware' embedding by appending, to each cell's latent
    vector, a weighted average of its spatial neighbours' latent vectors.
    The weighting uses inverse-distance exponential decay:

        w_ij = exp(-λ · d_ij)  where λ = banksy.decay

    A small λ gives roughly equal weight to all neighbours (emphasises
    tissue domain context). A larger λ weights closer neighbours more
    heavily (emphasises local microenvironment).

    The concatenated vector (cell-intrinsic + neighbourhood-context) is
    stored in ``obsm['X_scVI_banksy']`` and used for UMAP and domain
    clustering. The original ``obsm['X_scVI']`` is kept unchanged so that
    pseudotime and other purely transcriptional analyses can use the
    cell-intrinsic embedding.

    This step operates entirely in latent space and requires no gene-level
    annotations — spatial context emerges from data topology alone.
    """
    bk_cfg = cfg.get("banksy", {})
    decay = float(bk_cfg.get("decay", 0.2))

    if "spatial_connectivities" not in adata.obsp or "spatial_distances" not in adata.obsp:
        raise ValueError(
            "Spatial graph not found. Run 01_preprocessing.py first or check "
            "that obsp['spatial_connectivities'] and obsp['spatial_distances'] exist."
        )

    log.info("Running BANKSY neighbourhood aggregation (λ=%.2f) …", decay)

    Z = adata.obsm["X_scVI"]          # (n_cells, n_latent)
    D = adata.obsp["spatial_distances"]  # sparse (n_cells, n_cells) distances

    # Convert distances to inverse-distance weights with exponential decay.
    # We work on the sparse matrix directly to avoid materialising a dense
    # n_cells × n_cells matrix.
    W = D.copy()
    W.data = np.exp(-decay * W.data)   # in-place on non-zero entries

    # Row-normalise so that each cell's neighbour weights sum to 1.
    row_sums = np.asarray(W.sum(axis=1)).ravel()
    row_sums[row_sums == 0] = 1.0     # avoid division by zero for isolated cells
    W = ssp.diags(1.0 / row_sums) @ W

    # Neighbourhood-averaged latent vectors
    Z_nbr = W @ Z                      # (n_cells, n_latent)

    # Concatenate cell-intrinsic and neighbourhood vectors
    Z_aug = np.concatenate([Z, Z_nbr], axis=1)  # (n_cells, 2 * n_latent)
    adata.obsm["X_scVI_banksy"] = Z_aug
    log.info(
        "BANKSY augmentation done. X_scVI_banksy shape: %s", Z_aug.shape
    )
    return adata


# ─── UMAP ─────────────────────────────────────────────────────────────────────

def compute_umap(adata: sc.AnnData, cfg: dict) -> sc.AnnData:
    """Compute UMAP from the augmented (or plain scVI) latent space.

    UMAP is used *only* for visualisation.  All clustering and trajectory
    analyses use the latent vectors directly, not UMAP coordinates, to
    avoid artefacts introduced by the non-linear UMAP projection.

    We build a k-NN graph in latent space first (sc.pp.neighbors with
    use_rep='X_scVI_banksy') and then run UMAP on that graph.  This ensures
    that UMAP topology reflects the latent-space structure rather than raw
    gene expression.
    """
    seed = cfg["seed"]
    use_rep = "X_scVI_banksy" if "X_scVI_banksy" in adata.obsm else "X_scVI"

    log.info("Building k-NN graph in latent space (use_rep=%s) …", use_rep)
    sc.pp.neighbors(adata, use_rep=use_rep, n_neighbors=15, random_state=seed)

    log.info("Computing UMAP …")
    sc.tl.umap(adata, random_state=seed)
    log.info("UMAP stored in obsm['X_umap'].")
    return adata


# ─── Leiden clustering (exploratory, not used as labels downstream) ───────────

def leiden_clustering(adata: sc.AnnData, cfg: dict) -> sc.AnnData:
    """Compute Leiden clusters at multiple resolutions for exploratory use.

    These clusters are computed for QC and exploratory visualisation only.
    They are NOT used as input to any downstream analysis — all biological
    structure is derived from unsupervised methods (GMM domains, NMF programs,
    pseudotime).  The clusters are stored in obs but clearly named to
    distinguish them from the primary domain calls produced by CellCharter.
    """
    seed = cfg["seed"]
    for res in cfg["clustering"]["resolutions"]:
        key = f"leiden_r{res}"
        sc.tl.leiden(adata, resolution=res, random_state=seed, key_added=key)
        log.info("Leiden (res=%.1f) stored in obs['%s'].", res, key)
    return adata


# ─── main ─────────────────────────────────────────────────────────────────────

def main(config_path: str = "config.yaml") -> None:
    cfg = load_config(config_path)
    set_global_seed(cfg["seed"])

    out_dir = Path(cfg["data"]["output_dir"])
    in_path = out_dir / "anndata" / "01_preprocessed.h5ad"

    log.info("Loading preprocessed AnnData from %s …", in_path)
    adata = sc.read_h5ad(in_path)

    # 1. Train scVI
    adata = train_scvi(adata, cfg)

    # 2. BANKSY neighbourhood augmentation (optional)
    if cfg.get("banksy", {}).get("enabled", True):
        adata = banksy_augment(adata, cfg)
    else:
        log.info("BANKSY disabled — using plain X_scVI for UMAP.")

    # 3. UMAP
    adata = compute_umap(adata, cfg)

    # 4. Exploratory Leiden clustering
    adata = leiden_clustering(adata, cfg)

    # 5. Save embedding table for downstream use without loading full AnnData
    emb_df = pd.DataFrame(
        adata.obsm["X_umap"], index=adata.obs_names, columns=["UMAP1", "UMAP2"]
    )
    emb_df = emb_df.join(adata.obs[["sample_id", "model", "timepoint"]])
    emb_path = out_dir / "tables" / "02_umap_coords.csv"
    emb_df.to_csv(emb_path)
    log.info("UMAP coordinates saved to %s", emb_path)

    # 6. Save checkpoint
    out_path = out_dir / "anndata" / "02_embedded.h5ad"
    adata.write_h5ad(out_path)
    log.info("Embedded AnnData saved to %s", out_path)
    log.info("Done.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Latent embedding step for MOG/PLP spatial pipeline.")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    args = parser.parse_args()
    main(args.config)
