"""
03_spatial_domains.py — CellCharter GMM spatial domain identification.

Biological rationale
--------------------
In a diseased spinal cord, distinct tissue compartments (white matter tracts,
grey matter laminae, lesion cores, perilesional zones, meningeal regions) each
harbour characteristic cell-composition and transcriptional states. Identifying
these compartments without prior anatomical annotation requires an approach
that simultaneously considers:

  1. The transcriptional profile of each cell (captured in the scVI latent
     space).
  2. The transcriptional profiles of its spatial neighbours (encoded by
     multi-layer neighbourhood aggregation).
  3. The natural spatial discontinuities in the tissue (encoded by a Delaunay
     triangulation with long-link removal).

CellCharter (Varrone et al. 2024) achieves this by aggregating neighbourhood
expression across N layers of the spatial graph and then fitting a Gaussian
Mixture Model (GMM) to the resulting representation.  GMMs are preferred over
graph-based Leiden clustering because:
  - They produce probabilistic domain assignments useful for downstream
    statistical tests.
  - The number of domains k is chosen objectively via BIC/AIC, which penalises
    model complexity.
  - Domains are defined by their position in a continuous feature space rather
    than by graph topology, which makes cross-timepoint comparison tractable.

Outputs per timepoint include domain proportion trajectories (stacked area
charts), pairwise cosine distance matrices between domain centroids, and flags
for domains that mark peak disease or persist into late/chronic stages.
"""

from __future__ import annotations

import os
import random
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as ssp
from scipy.spatial.distance import cosine
from sklearn.mixture import GaussianMixture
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


def ordered_timepoints(model_cfg: dict) -> list[str]:
    return model_cfg["order"]


# ─── Delaunay spatial graph ────────────────────────────────────────────────────

def build_delaunay_graph(adata: sc.AnnData) -> sc.AnnData:
    """Build a Delaunay triangulation spatial graph, then prune long links.

    A Delaunay triangulation connects every cell to its spatially natural
    neighbours while guaranteeing that no point lies inside the circumcircle
    of any triangle — this minimises pathologically elongated connections.
    Long-link removal (CellCharter's ``cc.gr.remove_long_links``) prunes
    edges that span tissue boundaries (e.g. white-to-grey matter interfaces)
    which would otherwise propagate signals across biologically distinct
    compartments.

    The resulting graph is stored in ``obsp['spatial_connectivities']`` and
    overwrites the kNN graph produced in script 01, since CellCharter's
    neighbourhood aggregation expects this key.
    """
    try:
        import cellcharter as cc
    except ImportError as e:
        raise ImportError(
            "cellcharter is required. Install with: pip install cellcharter"
        ) from e

    log.info("Building Delaunay spatial graph …")
    sq.gr.spatial_neighbors(
        adata,
        library_key="sample_id",
        coord_type="generic",
        delaunay=True,
        key_added="spatial",
    )

    log.info("Removing long links …")
    cc.gr.remove_long_links(adata)

    log.info("Delaunay graph ready.")
    return adata


# ─── neighbourhood aggregation ────────────────────────────────────────────────

def aggregate_neighbours(adata: sc.AnnData, cfg: dict) -> sc.AnnData:
    """Aggregate multi-layer neighbourhood expression into X_cellcharter.

    CellCharter's ``aggregate_neighbors`` walks N layers of the spatial graph
    and computes a weighted aggregation of the chosen latent representation
    (``X_scVI`` by default).  Layer 0 = the cell itself; layer 1 = direct
    neighbours; layer 2 = neighbours-of-neighbours, etc.  This creates a
    representation that encodes the local tissue microenvironment at multiple
    spatial scales without requiring any anatomical labels.

    The resulting matrix ``obsm['X_cellcharter']`` is the input to the GMM.
    """
    try:
        import cellcharter as cc
    except ImportError as e:
        raise ImportError("cellcharter is required. Install with: pip install cellcharter") from e

    cc_cfg = cfg["cellcharter"]
    n_layers = cc_cfg["n_layers"]
    use_rep = cc_cfg["use_rep"]

    if use_rep not in adata.obsm:
        raise ValueError(
            f"obsm['{use_rep}'] not found. Run 02_latent_embedding.py first."
        )

    log.info(
        "Aggregating neighbours: n_layers=%d, use_rep=%s …", n_layers, use_rep
    )
    cc.gr.aggregate_neighbors(adata, n_layers=n_layers, use_rep=use_rep)
    log.info("X_cellcharter shape: %s", adata.obsm["X_cellcharter"].shape)
    return adata


# ─── GMM domain clustering ────────────────────────────────────────────────────

def fit_gmm_range(adata: sc.AnnData, cfg: dict) -> tuple[sc.AnnData, pd.DataFrame]:
    """Fit GMMs over a range of k values and select the best k by BIC.

    BIC (Bayesian Information Criterion) penalises model complexity relative
    to goodness-of-fit, making it well-suited for selecting the number of
    spatial domains: too few domains underfits gross tissue compartments; too
    many domains fragments biologically coherent regions into noise.

    AIC (Akaike IC) is also recorded — when BIC and AIC disagree, the analyst
    should inspect both elbow curves and compare domain maps at the candidate
    k values to make a biologically informed choice.

    Each k is fitted with ``n_init`` random restarts and the best
    (lowest-BIC) solution is retained, ensuring the GMM does not settle in a
    local optimum.
    """
    cc_cfg = cfg["cellcharter"]
    k_values = cc_cfg["gmm_components"]
    cov_type = cc_cfg["covariance_type"]
    n_init = cc_cfg["n_init"]
    seed = cfg["seed"]

    X = adata.obsm["X_cellcharter"]

    records = []
    for k in k_values:
        log.info("Fitting GMM k=%d (cov=%s, n_init=%d) …", k, cov_type, n_init)
        gmm = GaussianMixture(
            n_components=k,
            covariance_type=cov_type,
            n_init=n_init,
            random_state=seed,
            max_iter=300,
        )
        labels = gmm.fit_predict(X)
        bic = gmm.bic(X)
        aic = gmm.aic(X)
        adata.obs[f"CellCharter{k}"] = labels.astype(str)
        records.append({"k": k, "BIC": bic, "AIC": aic})
        log.info("  k=%d → BIC=%.1f, AIC=%.1f", k, bic, aic)

    scores_df = pd.DataFrame(records)

    # Select best k by BIC
    best_k = int(scores_df.loc[scores_df["BIC"].idxmin(), "k"])
    log.info("Best k by BIC: %d", best_k)
    adata.obs["domain"] = adata.obs[f"CellCharter{best_k}"].copy()
    adata.uns["domain_best_k"] = best_k

    return adata, scores_df


def plot_gmm_selection(scores_df: pd.DataFrame, out_dir: Path) -> None:
    """Elbow curve: BIC and AIC vs. number of GMM components."""
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(scores_df["k"], scores_df["BIC"], marker="o", label="BIC", color="#2166ac")
    ax.plot(scores_df["k"], scores_df["AIC"], marker="s", label="AIC", color="#d6604d", linestyle="--")
    ax.axvline(
        scores_df.loc[scores_df["BIC"].idxmin(), "k"],
        color="#2166ac", linestyle=":", alpha=0.6, label="Best k (BIC)"
    )
    ax.set_xlabel("Number of GMM components (k)")
    ax.set_ylabel("Information criterion")
    ax.set_title("GMM model selection")
    ax.legend()
    fig.tight_layout()
    out = out_dir / "figures" / "03_gmm_model_selection.pdf"
    fig.savefig(out)
    plt.close(fig)
    log.info("GMM elbow curve saved to %s", out)


# ─── domain proportion trajectories ──────────────────────────────────────────

def compute_domain_proportions(
    adata: sc.AnnData,
    model_name: str,
    model_cfg: dict,
) -> pd.DataFrame:
    """Compute the fraction of each domain per sample and timepoint.

    Because each timepoint typically has multiple biological replicates
    (separate tissue sections), proportions are computed per ``sample_id``
    rather than collapsed to a single value per timepoint.  This preserves
    within-timepoint variance and allows downstream statistical tests of
    domain proportion changes.

    Returns a long-form DataFrame with columns:
        sample_id, timepoint, domain, proportion
    """
    order = model_cfg["order"]
    mask = adata.obs["model"] == model_name
    sub = adata[mask]

    rows = []
    for sid in sub.obs["sample_id"].unique():
        s_obs = sub.obs[sub.obs["sample_id"] == sid]
        tp = s_obs["timepoint"].iloc[0]
        if tp not in order:
            continue
        counts = s_obs["domain"].value_counts(normalize=True)
        for dom, prop in counts.items():
            rows.append({"sample_id": sid, "timepoint": tp, "domain": dom, "proportion": prop})

    df = pd.DataFrame(rows)
    df["timepoint"] = pd.Categorical(df["timepoint"], categories=order, ordered=True)
    df = df.sort_values(["timepoint", "sample_id", "domain"])
    return df


# ─── centroid distances ───────────────────────────────────────────────────────

def compute_centroid_distances(
    adata: sc.AnnData,
    model_name: str,
    model_cfg: dict,
) -> pd.DataFrame:
    """Pairwise cosine distances between timepoint-averaged domain centroids.

    For each timepoint we average the ``X_cellcharter`` vectors of all cells
    to produce a single centroid vector.  Cosine distance between these
    centroids quantifies transcriptional-spatial divergence between timepoints
    in a manner that is invariant to the overall magnitude of activation (only
    direction matters).

    A large distance from CFA indicates departure from the healthy baseline.
    Symmetry of the distance matrix allows detecting whether recovery
    (remission) truly returns to baseline or plateaus at an intermediate state.
    """
    order = model_cfg["order"]
    mask = adata.obs["model"] == model_name
    sub = adata[mask]
    X = sub.obsm["X_cellcharter"]

    centroids = {}
    for tp in order:
        tp_mask = sub.obs["timepoint"] == tp
        if tp_mask.sum() == 0:
            continue
        centroids[tp] = X[tp_mask.values].mean(axis=0)

    tps = [tp for tp in order if tp in centroids]
    n = len(tps)
    dist_mat = np.zeros((n, n))
    for i, a in enumerate(tps):
        for j, b in enumerate(tps):
            if i != j:
                dist_mat[i, j] = cosine(centroids[a], centroids[b])

    return pd.DataFrame(dist_mat, index=tps, columns=tps)


# ─── peak / remission flags ───────────────────────────────────────────────────

def flag_peak_domains_plp(
    adata: sc.AnnData,
    prop_df: pd.DataFrame,
    model_cfg: dict,
    peak_tps: list[str] | None = None,
    remission_tps: list[str] | None = None,
    threshold_fold: float = 2.0,
) -> pd.DataFrame:
    """Flag domains enriched at disease peaks but depleted at remission (PLP).

    A domain is flagged as 'peak-enriched / remission-depleted' if:
      - Its mean proportion at the union of peak timepoints is at least
        ``threshold_fold`` × its mean proportion at remission timepoints.
      - The remission proportion is < 0.10 (< 10 % of cells in that domain).

    This highlights spatially organised transcriptional states that are
    transiently induced by inflammation and resolve during clinical recovery
    — potential candidates for cell states that drive relapse.
    """
    if peak_tps is None:
        peak_tps = ["peak I", "peak II", "peak III"]
    if remission_tps is None:
        remission_tps = ["remitt I", "remitt II"]

    order = model_cfg["order"]
    domains = prop_df["domain"].unique().tolist()
    records = []
    for dom in domains:
        sub = prop_df[prop_df["domain"] == dom]
        peak_mean = sub[sub["timepoint"].isin(peak_tps)]["proportion"].mean()
        remit_mean = sub[sub["timepoint"].isin(remission_tps)]["proportion"].mean()
        fold = peak_mean / (remit_mean + 1e-6)
        flag = (fold >= threshold_fold) and (remit_mean < 0.10)
        records.append({
            "domain": dom,
            "peak_mean_prop": peak_mean,
            "remit_mean_prop": remit_mean,
            "fold_change": fold,
            "peak_enriched_remission_depleted": flag,
        })
    return pd.DataFrame(records).sort_values("fold_change", ascending=False)


def flag_persistent_domains_mog(
    adata: sc.AnnData,
    prop_df: pd.DataFrame,
    model_cfg: dict,
    persist_tps: list[str] | None = None,
    threshold_prop: float = 0.05,
) -> pd.DataFrame:
    """Flag domains that persist from chronic peak through chronic long (MOG).

    Persistent domains represent transcriptional-spatial states that are
    established at the height of chronic EAE and remain stable rather than
    resolving.  These are candidate regions of irreversible tissue remodelling
    or stable lesion cores.

    A domain is flagged as 'persistent' if its mean proportion exceeds
    ``threshold_prop`` at ALL timepoints in ``persist_tps``.
    """
    if persist_tps is None:
        persist_tps = ["chronic peak", "chronic long"]

    domains = prop_df["domain"].unique().tolist()
    records = []
    for dom in domains:
        sub = prop_df[prop_df["domain"] == dom]
        props_at_persist = [
            sub[sub["timepoint"] == tp]["proportion"].mean()
            for tp in persist_tps
            if tp in sub["timepoint"].values
        ]
        persistent = all(p >= threshold_prop for p in props_at_persist)
        records.append({
            "domain": dom,
            "chronic_peak_mean": props_at_persist[0] if len(props_at_persist) > 0 else np.nan,
            "chronic_long_mean": props_at_persist[-1] if len(props_at_persist) > 1 else np.nan,
            "persistent": persistent,
        })
    return pd.DataFrame(records)


# ─── stacked area chart ───────────────────────────────────────────────────────

def plot_domain_proportions(
    prop_df: pd.DataFrame,
    model_name: str,
    out_dir: Path,
    palette: list[str] | None = None,
) -> None:
    """Stacked area chart: domain proportions across ordered timepoints.

    Each timepoint shows the mean proportion across replicates; individual
    replicate values are shown as semi-transparent dots to preserve visibility
    of within-timepoint variance.
    """
    order = prop_df["timepoint"].cat.categories.tolist()
    domains = sorted(prop_df["domain"].unique())
    if palette is None:
        palette = sns.color_palette("tab20", len(domains))

    # Mean proportion per timepoint per domain
    mean_df = (
        prop_df.groupby(["timepoint", "domain"], observed=True)["proportion"]
        .mean()
        .unstack("domain")
        .reindex(order)
        .fillna(0)
    )

    fig, ax = plt.subplots(figsize=(len(order) * 0.9 + 1, 4))
    x = np.arange(len(order))
    bottom = np.zeros(len(order))

    for i, dom in enumerate(domains):
        if dom not in mean_df.columns:
            continue
        vals = mean_df[dom].values
        ax.bar(x, vals, bottom=bottom, color=palette[i % len(palette)], label=f"Domain {dom}", width=0.8)
        bottom += vals

    # Replicate dots
    for i, dom in enumerate(domains):
        for j, tp in enumerate(order):
            rep_vals = prop_df[(prop_df["timepoint"] == tp) & (prop_df["domain"] == dom)]["proportion"].values
            if len(rep_vals) == 0:
                continue
            bot = mean_df.loc[tp, :domains[i-1]].sum() if i > 0 else 0
            ax.scatter(
                [j] * len(rep_vals),
                bot + rep_vals,
                color="black", s=15, alpha=0.4, zorder=5,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(order, rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("Domain proportion")
    ax.set_title(f"{model_name} — spatial domain proportions over time")
    ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8)
    fig.tight_layout()
    out = out_dir / "figures" / f"03_domain_proportions_{model_name}.pdf"
    fig.savefig(out)
    plt.close(fig)
    log.info("Domain proportion chart saved to %s", out)


def plot_centroid_distances(
    dist_df: pd.DataFrame,
    model_name: str,
    out_dir: Path,
) -> None:
    """Heatmap of pairwise cosine distances between timepoint centroids."""
    fig, ax = plt.subplots(figsize=(len(dist_df) * 0.7 + 1, len(dist_df) * 0.7 + 1))
    sns.heatmap(
        dist_df,
        ax=ax,
        cmap="YlOrRd",
        square=True,
        linewidths=0.4,
        annot=True,
        fmt=".2f",
        cbar_kws={"label": "Cosine distance"},
    )
    ax.set_title(f"{model_name} — timepoint centroid distances")
    fig.tight_layout()
    out = out_dir / "figures" / f"03_centroid_distances_{model_name}.pdf"
    fig.savefig(out)
    plt.close(fig)
    log.info("Centroid distance heatmap saved to %s", out)


# ─── main ─────────────────────────────────────────────────────────────────────

def main(config_path: str = "config.yaml") -> None:
    cfg = load_config(config_path)
    set_global_seed(cfg["seed"])

    out_dir = Path(cfg["data"]["output_dir"])
    in_path = out_dir / "anndata" / "02_embedded.h5ad"

    log.info("Loading embedded AnnData from %s …", in_path)
    adata = sc.read_h5ad(in_path)

    # 1. Delaunay spatial graph
    adata = build_delaunay_graph(adata)

    # 2. Neighbourhood aggregation
    adata = aggregate_neighbours(adata, cfg)

    # 3. GMM range
    adata, scores_df = fit_gmm_range(adata, cfg)

    # 4. Save BIC/AIC table
    scores_path = out_dir / "tables" / "gmm_model_selection.csv"
    scores_df.to_csv(scores_path, index=False)
    log.info("GMM scores saved to %s", scores_path)

    # 5. Elbow plot
    plot_gmm_selection(scores_df, out_dir)

    # 6. Per-model analyses
    for model_name, model_cfg in cfg["models"].items():
        log.info("=== %s domain analysis ===", model_name)

        # Domain proportions
        prop_df = compute_domain_proportions(adata, model_name, model_cfg)
        prop_path = out_dir / "tables" / f"03_domain_proportions_{model_name}.csv"
        prop_df.to_csv(prop_path, index=False)

        # Centroid distance matrix
        dist_df = compute_centroid_distances(adata, model_name, model_cfg)
        dist_path = out_dir / "tables" / f"03_centroid_distances_{model_name}.csv"
        dist_df.to_csv(dist_path)

        # Flags
        if model_name == "PLP":
            peak_flags = flag_peak_domains_plp(adata, prop_df, model_cfg)
            peak_flags.to_csv(out_dir / "tables" / "03_peak_domains_PLP.csv", index=False)
            log.info("PLP peak-enriched domains:\n%s", peak_flags[peak_flags["peak_enriched_remission_depleted"]])

        if model_name == "MOG":
            persist_flags = flag_persistent_domains_mog(adata, prop_df, model_cfg)
            persist_flags.to_csv(out_dir / "tables" / "03_persistent_domains_MOG.csv", index=False)
            log.info("MOG persistent domains:\n%s", persist_flags[persist_flags["persistent"]])

        # Figures
        palette = cfg["colors"].get(model_name)
        plot_domain_proportions(prop_df, model_name, out_dir, palette=None)
        plot_centroid_distances(dist_df, model_name, out_dir)

    # 7. Save checkpoint
    out_path = out_dir / "anndata" / "03_domains.h5ad"
    adata.write_h5ad(out_path)
    log.info("Domain AnnData saved to %s", out_path)
    log.info("Done. Best k = %d.", adata.uns["domain_best_k"])


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Spatial domain identification for MOG/PLP pipeline.")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    args = parser.parse_args()
    main(args.config)
