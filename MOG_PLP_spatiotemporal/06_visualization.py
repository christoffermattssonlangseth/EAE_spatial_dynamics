"""
06_visualization.py — Publication-quality figures for the MOG/PLP spatial pipeline.

Biological rationale
--------------------
This script consolidates all analysis results into a coherent figure set
suitable for publication.  Each figure is designed to communicate a specific
biological question:

  - UMAP panels: Where do cells from each timepoint / model / domain sit in
    the shared transcriptional landscape?  Do disease timepoints form
    continuous or discontinuous trajectories?

  - Spatial domain maps: What is the spatial organisation of transcriptional
    domains in the spinal cord at each disease stage?  Do lesions expand,
    contract, or spatially reorganise across the disease course?

  - Centroid distance heatmaps: How transcriptionally divergent are different
    timepoints?  Does remission (PLP) or chronic long (MOG) return to the
    CFA baseline or stabilise at an intermediate state?

  - Pseudotime gene heatmaps: Which genes are dynamically regulated during
    disease progression?  Are there distinct waves of gene expression that
    correlate with clinical phases?

  - PLP peak/remission distance plots: Do disease peaks share a transcriptional
    programme?  Is remission a genuine return to health or a primed state?

  - MOG vs PLP divergence timeline: At what disease stage do the chronic and
    relapsing-remitting models transcriptionally diverge?

  - NMF Moran's I heatmap: Which gene programmes are spatially organised, and
    does their spatial structure change across disease stages?

  - Stacked area charts: How do spatial domain proportions change across the
    disease time course?

All figures are saved as PDF to preserve vector resolution for publication.
"""

from __future__ import annotations

import os
import random
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import scanpy as sc
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Patch
import seaborn as sns
import yaml

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

# Global aesthetics
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "pdf.fonttype": 42,      # embed fonts in PDF for editable vector text
    "svg.fonttype": "none",
})


# ─── helpers ──────────────────────────────────────────────────────────────────

def load_config(path: str = "config.yaml") -> dict:
    with open(path) as fh:
        return yaml.safe_load(fh)


def set_global_seed(seed: int) -> None:
    np.random.seed(seed)
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def save_fig(fig: plt.Figure, path: Path, dpi: int = 300) -> None:
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    log.info("Saved: %s", path)


def timepoint_palette(model_name: str, cfg: dict) -> dict[str, str]:
    """Return {timepoint: color} mapping for a given model."""
    order = cfg["models"][model_name]["order"]
    colors = cfg["colors"][model_name]
    return {tp: colors[i % len(colors)] for i, tp in enumerate(order)}


def domain_palette(adata: sc.AnnData) -> dict[str, str]:
    """Auto-generate a categorical palette for domain labels."""
    domains = sorted(adata.obs["domain"].unique().tolist())
    colors = sns.color_palette("tab20", len(domains))
    return {d: matplotlib.colors.to_hex(c) for d, c in zip(domains, colors)}


# ─── Figure 1: UMAP panels ────────────────────────────────────────────────────

def fig_umap_overview(adata: sc.AnnData, cfg: dict, out_dir: Path) -> None:
    """4-panel UMAP: timepoint, model, domain, pseudotime.

    Panels:
      A: Cells coloured by timepoint (per model colour scheme)
      B: Cells coloured by model (MOG vs PLP)
      C: Cells coloured by spatial domain (best-k GMM)
      D: Cells coloured by diffusion pseudotime

    This composite figure provides an at-a-glance view of the transcriptional
    landscape shared across both disease models and the relationship between
    latent structure, spatial domains, and disease progression.
    """
    umap = adata.obsm["X_umap"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes = axes.ravel()

    # Panel A: timepoint
    ax = axes[0]
    for model_name, model_cfg in cfg["models"].items():
        pal = timepoint_palette(model_name, cfg)
        for tp in model_cfg["order"]:
            mask = (adata.obs["model"] == model_name) & (adata.obs["timepoint"] == tp)
            if mask.sum() == 0:
                continue
            ax.scatter(
                umap[mask.values, 0], umap[mask.values, 1],
                c=pal[tp], s=1, alpha=0.4, rasterized=True, label=f"{model_name} {tp}",
            )
    ax.set_title("Timepoint")
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    ax.legend(markerscale=4, fontsize=6, bbox_to_anchor=(1.01, 1), loc="upper left",
              ncol=1, frameon=False)
    ax.axis("off")

    # Panel B: model
    ax = axes[1]
    model_colors = {"MOG": "#d62728", "PLP": "#1f77b4"}
    for model_name, color in model_colors.items():
        mask = adata.obs["model"] == model_name
        ax.scatter(
            umap[mask.values, 0], umap[mask.values, 1],
            c=color, s=1, alpha=0.4, label=model_name, rasterized=True,
        )
    ax.set_title("Disease model")
    ax.legend(markerscale=6, frameon=False)
    ax.axis("off")

    # Panel C: domain
    ax = axes[2]
    dom_pal = domain_palette(adata)
    for dom, color in dom_pal.items():
        mask = adata.obs["domain"] == dom
        ax.scatter(
            umap[mask.values, 0], umap[mask.values, 1],
            c=color, s=1, alpha=0.4, label=f"Domain {dom}", rasterized=True,
        )
    ax.set_title(f"Spatial domain (k={adata.uns.get('domain_best_k', '?')})")
    ax.legend(markerscale=6, fontsize=7, bbox_to_anchor=(1.01, 1), loc="upper left",
              frameon=False)
    ax.axis("off")

    # Panel D: pseudotime
    ax = axes[3]
    if "dpt_pseudotime" in adata.obs:
        ptime = adata.obs["dpt_pseudotime"].values
        finite = np.isfinite(ptime)
        scatter = ax.scatter(
            umap[finite, 0], umap[finite, 1],
            c=ptime[finite], cmap="plasma", s=1, alpha=0.4, rasterized=True,
        )
        plt.colorbar(scatter, ax=ax, label="Pseudotime", shrink=0.7)
    else:
        ax.text(0.5, 0.5, "No pseudotime\ncomputed",
                ha="center", va="center", transform=ax.transAxes)
    ax.set_title("Diffusion pseudotime")
    ax.axis("off")

    fig.suptitle("UMAP overview — MOG/PLP spatiotemporal analysis", fontsize=11, y=1.01)
    fig.tight_layout()
    save_fig(fig, out_dir / "figures" / "06_umap_overview.pdf")


def fig_umap_per_resolution(adata: sc.AnnData, cfg: dict, out_dir: Path) -> None:
    """One UMAP per Leiden resolution, coloured by cluster label."""
    resolutions = cfg["clustering"]["resolutions"]
    ncols = len(resolutions)
    fig, axes = plt.subplots(1, ncols, figsize=(5 * ncols, 4))
    if ncols == 1:
        axes = [axes]

    umap = adata.obsm["X_umap"]

    for ax, res in zip(axes, resolutions):
        key = f"leiden_r{res}"
        if key not in adata.obs:
            ax.text(0.5, 0.5, f"{key}\nnot found", ha="center", va="center",
                    transform=ax.transAxes)
            continue
        labels = adata.obs[key].astype(str)
        unique_labels = sorted(labels.unique(), key=lambda x: int(x) if x.isdigit() else 0)
        pal = sns.color_palette("tab20", len(unique_labels))
        for lbl, col in zip(unique_labels, pal):
            mask = labels == lbl
            ax.scatter(umap[mask, 0], umap[mask, 1], c=[col], s=1,
                       alpha=0.4, rasterized=True, label=lbl)
        ax.set_title(f"Leiden r={res}")
        ax.axis("off")
        ax.legend(markerscale=6, fontsize=6, ncol=2, frameon=False,
                  bbox_to_anchor=(1.01, 1), loc="upper left")

    fig.tight_layout()
    save_fig(fig, out_dir / "figures" / "06_umap_leiden_resolutions.pdf")


# ─── Figure 2: Spatial domain maps ────────────────────────────────────────────

def fig_spatial_domain_maps(adata: sc.AnnData, cfg: dict, out_dir: Path) -> None:
    """Per-timepoint spatial maps coloured by domain, one panel per sample.

    For each model, we lay out panels in the order defined by the model's
    timepoint sequence.  Each panel shows the (x, y) spatial coordinates of
    all cells in one tissue section, coloured by GMM domain.  This allows
    direct visual inspection of spatial domain organisation across disease
    stages without any anatomical annotation.

    Multiple replicates per timepoint are shown as separate panels, preserving
    within-timepoint variance that would be lost in a single merged map.
    """
    dom_pal = domain_palette(adata)

    for model_name, model_cfg in cfg["models"].items():
        order = model_cfg["order"]
        model_mask = adata.obs["model"] == model_name
        model_sub = adata[model_mask]

        # Collect sample IDs per timepoint (preserves replicate order)
        tp_to_samples: dict[str, list[str]] = {}
        for tp in order:
            sids = model_sub.obs[model_sub.obs["timepoint"] == tp]["sample_id"].unique().tolist()
            if sids:
                tp_to_samples[tp] = sids

        # Layout: rows = timepoints, cols = max replicates
        max_reps = max((len(v) for v in tp_to_samples.values()), default=1)
        n_tps = len(tp_to_samples)
        if n_tps == 0:
            continue

        fig, axes = plt.subplots(
            n_tps, max_reps,
            figsize=(max_reps * 3.5, n_tps * 3),
            squeeze=False,
        )

        for row_idx, tp in enumerate(order):
            if tp not in tp_to_samples:
                for col in axes[row_idx]:
                    col.axis("off")
                continue
            sids = tp_to_samples[tp]
            for col_idx in range(max_reps):
                ax = axes[row_idx][col_idx]
                if col_idx >= len(sids):
                    ax.axis("off")
                    continue
                sid = sids[col_idx]
                sid_mask = (model_sub.obs["sample_id"] == sid)
                sub = model_sub[sid_mask]

                if "spatial" not in sub.obsm:
                    ax.text(0.5, 0.5, "No spatial\ncoords", ha="center", va="center",
                            transform=ax.transAxes, fontsize=7)
                    ax.axis("off")
                    continue

                xy = sub.obsm["spatial"]
                domains = sub.obs["domain"].astype(str)
                for dom, color in dom_pal.items():
                    mask = domains == dom
                    ax.scatter(
                        xy[mask, 0], xy[mask, 1],
                        c=color, s=1.5, alpha=0.7, rasterized=True,
                    )
                ax.set_aspect("equal")
                ax.axis("off")
                ax.set_title(f"{tp}\n{sid}", fontsize=7)

        # Legend on the right of the last panel
        legend_elements = [
            Patch(facecolor=col, label=f"Domain {dom}")
            for dom, col in dom_pal.items()
        ]
        fig.legend(
            handles=legend_elements,
            loc="center right",
            fontsize=7,
            frameon=False,
            bbox_to_anchor=(1.02, 0.5),
        )
        fig.suptitle(f"{model_name} — Spatial domain maps", fontsize=11)
        fig.tight_layout()
        save_fig(fig, out_dir / "figures" / f"06_spatial_maps_{model_name}.pdf")


# ─── Figure 3: Centroid distance heatmaps ────────────────────────────────────

def fig_centroid_distance_heatmaps(out_dir: Path, cfg: dict) -> None:
    """Load pre-computed centroid distance CSVs and produce heatmaps."""
    for model_name in cfg["models"]:
        csv_path = out_dir / "tables" / f"03_centroid_distances_{model_name}.csv"
        if not csv_path.exists():
            log.warning("Centroid distance CSV not found: %s", csv_path)
            continue
        dist_df = pd.read_csv(csv_path, index_col=0)
        fig, ax = plt.subplots(figsize=(len(dist_df) * 0.75 + 1.5, len(dist_df) * 0.75 + 1))
        sns.heatmap(
            dist_df,
            ax=ax,
            cmap="YlOrRd",
            square=True,
            linewidths=0.5,
            annot=True,
            fmt=".2f",
            cbar_kws={"label": "Cosine distance"},
        )
        ax.set_title(f"{model_name} — Timepoint centroid cosine distances")
        ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")
        fig.tight_layout()
        save_fig(fig, out_dir / "figures" / f"06_centroid_distances_{model_name}.pdf")


# ─── Figure 4: Pseudotime heatmaps ───────────────────────────────────────────

def fig_pseudotime_gene_heatmaps(out_dir: Path, cfg: dict) -> None:
    """Reproduce the pseudotime gene heatmaps from individual model top-gene CSVs.

    This function is a lightweight wrapper that reproduces the heatmap produced
    in 04_temporal_dynamics.py but reads from the saved CSV rather than
    recomputing — useful for rapid figure regeneration without rerunning the
    full pipeline.

    The heatmaps produced here use the saved AnnData checkpoint to re-derive
    expression values.
    """
    # Load AnnData from the temporal checkpoint (has pseudotime)
    adata_path = out_dir / "anndata" / "04_temporal.h5ad"
    if not adata_path.exists():
        log.warning("04_temporal.h5ad not found — skipping pseudotime heatmap.")
        return

    adata = sc.read_h5ad(adata_path)

    for model_name in cfg["models"]:
        csv_path = out_dir / "tables" / f"04_top_dynamic_genes_{model_name}.csv"
        if not csv_path.exists():
            log.warning("Top genes CSV missing: %s", csv_path)
            continue

        top_genes_df = pd.read_csv(csv_path)
        import scipy.sparse as ssp

        model_mask = adata.obs["model"] == model_name
        sub = adata[model_mask]

        if "dpt_pseudotime" not in sub.obs:
            log.warning("No pseudotime for %s. Skipping.", model_name)
            continue

        top_genes = [g for g in top_genes_df["gene"].tolist() if g in sub.var_names]
        if not top_genes:
            continue

        gene_idx = [sub.var_names.get_loc(g) for g in top_genes]
        ptime = sub.obs["dpt_pseudotime"].values
        valid = np.isfinite(ptime)
        order = np.argsort(ptime[valid])

        expr_raw = sub.X[valid][:, gene_idx]
        if ssp.issparse(expr_raw):
            expr_raw = expr_raw.toarray()
        expr = np.asarray(expr_raw)[order]

        # Bin into 50 pseudotime intervals
        n_bins = 50
        n_cells = expr.shape[0]
        bin_size = max(n_cells // n_bins, 1)
        bins = np.array_split(expr, np.arange(bin_size, n_cells, bin_size))
        mat = np.vstack([b.mean(axis=0) for b in bins]).T

        # Order genes by peak pseudotime bin
        peak_idx = np.argmax(mat, axis=1)
        gene_order = np.argsort(peak_idx)
        mat = mat[gene_order]
        ordered_genes = [top_genes[i] for i in gene_order]

        fig, ax = plt.subplots(figsize=(10, max(4, len(ordered_genes) * 0.35 + 1)))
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
        ax.set_title(f"{model_name} — Top 20 dynamic genes along pseudotime")
        fig.tight_layout()
        save_fig(fig, out_dir / "figures" / f"06_pseudotime_heatmap_{model_name}.pdf")


# ─── Figure 5: PLP peak vs remission distance ────────────────────────────────

def fig_plp_peak_remission(out_dir: Path) -> None:
    """Visualise Mahalanobis distance of timepoints from CFA and peak overlap.

    Panel A: Barplot of mean Mahalanobis distance from CFA for remission and
    monophasic timepoints vs. CFA itself (should be ~0) and peak I (should be
    large).  If remission bars are close to CFA, cells have genuinely returned
    to baseline.  If they are intermediate, a primed state is retained.

    Panel B: Summary of the peak I vs II permutation test as a text annotation
    or effect size bar.
    """
    mahal_path = out_dir / "tables" / "04_PLP_remission_mahalanobis.csv"
    peak_path = out_dir / "tables" / "04_PLP_peak_overlap.csv"

    if not mahal_path.exists():
        log.warning("Mahalanobis CSV not found. Skipping PLP peak/remission figure.")
        return

    mahal_df = pd.read_csv(mahal_path)
    peak_df = pd.read_csv(peak_path) if peak_path.exists() else None

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    # Panel A: Mahalanobis distance barplot
    ax = axes[0]
    order = ["PLP CFA", "monophasic", "remitt I", "remitt II"]
    plot_df = mahal_df[mahal_df["timepoint"].isin(order)].copy()
    plot_df["timepoint"] = pd.Categorical(plot_df["timepoint"], categories=order, ordered=True)
    plot_df = plot_df.sort_values("timepoint")

    colors = ["#2ca02c", "#9467bd", "#1f77b4", "#17becf"]
    bars = ax.bar(
        plot_df["timepoint"],
        plot_df["mahal_mean"],
        yerr=plot_df["mahal_std"],
        color=colors[:len(plot_df)],
        capsize=4,
        edgecolor="black",
        linewidth=0.5,
    )
    ax.set_ylabel("Mahalanobis distance from CFA")
    ax.set_xlabel("Timepoint")
    ax.set_title("PLP — transcriptional distance from healthy baseline")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha="right")

    # Panel B: peak overlap summary
    ax2 = axes[1]
    if peak_df is not None and not peak_df.empty:
        obs_dist = float(peak_df["observed_centroid_distance"].iloc[0])
        p_val = float(peak_df["permutation_p_value"].iloc[0])
        conclusion = str(peak_df["conclusion"].iloc[0]) if "conclusion" in peak_df.columns else ""

        ax2.bar(["Observed dist.\nPeak I vs II"], [obs_dist], color="#e31a1c", edgecolor="black")
        ax2.text(
            0, obs_dist + obs_dist * 0.05,
            f"p={p_val:.3f}",
            ha="center", va="bottom", fontsize=9,
        )
        ax2.set_ylabel("Centroid L2 distance (scVI latent)")
        ax2.set_title("PLP — Peak I vs. Peak II transcriptional overlap")
        if conclusion:
            ax2.set_xlabel(f"Conclusion: {conclusion.replace('_', ' ')}", fontsize=8)
    else:
        ax2.text(0.5, 0.5, "Peak overlap data\nnot available",
                 ha="center", va="center", transform=ax2.transAxes)

    fig.tight_layout()
    save_fig(fig, out_dir / "figures" / "06_PLP_peak_remission.pdf")


# ─── Figure 6: MOG vs PLP divergence timeline ────────────────────────────────

def fig_cross_model_divergence(out_dir: Path, cfg: dict) -> None:
    """Line plot of L2 distance from shared CFA centroid across timepoints.

    Each model has its own curve, with the x-axis ordered by biological time.
    Both curves start at CFA (distance ≈ 0 if batch correction is effective)
    and diverge as disease progresses.  The figure visually answers: at which
    timepoint does EAE pathology emerge and when do the two models diverge?
    """
    cfa_dist_path = out_dir / "tables" / "04_distance_from_cfa.csv"
    if not cfa_dist_path.exists():
        log.warning("Distance-from-CFA CSV not found. Skipping divergence timeline.")
        return

    df = pd.read_csv(cfa_dist_path)
    fig, ax = plt.subplots(figsize=(10, 4))

    model_colors = {"MOG": "#d62728", "PLP": "#1f77b4"}
    model_markers = {"MOG": "o", "PLP": "s"}

    for model_name, model_cfg in cfg["models"].items():
        order = model_cfg["order"]
        sub = df[df["model"] == model_name].copy()
        sub["timepoint"] = pd.Categorical(sub["timepoint"], categories=order, ordered=True)
        sub = sub.sort_values("timepoint")
        color = model_colors.get(model_name, "gray")
        marker = model_markers.get(model_name, "o")

        x_pos = np.arange(len(sub))
        ax.plot(
            x_pos,
            sub["mean_dist_from_cfa"],
            color=color,
            marker=marker,
            linewidth=1.5,
            markersize=6,
            label=model_name,
        )
        ax.fill_between(
            x_pos,
            sub["mean_dist_from_cfa"] - sub["std_dist_from_cfa"],
            sub["mean_dist_from_cfa"] + sub["std_dist_from_cfa"],
            color=color, alpha=0.15,
        )
        ax.set_xticks(x_pos)
        ax.set_xticklabels(sub["timepoint"].tolist(), rotation=40, ha="right", fontsize=8)

    ax.set_ylabel("Mean L2 distance from CFA centroid (scVI latent)")
    ax.set_xlabel("Timepoint")
    ax.set_title("MOG vs PLP — divergence from healthy baseline")
    ax.legend(frameon=False)
    ax.axhline(0, color="black", linestyle=":", linewidth=0.8)
    fig.tight_layout()
    save_fig(fig, out_dir / "figures" / "06_cross_model_divergence.pdf")


# ─── Figure 7: NMF Moran's I heatmap ─────────────────────────────────────────

def fig_nmf_moran_heatmaps(out_dir: Path, cfg: dict) -> None:
    """Reload Moran's I pivot tables and produce combined heatmaps per k."""
    for k in cfg["nmf"]["k_values"]:
        for model_name, model_cfg in cfg["models"].items():
            csv_path = out_dir / "tables" / f"05_moran_pivot_{model_name}_k{k}.csv"
            if not csv_path.exists():
                log.warning("Moran's I pivot not found: %s", csv_path)
                continue
            pivot = pd.read_csv(csv_path, index_col=0)
            # Enforce timepoint order
            order = [tp for tp in model_cfg["order"] if tp in pivot.columns]
            pivot = pivot[order]

            fig, ax = plt.subplots(figsize=(max(6, len(pivot.columns) * 0.8 + 1.5),
                                            max(4, k * 0.5 + 1.5)))
            sns.heatmap(
                pivot,
                ax=ax,
                cmap="RdYlBu_r",
                center=0,
                vmin=-0.3,
                vmax=0.6,
                linewidths=0.3,
                annot=False,
                cbar_kws={"label": "Moran's I"},
            )
            ax.set_ylabel(f"NMF programme (k={k})")
            ax.set_xlabel("Timepoint")
            ax.set_title(f"{model_name} — Spatial autocorrelation of NMF programmes (k={k})")
            ax.set_xticklabels(ax.get_xticklabels(), rotation=40, ha="right", fontsize=8)
            fig.tight_layout()
            save_fig(fig, out_dir / "figures" / f"06_moran_heatmap_{model_name}_k{k}.pdf")


# ─── Figure 8: Stacked area charts ───────────────────────────────────────────

def fig_stacked_area_domains(out_dir: Path, cfg: dict) -> None:
    """Stacked area chart of domain proportions — one per model.

    Reads the pre-computed proportion CSVs from script 03.  The x-axis is
    ordered by the biological timepoint sequence; within each timepoint the
    mean proportion across replicates is plotted as a stacked bar.  Individual
    replicate proportions are shown as small dots to make within-timepoint
    variance visible.
    """
    for model_name, model_cfg in cfg["models"].items():
        csv_path = out_dir / "tables" / f"03_domain_proportions_{model_name}.csv"
        if not csv_path.exists():
            log.warning("Domain proportion CSV not found: %s", csv_path)
            continue

        prop_df = pd.read_csv(csv_path)
        order = model_cfg["order"]
        prop_df["timepoint"] = pd.Categorical(
            prop_df["timepoint"], categories=order, ordered=True
        )
        prop_df = prop_df.sort_values("timepoint")

        domains = sorted(prop_df["domain"].unique().tolist())
        n_doms = len(domains)
        palette = sns.color_palette("tab20", n_doms)
        dom_colors = {d: palette[i] for i, d in enumerate(domains)}

        tps_present = [tp for tp in order if tp in prop_df["timepoint"].values]
        x = np.arange(len(tps_present))

        mean_df = (
            prop_df.groupby(["timepoint", "domain"], observed=True)["proportion"]
            .mean()
            .unstack("domain")
            .reindex(tps_present)
            .fillna(0)
        )

        fig, ax = plt.subplots(figsize=(max(6, len(tps_present) * 0.9 + 1.5), 4.5))
        bottom = np.zeros(len(tps_present))

        for dom in domains:
            if dom not in mean_df.columns:
                continue
            vals = mean_df[dom].values
            ax.bar(x, vals, bottom=bottom, color=dom_colors[dom],
                   label=f"Domain {dom}", width=0.75, edgecolor="none")
            # Replicate scatter
            for j, tp in enumerate(tps_present):
                rep_vals = prop_df[
                    (prop_df["timepoint"] == tp) & (prop_df["domain"] == dom)
                ]["proportion"].values
                if len(rep_vals) == 0:
                    continue
                ax.scatter(
                    np.full(len(rep_vals), j),
                    bottom[j] + rep_vals,
                    color="black", s=12, alpha=0.5, zorder=5, linewidths=0,
                )
            bottom += vals

        ax.set_xticks(x)
        ax.set_xticklabels(tps_present, rotation=40, ha="right", fontsize=8)
        ax.set_ylabel("Domain proportion")
        ax.set_ylim(0, 1.05)
        ax.set_title(f"{model_name} — Spatial domain proportions over disease time")
        ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8, frameon=False)
        fig.tight_layout()
        save_fig(fig, out_dir / "figures" / f"06_stacked_area_{model_name}.pdf")


# ─── Composite summary figure ─────────────────────────────────────────────────

def fig_summary_panel(out_dir: Path, cfg: dict) -> None:
    """One-page summary: UMAP + domain proportion stacks for both models.

    This figure is suitable as a single-page overview for presentations.
    It assembles:
      Left column: UMAP coloured by model
      Centre columns: Stacked area domain proportions (MOG / PLP)
      Right column: MOG vs PLP divergence curve
    """
    umap_path = out_dir / "anndata" / "05_nmf.h5ad"
    if not umap_path.exists():
        umap_path = out_dir / "anndata" / "04_temporal.h5ad"
    if not umap_path.exists():
        log.warning("No AnnData checkpoint found for summary panel. Skipping.")
        return

    adata = sc.read_h5ad(umap_path)
    umap = adata.obsm.get("X_umap")
    if umap is None:
        log.warning("No UMAP found. Skipping summary panel.")
        return

    fig = plt.figure(figsize=(18, 6))
    gs = gridspec.GridSpec(1, 4, figure=fig, wspace=0.4)

    # UMAP
    ax_umap = fig.add_subplot(gs[0])
    model_colors = {"MOG": "#d62728", "PLP": "#1f77b4"}
    for model_name, color in model_colors.items():
        mask = adata.obs["model"] == model_name
        ax_umap.scatter(
            umap[mask.values, 0], umap[mask.values, 1],
            c=color, s=0.5, alpha=0.3, label=model_name, rasterized=True,
        )
    ax_umap.set_title("Disease model")
    ax_umap.legend(markerscale=8, frameon=False, fontsize=8)
    ax_umap.axis("off")

    # Domain proportions for each model
    for col_idx, model_name in enumerate(["MOG", "PLP"], start=1):
        model_cfg = cfg["models"][model_name]
        csv_path = out_dir / "tables" / f"03_domain_proportions_{model_name}.csv"
        ax = fig.add_subplot(gs[col_idx])
        if not csv_path.exists():
            ax.text(0.5, 0.5, f"{model_name}\ndata missing",
                    ha="center", va="center", transform=ax.transAxes)
            continue
        prop_df = pd.read_csv(csv_path)
        order = model_cfg["order"]
        prop_df["timepoint"] = pd.Categorical(prop_df["timepoint"], categories=order, ordered=True)
        prop_df = prop_df.sort_values("timepoint")
        domains = sorted(prop_df["domain"].unique())
        palette = sns.color_palette("tab20", len(domains))
        tps_present = [tp for tp in order if tp in prop_df["timepoint"].values]
        mean_df = (
            prop_df.groupby(["timepoint", "domain"], observed=True)["proportion"]
            .mean().unstack("domain").reindex(tps_present).fillna(0)
        )
        x = np.arange(len(tps_present))
        bottom = np.zeros(len(tps_present))
        for i, dom in enumerate(domains):
            if dom not in mean_df.columns:
                continue
            ax.bar(x, mean_df[dom].values, bottom=bottom,
                   color=palette[i], width=0.8, label=f"D{dom}")
            bottom += mean_df[dom].values
        ax.set_xticks(x)
        ax.set_xticklabels(tps_present, rotation=55, ha="right", fontsize=7)
        ax.set_title(f"{model_name} domains")
        ax.set_ylabel("Proportion")
        ax.set_ylim(0, 1.05)

    # Divergence curve
    ax_div = fig.add_subplot(gs[3])
    cfa_dist_path = out_dir / "tables" / "04_distance_from_cfa.csv"
    if cfa_dist_path.exists():
        df = pd.read_csv(cfa_dist_path)
        for model_name, model_cfg in cfg["models"].items():
            sub = df[df["model"] == model_name].copy()
            sub["timepoint"] = pd.Categorical(
                sub["timepoint"], categories=model_cfg["order"], ordered=True
            )
            sub = sub.sort_values("timepoint")
            color = model_colors.get(model_name, "gray")
            ax_div.plot(
                range(len(sub)), sub["mean_dist_from_cfa"],
                color=color, marker="o", markersize=4, linewidth=1.5, label=model_name,
            )
        ax_div.set_title("Distance from CFA")
        ax_div.set_ylabel("L2 dist. (scVI)")
        ax_div.legend(frameon=False, fontsize=8)
        ax_div.set_xlabel("Timepoint index")
    else:
        ax_div.text(0.5, 0.5, "Divergence data\nnot available",
                    ha="center", va="center", transform=ax_div.transAxes)

    fig.suptitle("MOG/PLP spatiotemporal analysis — Summary", fontsize=12)
    save_fig(fig, out_dir / "figures" / "06_summary_panel.pdf")


# ─── main ─────────────────────────────────────────────────────────────────────

def main(config_path: str = "config.yaml") -> None:
    cfg = load_config(config_path)
    set_global_seed(cfg["seed"])

    out_dir = Path(cfg["data"]["output_dir"])
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)

    # Load final AnnData (use latest checkpoint available)
    for ckpt in ["05_nmf.h5ad", "04_temporal.h5ad", "03_domains.h5ad", "02_embedded.h5ad"]:
        adata_path = out_dir / "anndata" / ckpt
        if adata_path.exists():
            log.info("Loading AnnData from %s …", adata_path)
            adata = sc.read_h5ad(adata_path)
            break
    else:
        raise FileNotFoundError("No AnnData checkpoint found. Run earlier pipeline steps first.")

    log.info("Generating figures …")

    # 1. UMAP overview
    fig_umap_overview(adata, cfg, out_dir)

    # 2. UMAP per Leiden resolution
    fig_umap_per_resolution(adata, cfg, out_dir)

    # 3. Spatial domain maps
    fig_spatial_domain_maps(adata, cfg, out_dir)

    # 4. Centroid distance heatmaps
    fig_centroid_distance_heatmaps(out_dir, cfg)

    # 5. Pseudotime heatmaps
    fig_pseudotime_gene_heatmaps(out_dir, cfg)

    # 6. PLP peak vs remission
    fig_plp_peak_remission(out_dir)

    # 7. Cross-model divergence
    fig_cross_model_divergence(out_dir, cfg)

    # 8. NMF Moran's I heatmaps
    fig_nmf_moran_heatmaps(out_dir, cfg)

    # 9. Stacked area charts
    fig_stacked_area_domains(out_dir, cfg)

    # 10. Summary composite
    fig_summary_panel(out_dir, cfg)

    log.info("All figures saved to %s/figures/", out_dir)
    log.info("Done.")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Visualisation for MOG/PLP spatial pipeline.")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    args = parser.parse_args()
    main(args.config)
