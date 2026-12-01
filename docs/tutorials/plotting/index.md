---
hide:
  - toc
---

# Plotting

Publication-ready plots with `scpviz`. Most plotting functions take a `matplotlib.axes.Axes` as the first argument, so they drop straight into multi-panel figures. Full parameter documentation is in the [API reference](../../reference/plotting.md).

## What do you want to do? { #launcher }

<div class="grid cards" markdown>

-   :material-clipboard-check-outline:{ .lg .middle } **Check QC**

    ---

    Protein counts per group and replicate CVs.

    [:octicons-arrow-right-24: QC and abundance](qc-abundance.md#plot-summary)

-   :material-volcano-outline:{ .lg .middle } **Compare two groups**

    ---

    Volcano plot from a differential-expression test.

    [:octicons-arrow-right-24: Volcano plots](volcano.md#volcano-code)

-   :material-map-marker-star-outline:{ .lg .middle } **Highlight proteins**

    ---

    Mark and label chosen proteins on a volcano.

    [:octicons-arrow-right-24: Marking proteins](volcano.md#volcano-mark)

-   :material-chart-box-outline:{ .lg .middle } **Look at specific proteins**

    ---

    Per-protein boxes, bars or violins, with significance brackets.

    [:octicons-arrow-right-24: Boxgrid](qc-abundance.md#boxgrid-code)

-   :material-scatter-plot-outline:{ .lg .middle } **See how samples group**

    ---

    PCA and UMAP with color, marker and hatch styling.

    [:octicons-arrow-right-24: Dimension reduction](dimension-reduction.md#pca-code)

-   :material-view-grid-outline:{ .lg .middle } **Cluster and compare**

    ---

    Correlation matrices and clustered or grouped heatmaps.

    [:octicons-arrow-right-24: Heatmaps](heatmaps.md)

</div>

## Quick recipes { #recipes }

The setup used throughout: `pdata` is your pAnnData object and `pdata_norm` its normalized version.

```python
import matplotlib.pyplot as plt
from scpviz import plotting as scplt
```

=== "Check QC"

    <div class="grid" markdown>

    ```python
    fig, ax = plt.subplots(figsize=(5, 3))
    scplt.plot_summary(ax, pdata, classes=["cellline", "condition"])   # protein counts

    fig, ax = plt.subplots(figsize=(3, 3))
    scplt.plot_cv(ax, pdata, classes=["cellline", "condition"])        # CV per group
    ```

    ![Plot summary](../../assets/plots/plot_summary.png){ width="260" }
    ![Plot cv](../../assets/plots/plot_cv.png){ width="180" }

    </div>

    Also useful: [`plot_abundance_housekeeping`](qc-abundance.md#housekeeping-code) (normalization check), [`plot_pairwise_correlation`](heatmaps.md#pairwise-code) (replicate agreement), [`plot_pca`](dimension-reduction.md#pca-code) (outliers, batch effects).

=== "Compare groups"

    <div class="grid" markdown>

    ```python
    values = [
        {"cellline": "BE", "condition": "kd"},
        {"cellline": "BE", "condition": "sc"},
    ]

    fig, ax = plt.subplots(figsize=(4, 4))
    ax, volcano_df = scplt.plot_volcano(
        ax, pdata_norm, values=values, return_df=True
    )
    ```

    ![Plot volcano](../../assets/plots/plot_volcano.png){ width="280" }

    </div>

    `plot_volcano` runs the DE test and labels the top hits. More options: [Volcano plots](volcano.md#volcano-code).

=== "Highlight proteins"

    <div class="grid" markdown>

    ```python
    ax, volcano_df = scplt.plot_volcano(
        ax, pdata_norm, values=values, return_df=True, no_marks=True
    )
    scplt.mark_volcano(
        ax, volcano_df, label=["GAPDH", "TUBB", "ACTB"],
        label_color="crimson", category="housekeeping",
    )
    ```

    ![Mark volcano](../../assets/plots/mark_volcano.png){ width="280" }

    </div>

    Color by direction instead with [`mark_volcano_by_significance`](volcano.md#volcano-mark); de-overlap labels from several calls with `adjust_and_outline_texts`.

=== "Specific proteins"

    <div class="grid" markdown>

    ```python
    fig, axes = pdata.plot_abundance_boxgrid(
        namelist=["GAPDH", "TUBB", "ACTB"],
        classes=["cellline", "condition"],
        plot_type="box",       # or "bar", "line", "violin"
    )
    ```

    ![Plot abundance boxgrid](../../assets/plots/plot_abundance_boxgrid.png){ width="380" }

    </div>

    Add significance brackets with `sig_pairs`: see [boxgrid significance](qc-abundance.md#boxgrid-significance).

=== "Sample structure"

    <div class="grid" markdown>

    ```python
    pdata_norm.pca(on="protein")
    fig, ax = plt.subplots(figsize=(4, 4))
    scplt.plot_pca(
        ax, pdata_norm,
        classes=["cellline", "condition"],
        add_ellipses=True,
    )
    ```

    ![Plot PCA](../../assets/plots/plot_pca.png){ width="280" }

    </div>

    For single-cell data use [`plot_umap`](dimension-reduction.md#umap-code); for protein-level patterns use the [heatmaps](heatmaps.md).

## Plot gallery { #gallery }

Every plot at a glance. Click a thumbnail to jump to its code.

=== "QC and Abundance"

    [Open the QC and Abundance page →](qc-abundance.md)

    <div class="grid cards gallery" markdown>

    -   **[`plot_summary`](qc-abundance.md#plot-summary)**

        [![plot_summary](../../assets/plots/plot_summary.png)](qc-abundance.md#plot-summary)

        Sample-level metadata counts.

    -   **[`plot_cv`](qc-abundance.md#plot-cv)**

        [![plot_cv](../../assets/plots/plot_cv.png)](qc-abundance.md#plot-cv)

        CV distributions per group.

    -   **[`plot_abundance`](qc-abundance.md#abundance-code)**

        [![plot_abundance](../../assets/plots/plot_abundance.png)](qc-abundance.md#abundance-code)

        Violin/bar plots for named proteins.

    -   **[`plot_abundance_boxgrid`](qc-abundance.md#boxgrid-code)**

        [![plot_abundance_boxgrid](../../assets/plots/plot_abundance_boxgrid.png)](qc-abundance.md#boxgrid-code)

        Per-protein panels: box, bar, line, violin; significance brackets.

    -   **[`plot_abundance_housekeeping`](qc-abundance.md#housekeeping-code)**

        [![plot_abundance_housekeeping](../../assets/plots/plot_abundance_housekeeping.png)](qc-abundance.md#housekeeping-code)

        Housekeeping gene normalization check.

    -   **[`plot_rankquant / mark_rankquant`](qc-abundance.md#rankquant-code)**

        [![plot_rankquant / mark_rankquant](../../assets/plots/plot_rankquant.png)](qc-abundance.md#rankquant-code)

        Proteome-wide rank abundance; mark proteins.

    -   **[`plot_raincloud / mark_raincloud`](qc-abundance.md#raincloud-code)**

        [![plot_raincloud / mark_raincloud](../../assets/plots/plot_raincloud.png)](qc-abundance.md#raincloud-code)

        Violin + box + strip distributions.

    </div>

=== "Dimension Reduction"

    [Open the Dimension Reduction page →](dimension-reduction.md)

    <div class="grid cards gallery" markdown>

    -   **[`plot_pca`](dimension-reduction.md#pca-code)**

        [![plot_pca](../../assets/plots/plot_pca.png)](dimension-reduction.md#pca-code)

        PCA scatter: color, edge, marker, hatch, 3D, ellipses.

    -   **[`plot_umap`](dimension-reduction.md#umap-code)**

        [![plot_umap](../../assets/plots/plot_umap.png)](dimension-reduction.md#umap-code)

        UMAP with the same style channels as PCA.

    -   **[`plot_pca_scree`](dimension-reduction.md#scree-code)**

        [![plot_pca_scree](../../assets/plots/plot_pca_scree.png)](dimension-reduction.md#scree-code)

        Variance explained per PC.

    -   **[`plot_pca_protein_vectors`](dimension-reduction.md#pca-vectors)**

        [![plot_pca_protein_vectors](../../assets/plots/plot_pca_protein_vectors.png)](dimension-reduction.md#pca-vectors)

        Top protein loadings as arrows.

    -   **[`plot_pca_gsea_pathway_vectors`](dimension-reduction.md#pca-gsea)**

        [![plot_pca_gsea_pathway_vectors](../../assets/plots/plot_pca_gsea_pathway_vectors.png)](dimension-reduction.md#pca-gsea)

        GSEA pathways as arrows in PCA space.

    -   **[`plot_pca_gsea_bubble`](dimension-reduction.md#pca-gsea)**

        [![plot_pca_gsea_bubble](../../assets/plots/plot_pca_gsea_bubble.png)](dimension-reduction.md#pca-gsea)

        Pathway enrichment per PC (bubble).

    -   **[`plot_pca_gsea_heatmap`](dimension-reduction.md#pca-gsea)**

        [![plot_pca_gsea_heatmap](../../assets/plots/plot_pca_gsea_heatmap.png)](dimension-reduction.md#pca-gsea)

        Pathway enrichment per PC (heatmap).

    </div>

=== "Correlation and Heatmaps"

    [Open the Correlation and Heatmaps page →](heatmaps.md)

    <div class="grid cards gallery" markdown>

    -   **[`plot_pairwise_correlation`](heatmaps.md#pairwise-code)**

        [![plot_pairwise_correlation](../../assets/plots/plot_pairwise_correlation.png)](heatmaps.md#pairwise-code)

        Sample × sample correlation heatmap.

    -   **[`plot_grouped_heatmap`](heatmaps.md#grouped-heatmap-code)**

        [![plot_grouped_heatmap](../../assets/plots/plot_grouped_heatmap.png)](heatmaps.md#grouped-heatmap-code)

        Curated protein-group blocks × samples.

    -   **[`plot_clustered_heatmap`](heatmaps.md#clustered-heatmap-code)**

        [![plot_clustered_heatmap](../../assets/plots/plot_clustered_heatmap.png)](heatmaps.md#clustered-heatmap-code)

        Clustered proteins × samples; DE hits via `stats_key`.

    -   **[`plot_clustermap`](heatmaps.md#clustermap-code)**

        [![plot_clustermap](../../assets/plots/plot_clustermap.png)](heatmaps.md#clustermap-code)

        Row + column dendrograms overview.

    </div>

=== "Volcano Plots"

    [Open the Volcano Plots page →](volcano.md)

    <div class="grid cards gallery" markdown>

    -   **[`plot_volcano`](volcano.md#volcano-code)**

        [![plot_volcano](../../assets/plots/plot_volcano.png)](volcano.md#volcano-code)

        Volcano plot from a pAnnData comparison.

    -   **[`mark_volcano_by_significance`](volcano.md#volcano-mark)**

        [![mark_volcano_by_significance](../../assets/plots/mark_volcano_by_significance.png)](volcano.md#volcano-mark)

        Highlights colored by DE direction.

    -   **[`mark_volcano`](volcano.md#volcano-mark)**

        [![mark_volcano](../../assets/plots/mark_volcano.png)](volcano.md#volcano-mark)

        Highlight a fixed list; optional legend.

    -   **[`adjust_and_outline_texts`](volcano.md#volcano-mark)**

        [![adjust_and_outline_texts](../../assets/plots/volcano_adjust_and_outline_texts.png)](volcano.md#volcano-mark)

        De-overlap labels after marking.

    -   **[`add_volcano_legend`](volcano.md#volcano-mark)**

        [![add_volcano_legend](../../assets/plots/add_volcano_legend.png)](volcano.md#volcano-mark)

        Up/down/not-significant legend handles.

    </div>

=== "Sets and Utilities"

    [Open the Sets and Utilities page →](sets.md)

    <div class="grid cards gallery" markdown>

    -   **[`plot_venn`](sets.md#venn-code)**

        [![plot_venn](../../assets/plots/plot_venn.png)](sets.md#venn-code)

        Venn diagram for 2–3 sets.

    -   **[`plot_upset`](sets.md#upset-code)**

        [![plot_upset](../../assets/plots/plot_upset.png)](sets.md#upset-code)

        UpSet plot for any number of sets.

    -   **[`plot_upset (styled)`](sets.md#upset-code)**

        [![plot_upset (styled)](../../assets/plots/plot_upset_styled.png)](sets.md#upset-code)

        Highlight intersections with `style_subsets`.

    -   **[`plot_significance`](sets.md#utilities)**

        [![plot_significance](../../assets/plots/plot_significance.png)](sets.md#utilities)

        Significance bracket on any axis.

    </div>
