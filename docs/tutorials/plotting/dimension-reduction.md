# Dimension Reduction

PCA, UMAP and PCA-based overlays. See the [plot gallery](index.md) for every plot at a glance.

---

## `plot_pca` { #pca-code }

[`plot_pca` API ↗](../../reference/plotting.md#src.scpviz.plotting.plot_pca) · [`plot_pca_protein_vectors` API ↗](../../reference/plotting.md#src.scpviz.plotting.plot_pca_protein_vectors)

[`plot_pca`](#pca-code) runs PCA (or reuses cached results) and renders a scatter. Supports categorical and continuous coloring, edge colors, marker shapes, hatch patterns, 3D projections, confidence ellipses, and tuple-key mapping.

```python
import matplotlib.pyplot as plt
from scpviz import plotting as scplt

fig, ax = plt.subplots(figsize=(4, 4))
pdata_norm.pca(on="protein")
scplt.plot_pca(ax, pdata_norm, classes=["cellline", "condition"], add_ellipses=True)
plt.show()
```

On single-cell data after `directlfq`:

```python
fig, ax = plt.subplots(figsize=(4, 4))
pdata_sc.pca(on="protein")
scplt.plot_pca(
    ax, pdata_sc,
    color=["region"],
    cmap={"Cortex": "#D19DCB", "SNpc": "#85BE9E"},
    add_ellipses=True,
)
plt.show()
```

![Plot PCA (single-cell)](../../assets/plots/plot_pca_sc.png)

### Abundance coloring (`colorbar_norm`, `nan_color`) { #abundance-coloring }

Pass a gene or protein name to `color=` for continuous face coloring; a colorbar is added automatically. Cells with zero, NaN, or negative abundances are drawn in `nan_color` (default `lightgrey`) beneath the colormap-mapped points.

`colorbar_norm` controls the scale on strictly positive abundances: `None` or `"linear"` uses auto limits; `"log10"` / `"log2"` apply log normalization with colorbar ticks at powers of 10 or 2; pass a `matplotlib.colors.Normalize` subclass (e.g. `LogNorm(vmin=, vmax=)`) for explicit limits. Override the colorbar title with `colorbar_label`.

=== "Linear scale"

    ```python
    fig, ax = plt.subplots(figsize=(4, 4))
    pdata_norm.pca(on="protein")
    scplt.plot_pca(
        ax, pdata_norm,
        color="GAPDH",
        cmap="plasma",
        nan_color="grey",
    )
    plt.show()
    ```

    <figure markdown="span">
    ![PCA colored by abundance (linear)](../../assets/plots/plot_pca_abundance_raw.png)
    </figure>

=== "Log10 scale"

    ```python
    fig, ax = plt.subplots(figsize=(4, 4))
    scplt.plot_pca(
        ax, pdata_norm,
        color="GAPDH",
        cmap="plasma",
        colorbar_norm="log10",
        nan_color="grey",
    )
    plt.show()
    ```

    <figure markdown="span">
    ![PCA colored by abundance (log10)](../../assets/plots/plot_pca_abundance_log10.png)
    </figure>

For sparse single-cell data, an explicit `LogNorm` can stabilize the colorbar (i.e. manually set limits of the colorbar):

```python
import matplotlib.colors as mcolors

scplt.plot_pca(
    ax, pdata_sc,
    color="GAPDH",
    cmap="plasma",
    colorbar_norm=mcolors.LogNorm(vmin=1, vmax=1e7),
    nan_color="black",
)
```

The same parameters apply to [`plot_umap`](#umap-code).

### Style channels: color, edge, marker, hatch { #style-channels }

Each visual channel pairs a data argument (which `.obs` key to encode) with a style argument (how to encode it). The same pairing applies to [`plot_umap`](#umap-code):

| Channel | Data argument | Style argument | Accepts |
|---|---|---|---|
| Face color | `color` | `cmap` | `.obs` key(s) or gene/protein (continuous); palette list/dict or colormap |
| Edge color | `edge_color` | `edge_cmap` | `.obs` key(s), categorical only; palette list/dict |
| Marker shape | `marker_shape` | `shape_cmap` | `.obs` key(s), categorical only; marker list/dict |
| Hatch | `hatch_pattern` | `hatch_cmap` | `.obs` key(s), categorical only; hatch list/dict |

For each style argument, `"default"` uses the built-in cycle, a list is assigned to the sorted class labels, and a dict is `{label: value}`. Channels can be combined freely.

**Hatching.** `hatch_pattern` marks each point with a small symbol for a second categorical variable on top of color (and survives grayscale printing). The symbol is drawn exactly at the center of the point, in the edge color (black when `edge_color` is not set), at about 70% of the marker size `s`. This is deliberately not matplotlib's hatch fill: matplotlib anchors a hatch pattern to the canvas rather than to each marker, so on small points the lines land off-center and differ from point to point. Symbols are matplotlib markers (`"x"`, `"+"`, `"|"`, `"_"`, `"."`, `"*"`, ...), plus `"/"` and `"\\"` for a single diagonal line; `""` means no symbol. The default `hatch_cmap` leaves the first level blank and then cycles `\`, `x`, `|`, `_`, `/`, `+`, `.`, `*`, alternating orientation so successive levels look as different as possible. The symbols get their own legend, and `shift_legend` stacks it with the others.

=== "Color + hatch"

    ```python
    fig, ax = plt.subplots(figsize=(4, 4))
    scplt.plot_pca(ax, pdata_norm, color="cellline", hatch_pattern="condition", s=30)
    scplt.shift_legend(ax, anchor_pos=(1.05, 1.0))
    plt.show()
    ```

    ![Plot PCA hatch](../../assets/plots/plot_pca_hatch.png)

=== "Color + marker + hatch"

    When `color` and `marker_shape` use the same key, their legends are merged into one (colored markers). Pass a dict to `hatch_cmap` to choose the patterns:

    ```python
    fig, ax = plt.subplots(figsize=(4, 4))
    scplt.plot_pca(
        ax, pdata_norm, color="cellline", marker_shape="cellline",
        hatch_pattern="condition", hatch_cmap={"kd": "+", "sc": "x"}, s=30,
    )
    scplt.shift_legend(ax, anchor_pos=(1.05, 1.0))
    plt.show()
    ```

    ![Plot PCA hatch with marker shape](../../assets/plots/plot_pca_hatch_marker.png)

### Tuple-key mapping { #tuple-key-mapping }

For studies with crossed metadata columns, `plot_pca` (and `plot_umap`) accept a `mapping` dict keyed by metadata combinations. Multi-column keys are tuples; a single column may use string keys. This assigns colors, edge colors, marker shapes (`"marker"`), and hatch patterns (`"hatch"`) without pre-encoding a combined column:

=== "Literal face + edge colors (bulk)"

    ```python
    mapping_keys = ["cellline", "condition"]
    mapping = {
        ("AS", "kd"): {"color": "#F4A261", "edge_color": "#C0392B"},
        ("AS", "sc"): {"color": "#F4A261", "edge_color": "#4A4A4A"},
        ("BE", "kd"): {"color": "#D0D0D0", "edge_color": "#C0392B"},
        ("BE", "sc"): {"color": "#D0D0D0", "edge_color": "#4A4A4A"},
    }

    fig, ax = plt.subplots(figsize=(4, 4))
    scplt.plot_pca(ax, pdata_norm, mapping_keys=mapping_keys, mapping=mapping, force=True)
    scplt.shift_legend(ax)
    plt.show()
    ```

    ![Plot PCA mapping](../../assets/plots/plot_pca_mapping.png)

=== "Abundance face + mapped edges (single-cell)"

    ```python
    mapping_keys = ["region"]
    mapping = {
        "Cortex": {"edge_color": "#D19DCB"},
        "SNpc": {"edge_color": "#85BE9E"},
    }

    fig, ax = plt.subplots(figsize=(4, 4))
    scplt.plot_pca(
        ax, pdata_sc, color="Gapdh", cmap="plasma",
        mapping_keys=mapping_keys, mapping=mapping, force=True,
    )
    scplt.shift_legend(ax, anchor_pos=(1.15, 1.0))
    plt.show()
    ```

    ![Plot PCA mapping abundance (single-cell)](../../assets/plots/plot_pca_mapping_abundance_sc.png)

=== "Hatch per combination (bulk)"

    The `"hatch"` symbol is drawn in the entry's `edge_color` (black if omitted); all combinations are listed in the hatch legend, including unhatched ones. Combining `hatch` entries with `hatch_pattern=` raises a `ValueError`.

    ```python
    mapping_keys = ["cellline", "condition"]
    mapping = {
        ("AS", "kd"): {"color": "#F4A261", "hatch": "/"},
        ("AS", "sc"): {"color": "#F4A261"},
        ("BE", "kd"): {"color": "#D0D0D0", "hatch": "/", "edge_color": "#C0392B"},
        ("BE", "sc"): {"color": "#D0D0D0"},
    }

    fig, ax = plt.subplots(figsize=(4, 4))
    scplt.plot_pca(ax, pdata_norm, mapping_keys=mapping_keys, mapping=mapping, s=30, force=True)
    scplt.shift_legend(ax, anchor_pos=(1.05, 1.0))
    plt.show()
    ```

    ![Plot PCA mapping hatch](../../assets/plots/plot_pca_mapping_hatch.png)

Combinations missing from `mapping` default to grey face with no edge. Pass `mapping_on_missing="raise"` to require all combinations to be present.

### Sequential overlay (3D PCA)

Reuse one embedding and layer subsets with `subset_mask` (order matters). Example for `HCT116` treatment/time overlays:

![Plot PCA sequential overlay (HCT116)](../../assets/plots/sc_treatment_hct116.png)

### PCA protein vectors { #pca-vectors }

[`plot_pca_protein_vectors`](#pca-code) overlays the top protein loadings as arrows:

```python
fig, ax = plt.subplots(figsize=(4, 4))
pdata_norm.pca(on="protein")
scplt.plot_pca_protein_vectors(ax, pdata_norm, n_vectors=10)
plt.show()
```

![Plot PCA protein vectors](../../assets/plots/plot_pca_protein_vectors.png)

### PCA-GSEA enrichment { #pca-gsea }

We can also perform GSEA on the protein loadings per PC and visualize them in pathway vectors, bubble or heatmap style.
[`plot_pca_gsea_pathway_vectors`](../../reference/plotting.md#src.scpviz.plotting.plot_pca_gsea_pathway_vectors), [`plot_pca_gsea_bubble`](../../reference/plotting.md#src.scpviz.plotting.plot_pca_gsea_bubble), and [`plot_pca_gsea_heatmap`](../../reference/plotting.md#src.scpviz.plotting.plot_pca_gsea_heatmap) overlay GSEA pathway results on PCA space — these functions automatically run `pdata.pca_gsea()` and plot using that data.

**Pathway vectors** — pathways as arrows in the PC1/PC2 plane:

```python
fig, ax = plt.subplots(figsize=(5, 5))
scplt.plot_pca_gsea_pathway_vectors(ax, pdata_norm, plot_pc=[1, 2], n_vectors=12)
plt.show()
```

![Plot PCA-GSEA pathway vectors](../../assets/plots/plot_pca_gsea_pathway_vectors.png)

**Bubble** — enrichment per PC:

![Plot PCA-GSEA bubble](../../assets/plots/plot_pca_gsea_bubble.png)

```python
fig, ax = plt.subplots(figsize=(6, 8))
scplt.plot_pca_gsea_bubble(ax, pdata_norm, pcs=[1, 2, 3], top_n=25)
plt.show()
```

Optional size controls: `size_scale` sets max bubble diameter as a fraction of cell pitch (default `0.85`); `size_fdr_cap` clips `-log10(FDR)` used for sizing (default `5.0`). Use `pc_pad` to widen/narrow gaps between PC columns (half-spacing; default `0.6`). `cbar_scale` multiplies NES colorbar height (`1` = default; `<1` shorter, `>1` taller); the size legend stays stacked under it.

```python
fig, ax = plt.subplots(figsize=(6, 8))
scplt.plot_pca_gsea_bubble(
    ax,
    pdata_norm,
    pcs=[1, 2, 3],
    top_n=25,
    size_scale=0.5,   # tighter bubbles
    size_fdr_cap=10,  # more extreme FDR contrast
    pc_pad=0.75,      # wider gaps between PC columns
    cbar_scale=1.5,   # taller NES colorbar
)
plt.show()
```

Colorbar height comparison (`cbar_scale` = 0.5 / 1 / 1.5):

![Plot PCA-GSEA bubble cbar_scale=0.5](../../assets/plots/plot_pca_gsea_bubble_cbar_scale_0.5.png)

![Plot PCA-GSEA bubble cbar_scale=1](../../assets/plots/plot_pca_gsea_bubble_cbar_scale_1.png)

![Plot PCA-GSEA bubble cbar_scale=1.5](../../assets/plots/plot_pca_gsea_bubble_cbar_scale_1.5.png)

**Heatmap** — the same enrichment results as a heatmap:

```python
fig, ax = plt.subplots(figsize=(6, 8))
scplt.plot_pca_gsea_heatmap(ax, pdata_norm, pcs=[1, 2, 3, 4], top_n=40)
plt.show()
```

![Plot PCA-GSEA heatmap](../../assets/plots/plot_pca_gsea_heatmap.png)

## `plot_pca_scree` { #scree-code }

[API reference ↗](../../reference/plotting.md#src.scpviz.plotting.plot_pca_scree)

```python
fig, ax = plt.subplots(figsize=(4, 3))
scplt.plot_pca_scree(ax, pdata_norm.prot.uns["pca"])
plt.show()
```

## `plot_umap` { #umap-code }

[API reference ↗](../../reference/plotting.md#src.scpviz.plotting.plot_umap)

[`plot_umap`](#umap-code) mirrors the `plot_pca` interface. Pass `force=True` on first call or after changing normalization.

```python
import matplotlib.pyplot as plt
from scpviz import plotting as scplt

fig, ax = plt.subplots(figsize=(4.5, 4))
pdata_sc.pca(on="protein")
scplt.plot_umap(
    ax, pdata_sc,
    color=["region"],
    cmap={"Cortex": "#D19DCB", "SNpc": "#85BE9E"},
    force=True,
    umap_params={"min_dist": 0.3, "n_neighbors": 30, "random_state": 42},
    s=10, alpha=0.85,
)
scplt.shift_legend(ax)
plt.show()
```

[`plot_umap`](#umap-code) accepts the same abundance-coloring options as PCA — see [Abundance coloring](#abundance-coloring). On single-cell data after `directlfq` (mouse gene ``Gapdh``):

```python
fig, ax = plt.subplots(figsize=(4.5, 4))
pdata_sc.pca(on="protein")
scplt.plot_umap(
    ax, pdata_sc,
    color="Gapdh",
    cmap="plasma",
    colorbar_norm="log10",
    nan_color="grey",
    force=True,
    umap_params={"min_dist": 0.3, "n_neighbors": 30, "random_state": 42},
    s=10, alpha=0.85,
)
plt.show()
```

<figure markdown="span">
![UMAP colored by abundance (log10)](../../assets/plots/plot_umap_abundance_log10.png)
</figure>

### Tuple-key mapping { #umap-mapping }

`plot_umap` accepts the same `mapping` / `mapping_keys` arguments as [`plot_pca`](#pca-code) (see [Tuple-key mapping](#tuple-key-mapping)):

=== "Literal face + edge colors"

    ```python
    mapping_keys = ["region"]
    mapping = {
        "Cortex": {"color": "#D19DCB", "edge_color": "black"},
        "SNpc": {"color": "#85BE9E", "edge_color": "black"},
    }

    fig, ax = plt.subplots(figsize=(4.5, 4))
    scplt.plot_umap(ax, pdata_sc, mapping_keys=mapping_keys, mapping=mapping, force=False)
    scplt.shift_legend(ax)
    plt.show()
    ```

    ![Plot UMAP mapping](../../assets/plots/plot_umap_mapping.png)

=== "Abundance face + mapped edges"

    ```python
    mapping = {
        "Cortex": {"edge_color": "#D19DCB"},
        "SNpc": {"edge_color": "#85BE9E"},
    }

    fig, ax = plt.subplots(figsize=(4.5, 4))
    scplt.plot_umap(
        ax, pdata_sc, color="Gapdh", cmap="plasma",
        mapping_keys=["region"], mapping=mapping, force=False,
    )
    scplt.shift_legend(ax, anchor_pos=(1.15, 1.0))
    plt.show()
    ```

    ![Plot UMAP mapping abundance](../../assets/plots/plot_umap_mapping_abundance.png)

### Hatching

`plot_umap` takes the same `hatch_pattern` / `hatch_cmap` arguments and `mapping` `"hatch"` entries as PCA — see [Style channels](#style-channels):

=== "Color + marker + hatch (bulk)"

    ```python
    fig, ax = plt.subplots(figsize=(4, 4))
    scplt.plot_umap(
        ax, pdata_norm, color="cellline", marker_shape="cellline",
        hatch_pattern="condition", s=30, umap_params={"n_neighbors": 5},
    )
    scplt.shift_legend(ax, anchor_pos=(1.05, 1.0))
    plt.show()
    ```

    ![Plot UMAP hatch](../../assets/plots/plot_umap_hatch.png)

=== "Mapping hatch (single-cell)"

    ```python
    mapping_keys = ["region"]
    mapping = {
        "Cortex": {"color": "#D19DCB", "hatch": "/"},
        "SNpc": {"color": "#85BE9E"},
    }

    fig, ax = plt.subplots(figsize=(4.5, 4))
    scplt.plot_umap(
        ax, pdata_sc, mapping_keys=mapping_keys, mapping=mapping, s=30,
        umap_params={"min_dist": 0.3, "n_neighbors": 30, "random_state": 42},
        force=True,
    )
    scplt.shift_legend(ax)
    plt.show()
    ```

    ![Plot UMAP mapping hatch](../../assets/plots/plot_umap_mapping_hatch.png)
