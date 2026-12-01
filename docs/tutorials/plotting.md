# Tutorial 4: Plotting

Generate publication-ready plots with `scpviz`. Most plotting functions accept a `matplotlib.axes.Axes` as the first argument for flexible integration into multi-panel figures:

```python
import matplotlib.pyplot as plt
from scpviz import plotting as scplt

fig, ax = plt.subplots(figsize=(4, 4))
scplt.plot_pca(ax, pdata, classes=["cellline", "condition"])
plt.show()
```

The sections below are organized by plot type. Full parameter documentation is in the [API reference](../reference/plotting.md).

---

## Summary and QC

<div class="grid cards" markdown>

-   **[`plot_summary`](#plot-summary)**

    ---

    ![Plot summary](../assets/plots/plot_summary.png)

    Bar chart of sample-level metadata counts.

-   **[`plot_cv`](#plot-cv)**

    ---

    ![Plot cv](../assets/plots/plot_cv.png)

    Coefficient of variation distributions per group.

</div>

### `plot_summary` { #plot-summary }

[API reference ↗](../reference/plotting.md#src.scpviz.plotting.plot_summary)

```python
import matplotlib.pyplot as plt
from scpviz import plotting as scplt

fig, ax = plt.subplots(figsize=(5, 3))
scplt.plot_summary(ax, pdata, classes=["cellline", "condition"])
plt.show()
```

### `plot_cv` { #plot-cv }

[API reference ↗](../reference/plotting.md#src.scpviz.plotting.plot_cv)

Basic CV violins grouped by cell line and condition:

```python
import matplotlib.pyplot as plt
from scpviz import plotting as scplt

fig, ax = plt.subplots(figsize=(3, 3))
scplt.plot_cv(ax, pdata, classes=["cellline", "condition"])
plt.show()
```

![Plot cv](../assets/plots/plot_cv.png)

Sample counts below each violin and median CV above the plot:

```python
fig, ax = plt.subplots(figsize=(3, 3))
scplt.plot_cv(
    ax, pdata, classes=["cellline", "condition"],
    show_n=True,
    annotate="median",
    annotate_kwargs={"fontsize": 7},
)
plt.show()
```

![Plot cv annotate](../assets/plots/plot_cv_annotate.png)

Custom per-group labels:

```python
fig, ax = plt.subplots(figsize=(3, 3))
scplt.plot_cv(
    ax, pdata, classes=["cellline", "condition"],
    annotate={"AS_kd": "replicate set A"},
)
plt.show()
```

![Plot cv custom annotate](../assets/plots/plot_cv_custom_annotate.png)

Export the underlying table (`CV` ratio and `CV_pct` percent columns):

```python
cv_df = scplt.plot_cv(None, pdata, classes=["cellline", "condition"], return_df=True)
```

---

## Abundance

### Overview { #abundance-overview }

<div class="grid cards" markdown>

-   **[`plot_abundance`](#abundance-code)**

    ---

    ![Plot abundance](../assets/plots/plot_abundance.png)

    Violin/bar plots for named proteins.

-   **[`plot_abundance_housekeeping`](#housekeeping-code)**

    ---

    ![Plot abundance housekeeping](../assets/plots/plot_abundance_housekeeping.png)

    Built-in housekeeping gene panel.

-   **[`plot_rankquant`](#rankquant-code)**

    ---

    ![Plot rankquant](../assets/plots/plot_rankquant.png)

    Proteome-wide rank abundance scatter.

-   **[`plot_raincloud`](#raincloud-code)**

    ---

    ![Plot raincloud](../assets/plots/plot_raincloud.png)

    Violin + box + strip combined distribution.

</div>

#### `plot_abundance_boxgrid` — plot type gallery { #abundance-boxgrid }

[`plot_abundance_boxgrid`](../reference/plotting.md#src.scpviz.plotting.plot_abundance_boxgrid) produces per-protein panels with consistent axes. Four `plot_type` options:

<div class="grid cards" markdown>

-   **box** — [↓ code](#boxgrid-box)

    ![Plot abundance boxgrid box](../assets/plots/plot_abundance_boxgrid.png)

-   **bar** — [↓ code](#boxgrid-bar)

    ![Plot abundance boxgrid bar](../assets/plots/plot_abundance_boxgrid_bar.png)

-   **line** — [↓ code](#boxgrid-line)

    ![Plot abundance boxgrid line](../assets/plots/plot_abundance_boxgrid_line.png)

-   **violin** — [↓ code](#boxgrid-violin)

    ![Plot abundance boxgrid violin](../assets/plots/plot_abundance_boxgrid_violin.png)

</div>

### `plot_abundance` { #abundance-code }

[API reference ↗](../reference/plotting.md#src.scpviz.plotting.plot_abundance)

```python
import matplotlib.pyplot as plt
from scpviz import plotting as scplt

fig, ax = plt.subplots(figsize=(4, 4))
scplt.plot_abundance(ax, pdata, namelist=["GAPDH", "TUBB", "ACTB"], classes=["cellline", "condition"])
plt.show()
```

### `plot_abundance_boxgrid` { #boxgrid-code }

[API reference ↗](../reference/plotting.md#src.scpviz.plotting.plot_abundance_boxgrid)

Called as a method on `pdata`; returns `(fig, axes)`.

#### Box { #boxgrid-box }

```python
fig, axes = pdata.plot_abundance_boxgrid(
    namelist=["GAPDH", "TUBB", "ACTB"],
    classes=["cellline", "condition"],
    plot_type="box",
    figsize=(2, 2.5),
)
plt.show()
```

#### Bar { #boxgrid-bar }

```python
fig, axes = pdata.plot_abundance_boxgrid(
    namelist=["GAPDH", "TUBB", "ACTB"],
    classes=["cellline", "condition"],
    plot_type="bar",
    bar_error="sd",
    figsize=(2, 2.5),
)
plt.show()
```

#### Line { #boxgrid-line }

```python
fig, axes = pdata.plot_abundance_boxgrid(
    namelist=["GAPDH", "TUBB", "ACTB"],
    classes=["cellline", "condition"],
    plot_type="line",
    show_n=True,
    figsize=(2, 2.5),
)
plt.show()
```

#### Violin { #boxgrid-violin }

```python
fig, axes = pdata.plot_abundance_boxgrid(
    namelist=["GAPDH", "TUBB", "ACTB"],
    classes=["cellline", "condition"],
    plot_type="violin",
    figsize=(2, 2.5),
)
plt.show()
```

#### Significance brackets { #boxgrid-significance }

Pass `sig_pairs` to run pairwise tests and draw significance bars (same group-spec format as `plot_volcano` / `de()`). Use `return_df=True` to also receive the abundance table and a `stats_df` of p-values.

**Per cell line** — compare sc vs kd within BE and within AS:

```python
fig, axes, df, stats = pdata.plot_abundance_boxgrid(
    namelist=["GAPDH", "TUBB", "ACTB"],
    classes=["cellline", "condition"],
    sig_pairs=[
        ({"cellline": "BE", "condition": "sc"}, {"cellline": "BE", "condition": "kd"}),
        ({"cellline": "AS", "condition": "sc"}, {"cellline": "AS", "condition": "kd"}),
    ],
    sig_kwargs={"fontsize": 8},
    return_df=True,
)
plt.show()
```

<figure markdown="span">
![Boxgrid significance — per cell line](../assets/plots/plot_abundance_boxgrid_significance.png)
</figure>

**Shared group across pairs** — the same group can appear in multiple comparisons (brackets stack vertically):

```python
fig, axes = pdata.plot_abundance_boxgrid(
    namelist=["GAPDH", "TUBB", "ACTB"],
    classes=["cellline", "condition"],
    sig_pairs=[
        ({"cellline": "BE", "condition": "sc"}, {"cellline": "BE", "condition": "kd"}),
        ({"cellline": "BE", "condition": "kd"}, {"cellline": "AS", "condition": "kd"}),
    ],
    sig_kwargs={"fontsize": 8},
)
plt.show()
```

<figure markdown="span">
![Boxgrid significance — shared group in multiple pairs](../assets/plots/plot_abundance_boxgrid_significance_multi.png)
</figure>

**Two groups only** — when a single `classes` column has exactly two levels, use `sig_pairs=True`:

```python
fig, axes = pdata.plot_abundance_boxgrid(
    namelist=["GAPDH"],
    classes="treatment",
    sig_pairs=True,
)
plt.show()
```

`sig_kwargs` defaults include `sig_test` (`"ttest"`, `"mannwhitneyu"`, or `"wilcoxon"`) and `sig_equal_var`; remaining keys are passed to `plot_significance`. Groups with no detectable abundance are labeled ND and skipped for testing. See the API reference for [`plot_abundance_boxgrid`](../reference/plotting.md#src.scpviz.plotting.plot_abundance_boxgrid) and [`annotate_abundance_boxgrid_significance`](../reference/plotting.md#src.scpviz.plotting.annotate_abundance_boxgrid_significance).

### `plot_abundance_housekeeping` { #housekeeping-code }

[API reference ↗](../reference/plotting.md#src.scpviz.plotting.plot_abundance_housekeeping)

A quick normalization sanity check using the built-in housekeeping gene list.

```python
fig, ax = plt.subplots(figsize=(5, 4))
scplt.plot_abundance_housekeeping(ax, pdata, classes=["cellline", "condition"])
plt.show()
```

### `plot_rankquant` and `mark_rankquant` { #rankquant-code }

[`plot_rankquant` API ↗](../reference/plotting.md#src.scpviz.plotting.plot_rankquant) · [`mark_rankquant` API ↗](../reference/plotting.md#src.scpviz.plotting.mark_rankquant)

[`plot_rankquant`](#rankquant-code) ranks each protein by mean abundance and shows per-group scatter clouds — useful for comparing proteome coverage and dynamic range across conditions.

```python
import matplotlib.pyplot as plt
from scpviz import plotting as scplt

fig, ax = plt.subplots(figsize=(4, 4))
scplt.plot_rankquant(ax, pdata, classes=["cellline", "condition"])
plt.show()
```

Works the same on single-cell protein data after `directlfq` (use whichever `.obs` column you use for UMAP, e.g. `region`):

```python
fig, ax = plt.subplots(figsize=(4, 4))
scplt.plot_rankquant(ax, pdata_sc, classes=["region"])
plt.show()
```

![Plot rankquant (single-cell)](../assets/plots/plot_rankquant_sc.png)

[`mark_rankquant`](../reference/plotting.md#src.scpviz.plotting.mark_rankquant) overlays specific proteins on top of a `plot_rankquant` axis. `mark_df` requires an `accession` column and optionally `gene_primary` (used when `label_type="gene"`).

**Choose which classes to mark with `class_values`.** Each protein sits at a different rank in every group, so a protein is marked (and labelled) once per entry in `class_values`. The entries are the group names shown in the `plot_rankquant` legend (the `classes` columns joined by `_`, e.g. `"AS_kd"`). Pass only the groups you care about; marking all of them repeats every label:

```python
import pandas as pd
from scpviz import utils as scu

classes_2 = ["cellline", "condition"]
class_list = scu.get_classlist(pdata.prot, classes_2)   # e.g. ["AS_kd", "AS_sc", "BE_kd", "BE_sc"]

acc = list(pdata.prot.var_names[:3])
mark_df = pd.DataFrame({"accession": acc})
if "Genes" in pdata.prot.var.columns:
    mark_df["gene_primary"] = pdata.prot.var.loc[acc, "Genes"].astype(str).values

fig, ax = plt.subplots(figsize=(4, 4))
scplt.plot_rankquant(ax, pdata, classes=classes_2)
scplt.mark_rankquant(
    ax, pdata, mark_df=mark_df,
    class_values=["AS_kd"],                 # only mark on this group
    color="crimson", arrow_color="gray",
    text_style="box",                       # boxed labels; "outline" = colored text + white outline
    fontsize=7, label_type="gene",
    category="housekeeping",                # adds an entry to a separate "marks" legend
)
plt.show()
```

![Mark rankquant (boxed labels)](../assets/plots/mark_rankquant_styled.png)

Labels are moved apart automatically (`adjust_text`) and joined to their points by thin lines. Useful options:

| Option | What it does |
|---|---|
| `text_style` | `"outline"` (default): colored text with a white outline. `"box"`: rounded white box with a colored edge. |
| `text_color`, `fontsize`, `arrow_color` | Label color (defaults to `color`), size, and connector-line color. |
| `category`, `legend_loc` | Name for the legend entry and its location (default `"lower left"`, separate from the rankquant legend). |
| `adjust_labels`, `adjust_text_kwargs` | Turn the automatic spreading off, or pass options such as `{"expand": (1.5, 1.5)}` to `adjust_text`. |

**Marking several groups.** Call `mark_rankquant` once per group with `return_texts=True`, collect the labels, and run one adjustment at the end so labels from different groups also avoid each other. Each `category` becomes one entry in a single marks legend:

```python
texts = []
for group_df, group_color, cat in [
    (mark_df_a, "crimson", "housekeeping"),
    (mark_df_b, "navy", "top abundant"),
]:
    ax, t = scplt.mark_rankquant(
        ax, pdata, mark_df=group_df, class_values=["AS_kd"],
        color=group_color, label_type="gene", category=cat,
        text_style="outline", return_texts=True,
    )
    texts.extend(t)

scplt.adjust_and_outline_texts(
    texts, arrowprops=dict(arrowstyle="-", color="gray", lw=0.8)
)
plt.show()
```

![Mark rankquant (several groups)](../assets/plots/mark_rankquant_groups.png)

[`adjust_and_outline_texts`](../reference/plotting.md#src.scpviz.plotting.adjust_and_outline_texts) works the same way for [`mark_volcano`](#volcano-mark).

You can also build `mark_df` from a set-intersection query — see [Set operations](#upset-code).

### `plot_raincloud` and `mark_raincloud` { #raincloud-code }

[`plot_raincloud` API ↗](../reference/plotting.md#src.scpviz.plotting.plot_raincloud) · [`mark_raincloud` API ↗](../reference/plotting.md#src.scpviz.plotting.mark_raincloud)

[`plot_raincloud`](#raincloud-code) combines violin, box, and strip in one panel. Pass one color per combined class (the default `color=['blue']` is too short when `classes` has more than one column):

```python
import matplotlib.cm as cm
from scpviz import utils as scu

classes_2 = ["cellline", "condition"]
rain_colors = [cm.tab10(i % 10) for i in range(len(scu.get_classlist(pdata.prot, classes_2)))]

fig, ax = plt.subplots(figsize=(5, 4))
scplt.plot_raincloud(ax, pdata, classes=classes_2, color=rain_colors)
plt.show()
```

Single-cell version (same pattern; align `classes` with your UMAP coloring):

```python
classes_sc = ["region"]
rain_colors = [cm.tab10(i % 10) for i in range(len(scu.get_classlist(pdata_sc.prot, classes_sc)))]

fig, ax = plt.subplots(figsize=(5, 4))
scplt.plot_raincloud(ax, pdata_sc, classes=classes_sc, color=rain_colors)
plt.show()
```

![Plot raincloud (single-cell)](../assets/plots/plot_raincloud_sc.png)

[`mark_raincloud`](#raincloud-code) accepts the same `mark_df` format as `mark_rankquant`:

![Mark raincloud](../assets/plots/mark_raincloud.png)

---

## Dimension reduction

### Overview { #dimreduc-overview }

<div class="grid cards" markdown>

-   **[`plot_pca`](#pca-code)**

    ---

    ![Plot PCA](../assets/plots/plot_pca.png)

    PCA scatter with optional ellipses.

-   **[`plot_umap`](#umap-code)**

    ---

    ![Plot UMAP](../assets/plots/plot_umap.png)

    UMAP projection for single-cell data.

-   **[`plot_pca_scree`](#scree-code)**

    ---

    ![Plot PCA scree](../assets/plots/plot_pca_scree.png)

    Variance explained per PC.

-   **[`plot_pca_protein_vectors`](#pca-code)**

    ---

    ![Plot PCA protein vectors](../assets/plots/plot_pca_protein_vectors.png)

    Top protein loadings overlaid on PCA.

</div>

### `plot_pca` { #pca-code }

[`plot_pca` API ↗](../reference/plotting.md#src.scpviz.plotting.plot_pca) · [`plot_pca_protein_vectors` API ↗](../reference/plotting.md#src.scpviz.plotting.plot_pca_protein_vectors)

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

![Plot PCA (single-cell)](../assets/plots/plot_pca_sc.png)

#### Abundance coloring (`colorbar_norm`, `nan_color`) { #abundance-coloring }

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
    ![PCA colored by abundance (linear)](../assets/plots/plot_pca_abundance_raw.png)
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
    ![PCA colored by abundance (log10)](../assets/plots/plot_pca_abundance_log10.png)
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

#### Style channels: color, edge, marker, hatch { #style-channels }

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

    ![Plot PCA hatch](../assets/plots/plot_pca_hatch.png)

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

    ![Plot PCA hatch with marker shape](../assets/plots/plot_pca_hatch_marker.png)

#### Tuple-key mapping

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

    ![Plot PCA mapping](../assets/plots/plot_pca_mapping.png)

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

    ![Plot PCA mapping abundance (single-cell)](../assets/plots/plot_pca_mapping_abundance_sc.png)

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

    ![Plot PCA mapping hatch](../assets/plots/plot_pca_mapping_hatch.png)

Combinations missing from `mapping` default to grey face with no edge. Pass `mapping_on_missing="raise"` to require all combinations to be present.

#### Sequential overlay (3D PCA)

Reuse one embedding and layer subsets with `subset_mask` (order matters). Example for `HCT116` treatment/time overlays:

![Plot PCA sequential overlay (HCT116)](../assets/plots/sc_treatment_hct116.png)

#### PCA Protein Vectors

[`plot_pca_protein_vectors`](#pca-code) overlays the top protein loadings as arrows:

```python
fig, ax = plt.subplots(figsize=(4, 4))
pdata_norm.pca(on="protein")
scplt.plot_pca_protein_vectors(ax, pdata_norm, n_vectors=10)
plt.show()
```

#### PCA-GSEA enrichment

We can also perform GSEA on the protein loadings per PC and visualize them in pathway vectors, bubble or heatmap style.
[`plot_pca_gsea_pathway_vectors`](../reference/plotting.md#src.scpviz.plotting.plot_pca_gsea_pathway_vectors), [`plot_pca_gsea_bubble`](../reference/plotting.md#src.scpviz.plotting.plot_pca_gsea_bubble), and [`plot_pca_gsea_heatmap`](../reference/plotting.md#src.scpviz.plotting.plot_pca_gsea_heatmap) overlay GSEA pathway results on PCA space — these functions automatically run `pdata.pca_gsea()` and plot using that data.

![Plot PCA-GSEA pathway vectors](../assets/plots/plot_pca_gsea_pathway_vectors.png)

![Plot PCA-GSEA bubble](../assets/plots/plot_pca_gsea_bubble.png)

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

![Plot PCA-GSEA bubble cbar_scale=0.5](../assets/plots/plot_pca_gsea_bubble_cbar_scale_0.5.png)

![Plot PCA-GSEA bubble cbar_scale=1](../assets/plots/plot_pca_gsea_bubble_cbar_scale_1.png)

![Plot PCA-GSEA bubble cbar_scale=1.5](../assets/plots/plot_pca_gsea_bubble_cbar_scale_1.5.png)

We can also plot similarly using a heatmap.

![Plot PCA-GSEA heatmap](../assets/plots/plot_pca_gsea_heatmap.png)

### `plot_pca_scree` { #scree-code }

[API reference ↗](../reference/plotting.md#src.scpviz.plotting.plot_pca_scree)

```python
fig, ax = plt.subplots(figsize=(4, 3))
scplt.plot_pca_scree(ax, pdata_norm.prot.uns["pca"])
plt.show()
```

### `plot_umap` { #umap-code }

[API reference ↗](../reference/plotting.md#src.scpviz.plotting.plot_umap)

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
![UMAP colored by abundance (log10)](../assets/plots/plot_umap_abundance_log10.png)
</figure>

#### Hatching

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

    ![Plot UMAP hatch](../assets/plots/plot_umap_hatch.png)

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

    ![Plot UMAP mapping hatch](../assets/plots/plot_umap_mapping_hatch.png)

---

## Correlation and clustering

### Overview { #corr-overview }

<div class="grid cards" markdown>

-   **[`plot_pairwise_correlation`](#pairwise-code)**

    ---

    ![Plot pairwise correlation](../assets/plots/plot_pairwise_correlation.png)

    Sample × sample Pearson/Spearman heatmap.

-   **[`plot_grouped_heatmap`](#grouped-heatmap-code)**

    ---

    ![Plot grouped heatmap](../assets/plots/plot_grouped_heatmap.png)

    Curated protein-group blocks × samples with header strips.

-   **[`plot_clustered_heatmap`](#clustered-heatmap-code)**

    ---

    ![Plot clustered heatmap](../assets/plots/plot_clustered_heatmap.png)

    Hierarchically clustered proteins × samples with optional group strip.

-   **[`plot_clustermap`](#clustermap-code)**

    ---

    ![Plot clustermap](../assets/plots/plot_clustermap.png)

    Overview heatmap with row + column dendrograms (sample order from the col tree).

</div>

### `plot_pairwise_correlation` { #pairwise-code }

[API reference ↗](../reference/plotting.md#src.scpviz.plotting.plot_pairwise_correlation)

[`plot_pairwise_correlation`](#pairwise-code) generates a sample × sample (or group × group) correlation heatmap. Computing a per-protein z-score layer first produces more interpretable results:

```python
import matplotlib.pyplot as plt
import numpy as np
from scpviz import plotting as scplt
from scpviz import utils as scu

adata = scu.get_adata(pdata_norm, "protein")
X = np.asarray(scu.get_adata_layer(adata, "X"), dtype=float)
mu = np.nanmean(X, axis=0, keepdims=True)
sig = np.nanstd(X, axis=0, keepdims=True)
sig = np.where(np.isfinite(sig) & (sig > 0), sig, 1.0)
adata.layers["X_pw_zscore"] = (X - mu) / sig

fig, ax = scplt.plot_pairwise_correlation(
    pdata_norm,
    classes=["cellline", "condition"],
    method="pearson",
    show_samples=True,
    layer="X_pw_zscore",
    force=True,
)
plt.show()
```

Same approach on single-cell data (align `classes` with your UMAP coloring):

![Plot pairwise correlation (single-cell)](../assets/plots/plot_pairwise_correlation_sc.png)

### `plot_grouped_heatmap` { #grouped-heatmap-code }

[API reference ↗](../reference/plotting.md#src.scpviz.plotting.plot_grouped_heatmap)

[`plot_grouped_heatmap`](#grouped-heatmap-code) draws curated protein groups as spatial blocks (with optional gaps), sample header strips from `classes`, and a right-hand group colour bar. Proteins missing from the object still keep a grey row so block sizes stay stable.

Horizontal white gaps between sample leaf blocks (same full `classes` combination) default on via `column_spacing=True` (half a content cell). Vertical gaps between protein groups use the same scale via `row_spacing=True`. Use `False`/`0` for none, or a float to scale that default (`0.5` = half, `2` = double). Header-to-heatmap space is `header_spacing` (default `0.06`). Header sizing is `header_height` (default `"square"` — one sample-column width per strip; use `"square:N"` or a float for the legacy GridSpec ratio). Grouped side-bar thickness is `group_bar_width` (default `0.4`, sample-column units; pair with `group_bar_pad`).

```python
from scpviz import plotting as scplt

fig = scplt.plot_grouped_heatmap(
    pdata_norm,
    protein_groups={
        "Cell cycle": ["CDK1", "CDK2", "PCNA"],
        "Housekeeping": ["GAPDH", "TUBB", "ACTB"],
        "Stress": ["HSP90AA1", "UBE4B"],
    },
    classes=["cellline", "condition"],
    sort_by={"cellline": ["AS", "BE"], "condition": ["sc", "kd"]},
    layer="X",
    figsize=(7, 5),
    text_size=8,
)
```

![Plot grouped heatmap](../assets/plots/plot_grouped_heatmap.png)

Row / column / header spacing (`row_spacing`, `column_spacing`, `header_spacing`):

```python
fig = scplt.plot_grouped_heatmap(
    pdata_norm,
    protein_groups={
        "Cell cycle": ["CDK1", "CDK2", "PCNA"],
        "Housekeeping": ["GAPDH", "TUBB", "ACTB"],
        "Stress": ["HSP90AA1", "UBE4B"],
    },
    classes=["cellline", "condition"],
    sort_by={"cellline": ["AS", "BE"], "condition": ["sc", "kd"]},
    row_spacing=0.75,
    column_spacing=0.5,
    header_spacing=0.08,
)
```

![Plot grouped heatmap spacing](../assets/plots/plot_grouped_heatmap_spacing.png)

Header colours are one strip per class (not one colour per class combination). With a single class you can pass a flat map; with multiple classes nest by class name:

```python
# Single class
header_colors = {"sc": "#55A868", "kd": "#C44E52"}

# Multiple classes
header_colors = {
    "cellline": {"AS": "#4C72B0", "BE": "#DD8452"},
    "condition": {"sc": "#55A868", "kd": "#C44E52"},
}
```

### `plot_clustered_heatmap` { #clustered-heatmap-code }

[API reference ↗](../reference/plotting.md#src.scpviz.plotting.plot_clustered_heatmap)

[`plot_clustered_heatmap`](#clustered-heatmap-code) hierarchically clusters protein rows. Provide exactly one of `proteins=` (explicit list) or `stats_key=` (DE / volcano table in `pdata.stats`). Optional `protein_groups` annotate rows with a colour strip (not spatial blocks). Same `column_spacing` / `header_spacing` semantics as the grouped heatmap.

```python
from scpviz import plotting as scplt

fig = scplt.plot_clustered_heatmap(
    pdata_norm,
    classes=["cellline", "condition"],
    proteins=[
        "CDK1", "CDK2", "PCNA",
        "GAPDH", "TUBB", "ACTB",
        "HSP90AA1", "ENO1", "PGK1",
    ],
    protein_groups={
        "Cell cycle": ["CDK1", "CDK2", "PCNA"],
        "Housekeeping": ["GAPDH", "TUBB", "ACTB"],
    },
    sort_by={"cellline": ["AS", "BE"], "condition": ["sc", "kd"]},
    show_unassigned=True,
    figsize=(7, 5),
    text_size=8,
)
```

![Plot clustered heatmap](../assets/plots/plot_clustered_heatmap.png)

Column / header spacing:

```python
fig = scplt.plot_clustered_heatmap(
    pdata_norm,
    classes=["cellline", "condition"],
    proteins=[
        "CDK1", "CDK2", "PCNA",
        "GAPDH", "TUBB", "ACTB",
        "HSP90AA1", "ENO1", "PGK1",
    ],
    protein_groups={
        "Cell cycle": ["CDK1", "CDK2", "PCNA"],
        "Housekeeping": ["GAPDH", "TUBB", "ACTB"],
    },
    sort_by={"cellline": ["AS", "BE"], "condition": ["sc", "kd"]},
    column_spacing=0.5,
    header_spacing=0.08,
    show_unassigned=True,
)
```

![Plot clustered heatmap spacing](../assets/plots/plot_clustered_heatmap_spacing.png)

After `plot_volcano` / `de`, cluster significant hits. For a readable figure, keep a top-N subset (same approach as `docs/generate_plot_figures.py`):

```python
import matplotlib.pyplot as plt
from scpviz import plotting as scplt

values = [
    {"cellline": "BE", "condition": "kd"},
    {"cellline": "BE", "condition": "sc"},
]

fig, ax = plt.subplots(figsize=(4, 4))
ax, volcano_df = scplt.plot_volcano(
    ax, pdata_norm, values=values, return_df=True
)

# Prefer the stats key written by volcano/de when present
de_key = None
de_df = volcano_df
for k, v in (getattr(pdata_norm, "stats", {}) or {}).items():
    if (
        hasattr(v, "columns")
        and "significance" in v.columns
        and "significance_score" in v.columns
    ):
        de_key = k
        de_df = v
        break
if de_key is None:
    de_key = "volcano_de"
    pdata_norm.stats[de_key] = de_df

hits = de_df[de_df["significance"].isin(["upregulated", "downregulated"])]
top40 = (
    hits.assign(_s=hits["significance_score"].abs())
    .sort_values("_s", ascending=False)
    .head(40)
)
slim_key = f"{de_key} (top 40)"
pdata_norm.stats[slim_key] = top40

fig = scplt.plot_clustered_heatmap(
    pdata_norm,
    classes=["cellline", "condition"],
    stats_key=slim_key,
    sort_by={"cellline": ["AS", "BE"], "condition": ["sc", "kd"]},
    figsize=(4, 4),
    show_row_labels=False,
)
```

![Plot clustered heatmap (DE hits)](../assets/plots/plot_clustered_heatmap_de.png)

### `plot_clustermap` { #clustermap-code }

[API reference ↗](../reference/plotting.md#src.scpviz.plotting.plot_clustermap)

[`plot_clustermap`](#clustermap-code) is the overview plot: hierarchical clustering on **both** proteins and samples, with sample order from the column dendrogram. Header strips still annotate `classes`. Prefer [`plot_clustered_heatmap`](#clustered-heatmap-code) for curated / DE protein lists with metadata-ordered samples, or [`plot_grouped_heatmap`](#grouped-heatmap-code) for curated group blocks.

Same polished options as the other heatmaps (`display_scale`, `header_height`, `header_spacing`, `separate_legend`, …). No `column_spacing` (dendrogram order does not keep class blocks contiguous). Defaults to all features; pass `namelist` (genes or accessions) to subset.

```python
from scpviz import plotting as scplt

fig = scplt.plot_clustermap(
    pdata_norm,
    classes=["cellline", "condition"],
    figsize=(8, 10),
    text_size=7,
)
```

![Plot clustermap](../assets/plots/plot_clustermap.png)

Subset + custom header colours + separate legend:

```python
fig, legend_fig = scplt.plot_clustermap(
    pdata_norm,
    classes=["cellline", "condition"],
    namelist=["CDK1", "CDK2", "PCNA", "GAPDH", "ACTB"],
    header_colors={
        "cellline": {"AS": "#4C72B0", "BE": "#DD8452"},
        "condition": {"sc": "#55A868", "kd": "#C44E52"},
    },
    show_row_labels=True,
    separate_legend=True,
)
```

---

## Volcano plots

### Overview { #volcano-overview }

<div class="grid cards" markdown>

-   **[`plot_volcano`](#volcano-code)**

    ---

    ![Plot volcano](../assets/plots/plot_volcano.png)

    Volcano plot from a pAnnData comparison.

-   **[`mark_volcano_by_significance`](#volcano-mark)**

    ---

    ![Mark volcano by significance](../assets/plots/mark_volcano_by_significance.png)

    Color-coded highlights by DE direction.

-   **[`mark_volcano`](#volcano-mark)**

    ---

    ![Mark volcano](../assets/plots/mark_volcano.png)

    Highlight a fixed list in a single color.

-   **[`adjust_and_outline_texts`](#volcano-mark)**

    ---

    ![Volcano adjust and outline texts](../assets/plots/volcano_adjust_and_outline_texts.png)

    De-overlap text labels after marking.

</div>

### `plot_volcano` { #volcano-code }

[API reference ↗](../reference/plotting.md#src.scpviz.plotting.plot_volcano)

Groups are specified as a list of metadata dicts. The function runs DE internally and returns `volcano_df` when `return_df=True`:

```python
import matplotlib.pyplot as plt
from scpviz import plotting as scplt

values = [
    {"cellline": "BE", "condition": "kd"},
    {"cellline": "BE", "condition": "sc"},
]

fig, ax = plt.subplots(figsize=(4, 4))
ax, volcano_df = scplt.plot_volcano(ax, pdata_norm, values=values, return_df=True)
plt.show()
```

The top hits are labelled automatically (`label=5` per direction). `text_style` sets their look, with the same two options as the mark functions below: `"box"` (default; black text in a rounded, semi-transparent white box) or `"outline"` (black text with a white outline). `plot_volcano_adata` takes it too:

```python
fig, ax = plt.subplots(figsize=(4, 4))
ax = scplt.plot_volcano(ax, pdata_norm, values=values, text_style="outline")  # or "box"
plt.show()
```

| `text_style="box"` | `text_style="outline"` |
|---|---|
| ![Plot volcano boxed labels](../assets/plots/plot_volcano.png) | ![Plot volcano outlined labels](../assets/plots/plot_volcano_outline.png) |

### Highlighting proteins { #volcano-mark }

[`mark_volcano` API ↗](../reference/plotting.md#src.scpviz.plotting.mark_volcano) · [`mark_volcano_by_significance` API ↗](../reference/plotting.md#src.scpviz.plotting.mark_volcano_by_significance) · [`adjust_and_outline_texts` API ↗](../reference/plotting.md#src.scpviz.plotting.adjust_and_outline_texts)

Set `no_marks=True` to render all points grey, then layer highlights with `mark_volcano_by_significance` (color by DE direction) and/or `mark_volcano` (single color). Collect all `texts` lists and call `adjust_and_outline_texts` once at the end:

```python
fig, ax = plt.subplots(figsize=(4, 4))
ax, volcano_df = scplt.plot_volcano(
    ax, pdata_norm, values=values, return_df=True, no_marks=True
)

color_dict = {
    "upregulated": "#E07B6A",
    "downregulated": "#6AB4E0",
    "not_significant": "#FFFFFF6A",
}

texts = []
ax, t = scplt.mark_volcano_by_significance(
    ax, volcano_df,
    label=["GAPDH", "TUBB", "ACTB", "VCP"],
    color=color_dict, return_texts=True,
)
texts.extend(t)

ax, t = scplt.mark_volcano(
    ax, volcano_df, label=["AHNAK"], label_color="orange", return_texts=True
)
texts.extend(t)

scplt.adjust_and_outline_texts(texts, expand=(1.5, 3))
plt.show()
```

Both mark functions share the same label look, set with `text_style`: `"box"` (default; colored text in a rounded white box) or `"outline"` (colored text with a white outline). `mark_volcano` also takes `category` (one legend name per label group) to add a legend of what was marked:

```python
fig, ax = plt.subplots(figsize=(4, 4))
ax, volcano_df = scplt.plot_volcano(
    ax, pdata_norm, values=values, return_df=True, no_marks=True
)
# significance_score is signed: most up = largest, most down = most negative
sig = volcano_df.sort_values("significance_score", ascending=False)
up_top = sig[sig["significance"] == "upregulated"].head(3).index.tolist()
down_top = sig[sig["significance"] == "downregulated"].tail(3).index.tolist()

scplt.mark_volcano(
    ax, volcano_df,
    label=[up_top, down_top],                  # one list per group
    label_color=["crimson", "navy"],
    category=["top up", "top down"],
    text_style="box",                          # or "outline"
    s=20,
)
plt.show()
```

| `text_style="box"` | `text_style="outline"` |
|---|---|
| ![Mark volcano boxed labels](../assets/plots/mark_volcano_box.png) | ![Mark volcano outlined labels](../assets/plots/mark_volcano_outline.png) |

### Customizing group annotations

```python
# Reposition up/down annotations
scplt.plot_volcano(
    ax, pdata_norm, values=values,
    group_annot_kwargs={"pos": {"group1_xy": (0.98, 1.10), "group2_xy": (0.02, 1.10)}},
    up_kwargs={"fontsize": 9},
    down_kwargs={"fontsize": 9},
)

# Remove bbox but keep text
scplt.plot_volcano(ax, pdata_norm, values=values, group_annot_kwargs={"bbox": None})

# Turn off all annotations
scplt.plot_volcano(ax, pdata_norm, values=values, group_annot=False)
```

[`add_volcano_legend`](../reference/plotting.md#src.scpviz.plotting.add_volcano_legend) adds standard up/down/not-significant legend handles to any axis:

```python
scplt.add_volcano_legend(ax)
```

![Add volcano legend](../assets/plots/add_volcano_legend.png)

---

## Set operations

### Overview { #sets-overview }

<div class="grid cards" markdown>

-   **[`plot_venn`](#venn-code)**

    ---

    ![Plot venn](../assets/plots/plot_venn.png)

    Venn diagram for 2–3 sets.

-   **[`plot_upset`](#upset-code)**

    ---

    ![Plot upset](../assets/plots/plot_upset.png)

    UpSet diagram for any number of sets.

-   **`plot_upset` styled**

    ---

    ![Plot upset styled](../assets/plots/plot_upset_styled.png)

    Highlight specific intersections with `style_subsets`.

</div>

### `plot_venn` { #venn-code }

[API reference ↗](../reference/plotting.md#src.scpviz.plotting.plot_venn)

```python
import matplotlib.pyplot as plt
from scpviz import plotting as scplt

fig, ax = plt.subplots(figsize=(3, 3))
scplt.plot_venn(ax, pdata, classes="cellline")
plt.show()
```

### `plot_upset` { #upset-code }

[API reference ↗](../reference/plotting.md#src.scpviz.plotting.plot_upset)

```python
upplot = scplt.plot_upset(pdata, classes=["cellline", "condition"], show_counts=False)
upplot.plot()
plt.show()
```

**Highlighting intersections** with `style_subsets`: resolve category keys from `get_upset_contents` first, then style the intersections of interest:

```python
from scpviz import utils as scu

contents = scu.get_upset_contents(pdata, classes=["cellline", "condition"], upsetForm=False)
keys = list(contents.keys())  # e.g. ['BE_kd', 'BE_sc', 'AS_kd', 'AS_sc']

upplot = scplt.plot_upset(pdata, classes=["cellline", "condition"], show_counts=False)
upplot.style_subsets(
    present=["BE_kd"], absent=[k for k in keys if k != "BE_kd"],
    edgecolor="black", facecolor="#E59866", linewidth=2, label="BE+kd only",
)
upplot.style_subsets(
    present=["AS_sc"], absent=[k for k in keys if k != "AS_sc"],
    edgecolor="black", facecolor="#5DADE2", linewidth=2, label="AS+sc only",
)
upplot.plot()
plt.show()
```

`get_upset_query` converts any intersection into a `mark_df` for use with [`mark_rankquant`](#rankquant-code) or [`mark_raincloud`](#raincloud-code). Pass `fetch_uniprot` explicitly: use `False` for large sets (reads gene names from `pdata` only), or `True` to query UniProt for full metadata.

```python
upset_data = scu.get_upset_contents(pdata, classes=["cellline", "condition"])

# Large intersection — skip UniProt (fast; uses .var gene names when available)
mark_df = scu.get_upset_query(
    upset_data, present=["BE_kd"], absent=["AS_kd", "AS_sc", "BE_sc"],
    fetch_uniprot=False, pdata=pdata,
)

# Small intersection — fetch UniProt metadata (e.g. for gene labels)
mark_df = scu.get_upset_query(
    upset_data, present=["BE_kd"], absent=["AS_kd", "AS_sc", "BE_sc"],
    fetch_uniprot=True,
)
```

The same workflow applies after [`plot_venn`](#venn-code) when `return_contents=True`: build `upset_data` with `get_upset_contents(..., upsetForm=True)` for querying, while the dict from `upsetForm=False` is only needed to resolve set label names.

---

## Utility functions

**[`shift_legend`](../reference/plotting.md#src.scpviz.plotting.shift_legend)** repositions a legend outside the plot area without resizing the figure:

```python
scplt.shift_legend(ax)                                         # default: right of axes
scplt.shift_legend(ax, loc="upper left", bbox_to_anchor=(1, 1))
```

**[`plot_significance`](../reference/plotting.md#src.scpviz.plotting.plot_significance)** adds a significance bracket between two x-positions on any existing axis:

```python
fig, ax = plt.subplots(figsize=(2, 3))
ax.bar([0, 1], [10, 15])
scplt.plot_significance(ax, 16.0, 1.0, x1=0, x2=1, pval="*")
plt.show()
```

![Plot significance](../assets/plots/plot_significance.png)

**[`get_color`](../reference/plotting.md#src.scpviz.plotting.get_color)** returns colors, colormaps, or palettes from the package defaults:

```python
colors = scplt.get_color("colors", n=4)   # list of 4 categorical colors
cmap   = scplt.get_color("cmap")          # default sequential colormap
scplt.get_color("show")                   # display the full palette
```