# Correlation and Heatmaps

Sample correlation and clustered/grouped heatmaps. See the [plot gallery](index.md) for every plot at a glance.

---

## `plot_pairwise_correlation` { #pairwise-code }

[API reference ↗](../../reference/plotting.md#src.scpviz.plotting.plot_pairwise_correlation)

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

![Plot pairwise correlation (single-cell)](../../assets/plots/plot_pairwise_correlation_sc.png)

## `plot_grouped_heatmap` { #grouped-heatmap-code }

[API reference ↗](../../reference/plotting.md#src.scpviz.plotting.plot_grouped_heatmap)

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

![Plot grouped heatmap](../../assets/plots/plot_grouped_heatmap.png)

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

![Plot grouped heatmap spacing](../../assets/plots/plot_grouped_heatmap_spacing.png)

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

## `plot_clustered_heatmap` { #clustered-heatmap-code }

[API reference ↗](../../reference/plotting.md#src.scpviz.plotting.plot_clustered_heatmap)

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

![Plot clustered heatmap](../../assets/plots/plot_clustered_heatmap.png)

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

![Plot clustered heatmap spacing](../../assets/plots/plot_clustered_heatmap_spacing.png)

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

![Plot clustered heatmap (DE hits)](../../assets/plots/plot_clustered_heatmap_de.png)

## `plot_clustermap` { #clustermap-code }

[API reference ↗](../../reference/plotting.md#src.scpviz.plotting.plot_clustermap)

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

![Plot clustermap](../../assets/plots/plot_clustermap.png)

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
