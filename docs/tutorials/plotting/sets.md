# Set Operations and Utilities

Venn/UpSet diagrams and plotting helpers. See the [plot gallery](index.md) for every plot at a glance.

---

## Set operations { #sets }

### `plot_venn` { #venn-code }

[API reference ↗](../../reference/plotting.md#src.scpviz.plotting.plot_venn)

```python
import matplotlib.pyplot as plt
from scpviz import plotting as scplt

fig, ax = plt.subplots(figsize=(3, 3))
scplt.plot_venn(ax, pdata, classes="cellline")
plt.show()
```

### `plot_upset` { #upset-code }

[API reference ↗](../../reference/plotting.md#src.scpviz.plotting.plot_upset)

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

`get_upset_query` converts any intersection into a `mark_df` for use with [`mark_rankquant`](qc-abundance.md#rankquant-code) or [`mark_raincloud`](qc-abundance.md#raincloud-code). Pass `fetch_uniprot` explicitly: use `False` for large sets (reads gene names from `pdata` only), or `True` to query UniProt for full metadata.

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

## Utility functions { #utilities }

**[`shift_legend`](../../reference/plotting.md#src.scpviz.plotting.shift_legend)** repositions a legend outside the plot area without resizing the figure:

```python
scplt.shift_legend(ax)                                         # default: right of axes
scplt.shift_legend(ax, loc="upper left", bbox_to_anchor=(1, 1))
```

**[`plot_significance`](../../reference/plotting.md#src.scpviz.plotting.plot_significance)** adds a significance bracket between two x-positions on any existing axis:

```python
fig, ax = plt.subplots(figsize=(2, 3))
ax.bar([0, 1], [10, 15])
scplt.plot_significance(ax, 16.0, 1.0, x1=0, x2=1, pval="*")
plt.show()
```

![Plot significance](../../assets/plots/plot_significance.png)

**[`get_color`](../../reference/plotting.md#src.scpviz.plotting.get_color)** returns colors, colormaps, or palettes from the package defaults:

```python
colors = scplt.get_color("colors", n=4)   # list of 4 categorical colors
cmap   = scplt.get_color("cmap")          # default sequential colormap
scplt.get_color("show")                   # display the full palette
```
