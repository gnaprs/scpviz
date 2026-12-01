# QC and Abundance

Sample-level QC and protein abundance plots. See the [plot gallery](index.md) for every plot at a glance.

---

## Summary and QC { #summary-qc }

### `plot_summary` { #plot-summary }

[API reference ↗](../../reference/plotting.md#src.scpviz.plotting.plot_summary)

```python
import matplotlib.pyplot as plt
from scpviz import plotting as scplt

fig, ax = plt.subplots(figsize=(5, 3))
scplt.plot_summary(ax, pdata, classes=["cellline", "condition"])
plt.show()
```

### `plot_cv` { #plot-cv }

[API reference ↗](../../reference/plotting.md#src.scpviz.plotting.plot_cv)

Basic CV violins grouped by cell line and condition:

```python
import matplotlib.pyplot as plt
from scpviz import plotting as scplt

fig, ax = plt.subplots(figsize=(3, 3))
scplt.plot_cv(ax, pdata, classes=["cellline", "condition"])
plt.show()
```

![Plot cv](../../assets/plots/plot_cv.png)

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

![Plot cv annotate](../../assets/plots/plot_cv_annotate.png)

Custom per-group labels:

```python
fig, ax = plt.subplots(figsize=(3, 3))
scplt.plot_cv(
    ax, pdata, classes=["cellline", "condition"],
    annotate={"AS_kd": "replicate set A"},
)
plt.show()
```

![Plot cv custom annotate](../../assets/plots/plot_cv_custom_annotate.png)

Export the underlying table (`CV` ratio and `CV_pct` percent columns):

```python
cv_df = scplt.plot_cv(None, pdata, classes=["cellline", "condition"], return_df=True)
```

---

## Abundance { #abundance }

### `plot_abundance` { #abundance-code }

[API reference ↗](../../reference/plotting.md#src.scpviz.plotting.plot_abundance)

```python
import matplotlib.pyplot as plt
from scpviz import plotting as scplt

fig, ax = plt.subplots(figsize=(4, 4))
scplt.plot_abundance(ax, pdata, namelist=["GAPDH", "TUBB", "ACTB"], classes=["cellline", "condition"])
plt.show()
```

### `plot_abundance_boxgrid` { #boxgrid-code }

[API reference ↗](../../reference/plotting.md#src.scpviz.plotting.plot_abundance_boxgrid)

Called as a method on `pdata`; returns `(fig, axes)`.

[`plot_abundance_boxgrid`](../../reference/plotting.md#src.scpviz.plotting.plot_abundance_boxgrid) produces per-protein panels with consistent axes. Four `plot_type` options:

<div class="grid cards" markdown>

-   **box** — [↓ code](#boxgrid-box)

    ![Plot abundance boxgrid box](../../assets/plots/plot_abundance_boxgrid.png)

-   **bar** — [↓ code](#boxgrid-bar)

    ![Plot abundance boxgrid bar](../../assets/plots/plot_abundance_boxgrid_bar.png)

-   **line** — [↓ code](#boxgrid-line)

    ![Plot abundance boxgrid line](../../assets/plots/plot_abundance_boxgrid_line.png)

-   **violin** — [↓ code](#boxgrid-violin)

    ![Plot abundance boxgrid violin](../../assets/plots/plot_abundance_boxgrid_violin.png)

</div>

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

#### Customizing box and strip styling { #boxgrid-custom }

`box_kwargs` and `strip_kwargs` are passed through to the box and strip layers:

```python
fig, axes = pdata.plot_abundance_boxgrid(
    namelist=["GAPDH", "TUBB", "ACTB"],
    classes=["cellline", "condition"],
    plot_type="box",
    box_kwargs={"boxprops": {"alpha": 0.45}, "linewidth": 1.2},
    strip_kwargs={"size": 4, "alpha": 0.6},
    figsize=(2, 2.5),
)
plt.show()
```

![Boxgrid custom styling](../../assets/plots/plot_abundance_boxgrid_custom.png)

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
![Boxgrid significance — per cell line](../../assets/plots/plot_abundance_boxgrid_significance.png)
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
![Boxgrid significance — shared group in multiple pairs](../../assets/plots/plot_abundance_boxgrid_significance_multi.png)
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

`sig_kwargs` defaults include `sig_test` (`"ttest"`, `"mannwhitneyu"`, or `"wilcoxon"`) and `sig_equal_var`; remaining keys are passed to `plot_significance`. Groups with no detectable abundance are labeled ND and skipped for testing. See the API reference for [`plot_abundance_boxgrid`](../../reference/plotting.md#src.scpviz.plotting.plot_abundance_boxgrid) and [`annotate_abundance_boxgrid_significance`](../../reference/plotting.md#src.scpviz.plotting.annotate_abundance_boxgrid_significance).

### `plot_abundance_housekeeping` { #housekeeping-code }

[API reference ↗](../../reference/plotting.md#src.scpviz.plotting.plot_abundance_housekeeping)

A quick normalization sanity check using the built-in housekeeping gene list.

```python
fig, ax = plt.subplots(figsize=(5, 4))
scplt.plot_abundance_housekeeping(ax, pdata, classes=["cellline", "condition"])
plt.show()
```

### `plot_rankquant` and `mark_rankquant` { #rankquant-code }

[`plot_rankquant` API ↗](../../reference/plotting.md#src.scpviz.plotting.plot_rankquant) · [`mark_rankquant` API ↗](../../reference/plotting.md#src.scpviz.plotting.mark_rankquant)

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

![Plot rankquant (single-cell)](../../assets/plots/plot_rankquant_sc.png)

[`mark_rankquant`](../../reference/plotting.md#src.scpviz.plotting.mark_rankquant) overlays specific proteins on top of a `plot_rankquant` axis. `mark_df` requires an `accession` column and optionally `gene_primary` (used when `label_type="gene"`).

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

![Mark rankquant (boxed labels)](../../assets/plots/mark_rankquant_styled.png)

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

![Mark rankquant (several groups)](../../assets/plots/mark_rankquant_groups.png)

[`adjust_and_outline_texts`](../../reference/plotting.md#src.scpviz.plotting.adjust_and_outline_texts) works the same way for [`mark_volcano`](volcano.md#volcano-mark).

You can also build `mark_df` from a set-intersection query — see [Set operations](sets.md#upset-code).

### `plot_raincloud` and `mark_raincloud` { #raincloud-code }

[`plot_raincloud` API ↗](../../reference/plotting.md#src.scpviz.plotting.plot_raincloud) · [`mark_raincloud` API ↗](../../reference/plotting.md#src.scpviz.plotting.mark_raincloud)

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

![Plot raincloud (single-cell)](../../assets/plots/plot_raincloud_sc.png)

[`mark_raincloud`](#raincloud-code) accepts the same `mark_df` format as `mark_rankquant` (`mark_df` and `class_list` as built in the rankquant section above):

```python
fig, ax = plt.subplots(figsize=(5, 4))
scplt.plot_raincloud(ax, pdata, classes=classes_2, color=rain_colors)
scplt.mark_raincloud(ax, pdata, mark_df=mark_df, class_values=class_list, color="black")
plt.show()
```

![Mark raincloud](../../assets/plots/mark_raincloud.png)
