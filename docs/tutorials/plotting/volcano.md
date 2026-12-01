# Volcano Plots

Differential-expression volcano plots and highlighting. See the [plot gallery](index.md) for every plot at a glance.

---

## `plot_volcano` { #volcano-code }

[API reference ↗](../../reference/plotting.md#src.scpviz.plotting.plot_volcano)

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
| ![Plot volcano boxed labels](../../assets/plots/plot_volcano.png) | ![Plot volcano outlined labels](../../assets/plots/plot_volcano_outline.png) |

## Highlighting proteins { #volcano-mark }

[`mark_volcano` API ↗](../../reference/plotting.md#src.scpviz.plotting.mark_volcano) · [`mark_volcano_by_significance` API ↗](../../reference/plotting.md#src.scpviz.plotting.mark_volcano_by_significance) · [`adjust_and_outline_texts` API ↗](../../reference/plotting.md#src.scpviz.plotting.adjust_and_outline_texts)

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
| ![Mark volcano boxed labels](../../assets/plots/mark_volcano_box.png) | ![Mark volcano outlined labels](../../assets/plots/mark_volcano_outline.png) |

## Customizing group annotations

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

[`add_volcano_legend`](../../reference/plotting.md#src.scpviz.plotting.add_volcano_legend) adds standard up/down/not-significant legend handles to any axis:

```python
scplt.add_volcano_legend(ax)
```

![Add volcano legend](../../assets/plots/add_volcano_legend.png)
