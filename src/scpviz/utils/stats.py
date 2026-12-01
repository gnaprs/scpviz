"""Statistical and differential-expression helpers for scpviz."""

from __future__ import annotations

import warnings
from typing import Any, TYPE_CHECKING

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import false_discovery_control, ttest_ind, mannwhitneyu, wilcoxon
from sklearn.decomposition import PCA

from scpviz.utils.de_reporting import format_de_group_label, print_limma_summary as _print_limma_summary
from scpviz.utils.limma import moderated_two_group_test as _moderated_two_group_test
from scpviz.utils.formatting import format_log_prefix

if TYPE_CHECKING:
    from scpviz.pAnnData.pAnnData import pAnnData

def bh_adjust_pvalues(pvals: np.ndarray | list[float]) -> np.ndarray:
    """
    Benjamini-Hochberg FDR adjustment for a 1-D array of p-values.

    NaN and non-finite entries are left unchanged; only finite values are corrected.
    """
    pvals_arr = np.asarray(pvals, dtype=float)
    adj_pvals = np.full(pvals_arr.shape, np.nan, dtype=float)
    valid_mask = np.isfinite(pvals_arr)
    n_valid = int(valid_mask.sum())
    if n_valid > 1:
        adj_pvals[valid_mask] = false_discovery_control(
            pvals_arr[valid_mask], method="bh"
        )
    elif n_valid == 1:
        adj_pvals[valid_mask] = pvals_arr[valid_mask]
    return adj_pvals

def mask_zeros_as_nan(
    data: np.ndarray,
    data_is_log: bool = False,
    log_base: float = 2.0,
    pseudocount: float = 1.0,
) -> np.ndarray:
    """
    Return a copy of ``data`` with "zero" (missing-value) entries set to NaN.

    On a linear layer a zero is ``0``. On a log layer produced by
    ``log_transform`` (``log(x + pseudocount)``) an original zero maps to
    ``log_base(pseudocount)`` (``0`` for the default pseudocount of 1).

    Args:
        data (numpy.ndarray): Abundance matrix.
        data_is_log (bool): Whether ``data`` is log-transformed.
        log_base (float): Log base of ``data`` when ``data_is_log``.
        pseudocount (float): Pseudocount used in ``log(x + pseudocount)``.

    Returns:
        numpy.ndarray: Float copy of ``data`` with zero entries replaced by NaN.

    Note:
        Detection is exact for values straight out of ``log_transform``. If the
        layer was modified after logging (e.g. normalized again), the zero
        value shifts and is no longer detected.
    """
    out = np.array(data, dtype=float)
    zero_val = np.log(pseudocount) / np.log(log_base) if data_is_log else 0.0
    out[np.isclose(out, zero_val, rtol=0, atol=1e-12)] = np.nan
    return out

def get_log_info(adata: Any, layer: str, layer_is_log: bool) -> tuple[str, float, float]:
    """
    Read the log base and pseudocount of a log-transformed layer from its provenance.

    Walks ``adata.uns['layer_provenance']`` from ``layer`` back to the ``log_transform`` record.
    Prints a warning when no record is found (defaults assumed) or when other operations were
    applied after ``log_transform`` (zero detection in :func:`mask_zeros_as_nan` may then miss values).

    Args:
        adata (anndata.AnnData): Data holding the layer provenance.
        layer (str): Layer name.
        layer_is_log (bool): Whether the layer is log-transformed.

    Returns:
        tuple: ``(base_label, log_base, pseudocount)`` where ``base_label`` is ``"2"``, ``"10"``
        or ``"e"`` (``"2"`` when no record is found), ``log_base`` the numeric base and
        ``pseudocount`` the ``log(x + pseudocount)`` offset (``1.0`` by default).
    """
    from scpviz.utils.data import resolve_input_layer

    rec: dict[str, Any] = {}
    ops_after_log: list[str] = []
    if layer_is_log:
        reg = adata.uns.get("layer_provenance", {})
        cur = resolve_input_layer(adata, layer)
        for _ in range(len(reg)):
            if cur not in reg:
                break
            if reg[cur].get("op") == "log_transform":
                rec = reg[cur]
                break
            ops_after_log.append(str(reg[cur].get("op", "?")))
            cur = reg[cur].get("input_layer", "")
        if not rec:
            print(
                f"{format_log_prefix('warn')} No log_transform record found for layer {layer!r}; "
                "assuming log base 2 and pseudocount 1 to detect zeros (missing values)."
            )
        elif ops_after_log:
            print(
                f"{format_log_prefix('warn')} Layer {layer!r} was modified after log_transform "
                f"({' -> '.join(reversed(ops_after_log))}); zeros (missing values) may no longer be "
                "detected exactly, so some missing values can be treated as real values."
            )
    base_label = str(rec.get("base", "2"))
    log_base = np.e if base_label == "e" else float(base_label)
    return base_label, log_base, rec.get("pseudocount", 1.0)

def exclude_sparse_pvalues(
    pvals: np.ndarray,
    data1: np.ndarray,
    data2: np.ndarray,
    min_valid_fraction: float,
) -> tuple[np.ndarray, int]:
    """
    NaN the p-values of features too sparse for a reliable test (for FDR correction).

    A feature is excluded when either group has a fraction of non-NaN values
    below ``min_valid_fraction``.

    Args:
        pvals (numpy.ndarray): Raw p-values, shape ``(n_features,)``.
        data1 (numpy.ndarray): Group 1 matrix, ``(n_samples1, n_features)``.
        data2 (numpy.ndarray): Group 2 matrix, ``(n_samples2, n_features)``.
        min_valid_fraction (float): Minimum fraction of valid values per group.

    Returns:
        tuple: ``(pvals_for_bh, n_excluded)``. Excluded features are NaN in
        ``pvals_for_bh``; features that were already NaN are not counted.
    """
    sparse_mask = (
        (np.mean(~np.isnan(data1), axis=0) < min_valid_fraction)
        | (np.mean(~np.isnan(data2), axis=0) < min_valid_fraction)
    )
    pvals_arr = np.asarray(pvals, dtype=float)
    n_excluded = int((sparse_mask & ~np.isnan(pvals_arr)).sum())
    return np.where(sparse_mask, np.nan, pvals_arr), n_excluded

def run_two_group_test(
    x1: np.ndarray, x2: np.ndarray, method: str, equal_var: bool = True
) -> tuple[float, float]:
    """
    Run one two-group test on a single feature, ignoring NaN (missing) values.

    ``'ttest'`` omits NaNs per group. ``'mannwhitneyu'`` drops NaNs per group before testing.
    ``'wilcoxon'`` is paired, so a pair is dropped when either value is NaN; unequal group
    sizes cannot be paired and give NaN.

    Args:
        x1 (numpy.ndarray): Values of one feature in group 1, shape ``(n1,)``.
        x2 (numpy.ndarray): Values of one feature in group 2, shape ``(n2,)``.
        method (str): ``'ttest'``, ``'mannwhitneyu'`` or ``'wilcoxon'``.
        equal_var (bool): Passed to :func:`scipy.stats.ttest_ind` for ``'ttest'``.

    Returns:
        tuple: ``(p_value, statistic)``; ``(nan, nan)`` when the test cannot be run
        (all-NaN or too-small groups).
    """
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # all-NaN / tiny groups give NaN p-values
            if method == 'ttest':
                res = ttest_ind(x1, x2, equal_var=equal_var, nan_policy='omit')
            elif method == 'mannwhitneyu':
                res = mannwhitneyu(x1[~np.isnan(x1)], x2[~np.isnan(x2)], alternative='two-sided')
            else:  # wilcoxon
                ok = ~np.isnan(x1) & ~np.isnan(x2) if len(x1) == len(x2) else np.zeros(len(x1), bool)
                res = wilcoxon(x1[ok], x2[ok])
        return res.pvalue, res.statistic
    except Exception:
        return np.nan, np.nan

def pairwise_log2fc(
    data1: np.ndarray,
    data2: np.ndarray,
    data_is_log: bool = False,
    log_base: float = 2.0,
) -> np.ndarray:
    """
    Compute pairwise median log2 fold change (log2FC) between two groups.

    This function calculates all pairwise log2 ratios between features in
    two groups of samples and returns the median value per feature. It is
    primarily used as a helper for fold-change strategies in `pAnnData.de()`.

    Args:
        data1 (numpy.ndarray): Array of shape `(n_samples_group1, n_features)`
            containing abundance values for group 1.
        data2 (numpy.ndarray): Array of shape `(n_samples_group2, n_features)`
            containing abundance values for group 2.
        data_is_log (bool): If True, the data are already log-transformed, so each pairwise
            fold change is the difference of the two values, converted to log2 units
            (a ratio of log values is not a fold change). Default False (linear data).
        log_base (float): Log base of the data when ``data_is_log``. Default 2.0.

    Returns:
        median_log2fc (numpy.ndarray): Array of shape `(n_features,)` containing
        the median pairwise log2 fold change for each feature.

    Note:
        This is an internal helper for differential expression calculations.
        End users should call `pAnnData.de()` instead of using this function directly.

    Related Functions:
        - pAnnData.de: Differential expression analysis with multiple fold change strategies.
    """
    # data1[:, None, :] has shape (n1, 1, n_features)
    # data2[None, :, :] has shape (1, n2, n_features)
    # The result is an array of shape (n1, n2, n_features)
    with np.errstate(divide='ignore', invalid='ignore'):
        if data_is_log:
            pairwise_ratios = (data1[:, None, :] - data2[None, :, :]) * np.log2(log_base)  # (n1, n2, features)
        else:
            pairwise_ratios = np.log2(data1[:, None, :] / data2[None, :, :])  # (n1, n2, features)
        pairwise_flat = pairwise_ratios.reshape(-1, data1.shape[1])

    # Identify columns that are entirely NaN
    mask_all_nan = np.all(np.isnan(pairwise_flat), axis=0)
    median_fc = np.full(data1.shape[1], np.nan, dtype=float)

    # Compute only on valid columns
    if not np.all(mask_all_nan):
        valid_cols = ~mask_all_nan
        median_fc[valid_cols] = np.nanmedian(pairwise_flat[:, valid_cols], axis=0)

    # # Reshape to (n1*n2, n_features) and compute the median along the first axis.
    # median_fc = np.nanmedian(pairwise_ratios.reshape(-1, data1.shape[1]), axis=0)
    return median_fc

def de_adata(
    adata: ad.AnnData,
    values: list[dict[str, Any] | list[str]] | None = None,
    class_type: str | list[str] | None = None,
    method: str = "ttest",
    fold_change_mode: str = "mean",
    layer: str = "X",
    threshold: float = 0.05,
    log2fc: float = 1.0,
    correct_fdr: bool = False,
    equal_var: bool = True,
    pval: float | None = None,
    data_is_log: bool = False,
    log_base: float = 2.0,
    pseudocount: float = 1.0,
    gene_col: str | None = None,
    min_valid_fraction: float = 0.5,
) -> pd.DataFrame:
    """
    Standalone DE analysis for AnnData. Produces a volcano-ready DataFrame identical to pdata.de().

    Supports:
        - Legacy-style: class_type="condition", values=["A","B"]
        - Legacy multi-col: class_type=["cellline","treatment"],
                            values=[["HCT116","DMSO"], ["HCT116","Drug"]]
        - Dictionary-style: values=[{"cellline":"HCT116","treatment":"DMSO"}, {...}]    

    Args:
        adata (AnnData): AnnData object.
        values (list of dict or list of list): Sample group filters to compare.

            - Dictionary-style (recommended): [{'cellline': 'HCT116', 'treatment': 'DMSO'}, {...}]
            - Legacy-style (if `class_type` is provided): [['HCT116', 'DMSO'], ['HCT116', 'DrugX']]

        class_type (str or list of str, optional): Legacy-style class label(s) to interpret `values`.
        method (str): 'ttest', 'mannwhitneyu', 'wilcoxon', or 'limma' (moderated t-test with
            empirical Bayes variance shrinkage; see ``scpviz.utils.limma``). 'limma' needs a
            log-transformed layer (``data_is_log=True``) and ``fold_change_mode='mean'``; ``test_statistic``
            is then the moderated t and ``equal_var`` is ignored.
        fold_change_mode (str): 'mean' or 'pairwise_median'.
        layer (str): Layer to use. Default is 'X'.
        threshold (float): Significance cutoff. Applied to raw ``p_value`` when
            ``correct_fdr=False``, and to ``adj_p_value`` when ``correct_fdr=True``.
        pval (float, optional): Deprecated alias for ``threshold``.
        log2fc (float): Minimum absolute log2 fold change for significance labeling.
        correct_fdr (bool): If True, apply Benjamini-Hochberg FDR correction and
            label significance using adjusted p-values.
        equal_var (bool): Passed to :func:`scipy.stats.ttest_ind` when ``method='ttest'``.
            ``True`` (default) uses Student's t-test; ``False`` uses Welch's t-test.
        data_is_log (bool): If True, treat `layer` as log-transformed: with
            ``fold_change_mode='mean'`` the log2FC is the difference of the log-scale group
            means converted to log2 units (as in ``pdata.de``), and zeros (``log_base(pseudocount)``)
            are treated as missing.
        log_base (float): Base of the log used in `layer`. Default 2.0.
        pseudocount (float): If data is log of (x + pseudocount), provide that
            here (e.g., 1.0 for log2(x+1)).
        gene_col (str, optional): Column in `adata.var` to use for the "Genes"
            field in the output. Will use:
            - `adata.var['Genes']` by default,
            - `adata.var[<gene_col>]` if provided by the user, otherwise
            - `adata.var_names` if the above do not exist.
        min_valid_fraction (float): Only used when ``correct_fdr=True``. Features
            with a fraction of non-missing values below this in either group are
            excluded from the BH correction (``adj_p_value`` is NaN; raw
            ``p_value`` is kept). Default 0.5. Ignored for ``method='limma'``
            (filter sparse proteins upstream, e.g. with ``filter_prot``).

    Returns:
        pandas.DataFrame: DE results with volcano-ready columns.

    Note:
        Zeros are treated as missing and set to NaN before testing and fold
        change (see :func:`mask_zeros_as_nan`).
    """
    if pval is not None:
        print(
            f"{format_log_prefix('warn')} `pval` is deprecated in de_adata(); "
            f"use `threshold` instead (applied pval={pval})."
        )
        if pval != threshold:
            print(
                f"{format_log_prefix('warn')} Both `threshold`={threshold} and "
                f"`pval={pval}` were passed to de_adata(); using `pval`."
            )
        threshold = pval

    def to_dict_list(class_type, val):
        """Convert legacy values into a list of dictionary filters."""
        if isinstance(val, dict):
            return [val]

        # if class_type is singular
        if isinstance(class_type, str):
            return [{class_type: val}]

        # if class_type is list (multi-column)
        if isinstance(class_type, list) and isinstance(val, list):
            if len(class_type) != len(val):
                raise ValueError("Length mismatch: class_type and values.")
            return [dict(zip(class_type, val))]

        raise ValueError("Invalid legacy DE input format.")

    # identify sample indices for each group
    def filter_indices(adata, filters):
        """Return sample indices matching a list of dict filters."""
        mask = np.ones(len(adata), dtype=bool)
        for f in filters:
            for col, val in f.items():
                mask &= (adata.obs[col].astype(str) == str(val))
        return np.where(mask)[0]
    
    if values is None:
        raise ValueError("Please supply `values` (2 groups) for DE.")

    if len(values) != 2:
        raise ValueError("`values` must contain exactly two group definitions.")

    if values[0] == values[1]:
        raise ValueError("Both groups in `values` refer to the same condition. Please provide two distinct groups.")

    # convert values to standardized dict format
    if isinstance(values[0], dict):
        group1_filters = [values[0]]
        group2_filters = [values[1]]
    else:
        if class_type is None:
            raise ValueError("class_type must be provided for legacy DE format.")
        group1_filters = to_dict_list(class_type, values[0])
        group2_filters = to_dict_list(class_type, values[1])


    idx1 = filter_indices(adata, group1_filters)
    idx2 = filter_indices(adata, group2_filters)

    if len(idx1) == 0 or len(idx2) == 0:
        raise ValueError("One of the groups has zero samples.")

    # extract matrices
    if layer == "X":
        X = adata.X
    else:
        if layer not in adata.layers:
            raise KeyError(f"Layer '{layer}' not found in adata.layers.")
        X = adata.layers[layer]

    X = X.toarray() if sparse.issparse(X) else np.asarray(X)
    data1 = mask_zeros_as_nan(X[idx1, :], data_is_log, log_base, pseudocount)
    data2 = mask_zeros_as_nan(X[idx2, :], data_is_log, log_base, pseudocount)

    # log2FC computation

    if fold_change_mode == 'mean':
        with np.errstate(all='ignore'), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            m1 = np.nanmean(data1, axis=0)
            m2 = np.nanmean(data2, axis=0)
            mask_invalid = np.isnan(m1) | np.isnan(m2)
            if data_is_log:  # difference of log-scale means (as pdata.de), converted to log2 units
                log2fc_vals = (m1 - m2) * np.log2(log_base)
            else:
                mask_invalid |= (m1 == 0) | (m2 == 0)
                log2fc_vals = np.log2(m1 / m2)
            log2fc_vals[mask_invalid] = np.nan

    elif fold_change_mode == 'pairwise_median':
        mask_invalid = np.any(np.isnan(data1), axis=0) | np.any(np.isnan(data2), axis=0)
        if not data_is_log:  # on a log layer 0 is a real value; true zeros are already NaN
            mask_invalid |= np.any(data1 == 0, axis=0) | np.any(data2 == 0, axis=0)
        # Compute median pairwise log2FC
        log2fc_vals = pairwise_log2fc(data1, data2, data_is_log, log_base)
        log2fc_vals[mask_invalid] = np.nan # Mark invalid features as NaN
        n_invalid = np.sum(mask_invalid)
        if n_invalid > 0:
            print(f"{format_log_prefix('info',2)} {n_invalid} proteins were not comparable (zero or NaN mean in one group).")

    else:
        raise ValueError(f"{format_log_prefix('error')} Unsupported fold_change_mode '{fold_change_mode}'")

    # statistical test

    if method not in {"ttest", "mannwhitneyu", "wilcoxon", "limma"}:
        raise ValueError(f"{format_log_prefix('error')} Unsupported method '{method}'")

    if method == "limma":
        if not data_is_log:
            raise ValueError(f"{format_log_prefix('error')} method='limma' needs a log-transformed layer (set data_is_log=True).")
        if fold_change_mode != "mean":
            raise ValueError(f"{format_log_prefix('error')} method='limma' requires fold_change_mode='mean' (log2fc is the modeled group difference).")
        lim = _moderated_two_group_test(data1, data2)
        pvals, stats = lim["p_value"], lim["t"]  # log2fc stays the group mean difference (== limma beta)
        _print_limma_summary(lim)
    else:
        results = [run_two_group_test(data1[:, i], data2[:, i], method, equal_var) for i in range(X.shape[1])]
        pvals = [r[0] for r in results]
        stats = [r[1] for r in results]

    pvals = np.array(pvals)

    # mean abundance
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mean1 = np.nanmean(data1, axis=0)
        mean2 = np.nanmean(data2, axis=0)

    group1_label = format_de_group_label(group1_filters)
    group2_label = format_de_group_label(group2_filters)

    # assemble DataFrame (pAnnData-compatible)
    df = pd.DataFrame(index=adata.var_names)

    if gene_col is not None:
        # User-specified or default "Genes"
        if gene_col in adata.var.columns:
            df["Genes"] = adata.var[gene_col].astype(str).values
        else:
            raise KeyError(
                f"Requested gene_col='{gene_col}', but this column is not in adata.var.\n"
                f"Available columns: {list(adata.var.columns)}"
            )
    else:
        # Fallback logic: use adata.var['Genes'] if it exists
        if "Genes" in adata.var.columns:
            df["Genes"] = adata.var["Genes"].astype(str).values
        else:
            df["Genes"] = adata.var_names.astype(str)

    df[group1_label] = mean1
    df[group2_label] = mean2
    df["log2fc"] = log2fc_vals
    df["p_value"] = pvals
    df["test_statistic"] = stats
    df["-log10(p_value)"] = -np.log10(np.where(pvals == 0, np.nan, pvals))
    df["significance_score"] = df["-log10(p_value)"] * df["log2fc"]

    if correct_fdr:
        if method == "limma":  # the prior is fitted on the supplied proteins; filter upstream (filter_prot)
            pvals_bh, n_sparse = pvals, 0
        else:
            pvals_bh, n_sparse = exclude_sparse_pvalues(pvals, data1, data2, min_valid_fraction)
        if n_sparse > 0:
            print(
                f"{format_log_prefix('info', 2)} {n_sparse} proteins had <{min_valid_fraction:.0%} "
                "valid values in at least one group and were excluded from FDR correction "
                "(too sparse for a reliable test); adj_p_value is NaN for these."
            )
        df["adj_p_value"] = bh_adjust_pvalues(pvals_bh)
        df["-log10(adj_p_value)"] = -np.log10(
            df["adj_p_value"].replace(0, np.nan).astype(float)
        )
        p_for_sig = df["adj_p_value"]
    else:
        p_for_sig = df["p_value"]

    # significance classification
    df["significance"] = "not significant"
    df.loc[df["log2fc"].isna(), "significance"] = "not comparable"
    df.loc[(p_for_sig < threshold) & (df["log2fc"] > log2fc), "significance"] = "upregulated"
    df.loc[(p_for_sig < threshold) & (df["log2fc"] < -log2fc), "significance"] = "downregulated"

    df["significance"] = pd.Categorical(
        df["significance"],
        categories=["upregulated", "downregulated", "not significant", "not comparable"],
        ordered=True,
    )

    # group labels for plotting annotation
    df.attrs["group1_label"] = group1_label
    df.attrs["group2_label"] = group2_label
    if method == "limma":
        df.attrs["limma"] = {k: lim[k] for k in ("s2_prior", "df_prior", "estimator")}

    return df

def get_pca_importance(
    model: dict[str, Any] | PCA,
    initial_feature_names: list[str],
    n: int = 1,
) -> pd.DataFrame:
    """
    Identify the most important features for each principal component.

    This function ranks features by their absolute PCA loading values and
    extracts the top contributors for each principal component.

    Args:
        model (sklearn.decomposition.PCA or dict): Either a fitted PCA model
            from scikit-learn, or a dictionary with key `"PCs"`
            (array-like, shape: `(n_components, n_features)`).
        initial_feature_names (list of str): Names of the features, typically
            `adata.var_names`.
        n (int): Number of top features to return per principal component
            (default = 1).

    Returns:
        df (pandas.DataFrame): DataFrame with one row per principal component,
        listing the top contributing features.

    Example:
        Retrieve the top 5 features contributing to each PC:
            ```python
            from scpviz import utils as scutils
            pdata.pca(n_components=5)
            df = scutils.get_pca_importance(
                pdata.prot.uns['pca'],
                pdata.prot.var_names,
                n=5
            )
            ```
    """

    if isinstance(model, dict):
        pcs = np.asarray(model["PCs"])  # shape: n_components x n_features
    else:
        pcs = np.asarray(model.components_)  # shape: n_components x n_features

    n_pcs = pcs.shape[0]

    most_important = [
        np.abs(pcs[i]).argsort()[-n:][::-1] for i in range(n_pcs)
    ]
    most_important_names = [
        [initial_feature_names[idx] for idx in row] for row in most_important
    ]

    result = {
        f"PC{i + 1}": most_important_names[i] for i in range(n_pcs)
    }
    df = pd.DataFrame(result.items(), columns=["Principal Component", "Top Features"])
    return df
    
def get_protein_clusters(
    pdata: pAnnData,
    on: str = "prot",
    layer: str = "X",
    t: int = 5,
    criterion: str = "maxclust",
) -> dict[Any, list[str]] | None:
    """
    Retrieve hierarchical clusters of proteins from stored linkage.

    This function uses linkage information stored in `pdata.stats` to
    partition proteins into clusters.

    Args:
        pdata (pAnnData): Input object containing `.stats` with clustering results.
        on (str): Data level to use, `"prot"` (default) or `"pep"`.
        layer (str): Data layer name used when the linkage was computed (default = `"X"`).
        t (int or float): Number of clusters (if `criterion="maxclust"`) or distance
            threshold for clustering.
        criterion (str): Clustering criterion passed to `scipy.cluster.hierarchy.fcluster`,
            e.g. `"maxclust"` or `"distance"`.

    Returns:
        clusters (dict): Mapping of `cluster_id → list of proteins`.
        None: If no linkage is found in `pdata.stats`.

    Note:
        Requires that a clustermap has been previously computed and linkage
        stored under `pdata.stats[f"{on}_{layer}_clustermap"]`.

    Related Functions:
        - plot_clustermap: Generates clustered heatmaps and stores linkage.
    """
    from scipy.cluster.hierarchy import fcluster
    
    key = f"{on}_{layer}_clustermap"
    stats = pdata.stats.get(key)
    if not stats or "row_linkage" not in stats:
        print(f"No linkage found for {key} in pdata.stats.")
        return None

    linkage = stats["row_linkage"]
    labels = fcluster(linkage, t=t, criterion=criterion)
    order = stats["row_order"]

    from collections import defaultdict
    clusters = defaultdict(list)
    for label, prot in zip(labels, order):
        clusters[label].append(prot)

    return dict(clusters)


def correlation_linkage(
    X: np.ndarray,
    method: str = "pearson",
    linkage_method: str = "average",
    optimal_ordering: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute a hierarchical clustering linkage matrix using correlation distance.

    Distance is defined as ``1 - correlation(x, y)`` for each pair of rows in ``X``.
    Rows are typically feature profiles across samples (e.g. z-scored protein
    abundance). Aggregate to group means before calling if per-cell relationships
    are not the intent.

    Args:
        X: Array of shape ``(n_rows, n_features)``. Each row is a profile to
            compare pairwise. Must not contain NaN (impute upstream).
        method: Correlation method, either ``"pearson"`` or ``"spearman"``.
            Spearman is Pearson correlation on rank-transformed rows (ties via
            average rank).
        linkage_method: Linkage rule passed to ``scipy.cluster.hierarchy.linkage``.
            Defaults to ``"average"`` (UPGMA).
        optimal_ordering: If True, reorders the linkage so adjacent leaves are as
            similar as possible (display only; does not change cluster membership).

    Returns:
        A tuple of:

        - ``Z``: ``(n_rows - 1, 4)`` linkage matrix for ``dendrogram()``.
        - ``condensed_dist``: Condensed pairwise distance vector used to build ``Z``.

    Raises:
        ValueError: If ``method`` is invalid, or any row of ``X`` has zero variance
            (correlation undefined).

    Note:
        Uses signed ``1 - r``, not ``1 - |r|`` — anti-correlated profiles are treated
        as dissimilar.

    Example:
        Compute linkage for group-averaged profiles:
            ```python
            from scpviz.utils import correlation_linkage
            from scipy.cluster.hierarchy import dendrogram

            Z, dist = correlation_linkage(group_means, method="pearson")
            dendrogram(Z, labels=group_labels)
            ```
    """
    from scipy.cluster.hierarchy import linkage
    from scipy.spatial.distance import pdist
    from scipy.stats import rankdata

    if method not in ("pearson", "spearman"):
        raise ValueError(f"method must be 'pearson' or 'spearman', got {method!r}")

    X = np.asarray(X, dtype=float)
    row_var = X.var(axis=1)
    if np.any(row_var == 0):
        bad_rows = np.where(row_var == 0)[0].tolist()
        raise ValueError(
            f"Rows {bad_rows} have zero variance; correlation is undefined"
        )

    if method == "spearman":
        X = np.apply_along_axis(rankdata, axis=1, arr=X)

    # pdist 'correlation' metric computes 1 - Pearson r directly
    condensed_dist = pdist(X, metric="correlation")
    Z = linkage(
        condensed_dist, method=linkage_method, optimal_ordering=optimal_ordering
    )
    return Z, condensed_dist
