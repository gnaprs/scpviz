import pandas as pd
import numpy as np
import pytest
import scipy
import warnings

from scpviz import utils
from anndata import AnnData
import scpviz.setup

scpviz.setup.GLOBAL_DEBUG = True
print(utils._setup.GLOBAL_DEBUG)

@pytest.fixture
def adata_example():
    obs = pd.DataFrame({
        "cellline": ["A", "A", "B", "B"],
        "treatment": ["ctl", "drug", "ctl", "drug"],
        "file_quant": [1, 2, 3, 4]   # to trigger the "_quant" logic
    })
    X = np.random.rand(4, 5)
    return AnnData(X=X, obs=obs)

@pytest.fixture
def adata_gene():
    obs = pd.DataFrame({
        "cellline": ["A", "B", "C"],
        "treatment": ["ctl", "ctl", "drug"]
    })
    var = pd.DataFrame({
        "Genes": ["G1", "G2", "G3"]
    }, index=["P1", "P2", "P3"])
    X = np.array([[1, 10, 100],
                  [2, 20, 200],
                  [3, 30, 300]])
    adata = AnnData(X=X, obs=obs, var=var)
    return adata

@pytest.fixture
def adata_duplicate_gene():
    """Two isoforms share Genes='GAPDH'; ACTB is unique (controlled duplicate-gene fixture)."""
    obs = pd.DataFrame({"cellline": ["A", "B"]})
    var = pd.DataFrame({"Genes": ["GAPDH", "GAPDH", "ACTB"]}, index=["P1", "P2", "P3"])
    X = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    return AnnData(X=X, obs=obs, var=var)

# --- utility tests
def test_parse_filename_index_success():
    idx = ["20250101_A_123_10um_mouse_ctx_A1", "20250102_B_456_20um_mouse_snpc_B7", ]
    df = pd.DataFrame({"value": [1, 2]}, index=idx)
    obs_columns = [
        "date",
        "gradient",
        "sample_id",
        "size",
        "organism",
        "region",
        "well",
    ]

    out = utils.parse_filename_index(df, obs_columns, delimiter="_")

    # Ensure metadata columns exist
    for col in obs_columns:
        assert col in out.columns

    # Check correct parsing for first row
    assert out.loc[idx[0], "date"] == "20250101"
    assert out.loc[idx[0], "gradient"] == "A"
    assert out.loc[idx[0], "sample_id"] == "123"
    assert out.loc[idx[0], "size"] == "10um"
    assert out.loc[idx[0], "organism"] == "mouse"
    assert out.loc[idx[0], "region"] == "ctx"
    assert out.loc[idx[0], "well"] == "A1"

def test_parse_filename_index_wrong_parts_raises():
    # Filename with fewer parts
    idx = ["20250101_A_123_mouse"]
    df = pd.DataFrame({"value": [1]}, index=idx)
    obs_columns = ["date", "gradient", "sample_id", "organism", "region"]

    with pytest.raises(ValueError) as excinfo:
        utils.parse_filename_index(df, obs_columns, delimiter="_")

    msg = str(excinfo.value)
    assert "Expected 5 parts" in msg
    assert "but got 4" in msg
    assert "20250101_A_123_mouse" in msg

def test_parse_filename_index_condition_subset_only():
    idx = ["20250101_A_123_10um_mouse_ctx_A1", "20250102_B_456_20um_mouse_snpc_B7",]

    df = pd.DataFrame({"value": [1, 2], "parsingType": ["keep", "skip"]}, index=idx)

    obs_columns = [
        "date",
        "gradient",
        "sample_id",
        "size",
        "organism",
        "region",
        "well",
    ]

    out = utils.parse_filename_index(
        df,
        obs_columns,
        delimiter="_",
        condition='parsingType == "keep"',
    )

    # First row parsed
    assert out.loc[idx[0], "date"] == "20250101"
    assert out.loc[idx[0], "gradient"] == "A"

    # Second row untouched (all new columns should remain NaN)
    for col in obs_columns:
        if col != "date":  # date is parsed only for masked rows
            assert pd.isna(out.loc[idx[1], col])

def test_parse_filename_index_empty_mask_raises():
    idx = ["20250101_A_123_10um_mouse_ctx_A1"]

    df = pd.DataFrame({"value": [1], "parsingType": ["nope"]}, index=idx)

    obs_columns = [
        "date",
        "gradient",
        "sample_id",
        "size",
        "organism",
        "region",
        "well",
    ]

    with pytest.raises(ValueError) as excinfo:
        utils.parse_filename_index(
            df,
            obs_columns,
            delimiter="_",
            condition='parsingType == "keep"',  # no rows match
        )

    msg = str(excinfo.value)
    assert "selected 0 rows" in msg
    assert "parsingType == \"keep\"" in msg

def test_parse_filename_index_mask_alignment_after_shuffle():
    idx = ["20250101_A_123_10um_mouse_ctx_A1", "20250102_B_456_20um_mouse_snpc_B7",]

    df = pd.DataFrame({"value": [1, 2], "parsingType": ["keep", "keep"]}, index=idx,)

    # Shuffle rows to disturb index order (common real-world scenario)
    df_shuffled = df.sample(frac=1, random_state=42)

    obs_columns = [
        "date",
        "gradient",
        "sample_id",
        "size",
        "organism",
        "region",
        "well",
    ]

    out = utils.parse_filename_index(
        df_shuffled,
        obs_columns,
        delimiter="_",
        condition='parsingType == "keep"',
    )

    # Must correctly parse each filename according to its label, *not* position
    for name in idx:
        assert out.loc[name, "date"] == name.split("_")[0]

def test_parse_filename_index_invalid_condition_syntax():
    idx = ["20250101_A_123_10um_mouse_ctx_A1"]
    df = pd.DataFrame({"value": [1]}, index=idx)

    obs_columns = ["date", "gradient", "sample_id", "size", "organism", "region", "well"]

    # invalid syntax: missing quote, invalid operator
    with pytest.raises(ValueError) as excinfo:
        utils.parse_filename_index(
            df, obs_columns, condition="parsingType === 5"   # invalid Python syntax
        )

    msg = str(excinfo.value)
    assert "Invalid condition" in msg
    assert "parsingType === 5" in msg

def test_parse_filename_index_condition_not_boolean():
    idx = ["20250101_A_123_10um_mouse_ctx_A1"]
    df = pd.DataFrame({"value": [1]}, index=idx)

    obs_columns = ["date", "gradient", "sample_id", "size", "organism", "region", "well"]

    with pytest.raises(ValueError) as excinfo:
        utils.parse_filename_index(
            df,
            obs_columns,
            condition="value + 1"  # valid syntax, wrong dtype
        )

    msg = str(excinfo.value)
    assert "did not evaluate to a boolean mask" in msg

def test_parse_filename_index_creates_missing_columns_only():
    idx = ["20250101_A_123", "20250102_B_456",]

    df = pd.DataFrame(
            {"value": [1, 2],
            "date": ["PREEXISTING_1", "PREEXISTING_2"]},   # existing column to test non-overwrite
        index=idx,)

    obs_columns = ["date", "gradient", "sample_id"]  # 3 columns expected from split

    out = utils.parse_filename_index(df, obs_columns, delimiter="_")

    assert "date" in out.columns
    assert out.loc[idx[0], "date"] == "20250101"
    assert out.loc[idx[1], "date"] == "20250102"
    assert "gradient" in out.columns
    assert "sample_id" in out.columns
    assert out.loc[idx[0], "gradient"] == "A"
    assert out.loc[idx[0], "sample_id"] == "123"
    assert out.loc[idx[1], "gradient"] == "B"
    assert out.loc[idx[1], "sample_id"] == "456"

# data processing functions
# get class_list()
def test_get_classlist_single_column(adata_example):
    result = utils.get_classlist(adata_example, classes="cellline")
    assert set(result) == {"A", "B"}

def test_get_classlist_multiple_columns(adata_example):
    result = utils.get_classlist(adata_example, classes=["cellline", "treatment"])
    expected = {"A_ctl", "A_drug", "B_ctl", "B_drug"}
    assert set(result) == expected

def test_get_classlist_none_uses_pre_quant_columns(adata_example):
    result = utils.get_classlist(adata_example, classes=None)
    # Should join cellline and treatment before hitting _quant
    assert set(result) == {"A_ctl", "A_drug", "B_ctl", "B_drug"}

def test_get_classlist_with_valid_order(adata_example):
    order = ["B", "A"]
    result = utils.get_classlist(adata_example, classes="cellline", order=order)
    assert result == order

def test_get_classlist_invalid_column_raises(adata_example):
    with pytest.raises(ValueError, match="not a column"):
        utils.get_classlist(adata_example, classes="nonexistent")

def test_get_classlist_invalid_order_raises(adata_example, capsys):
    order = ["A", "C"]  # 'C' not in actual classes
    with pytest.raises(ValueError, match="does not match"):
        utils.get_classlist(adata_example, classes="cellline", order=order)
    captured = capsys.readouterr().out
    assert "Missing elements" in captured or "Extra elements" in captured

def test_get_classlist_invalid_type_raises(adata_example):
    with pytest.raises(ValueError, match="Must be None, a string or a list"):
        utils.get_classlist(adata_example, classes={"weird": "dict"})

def test_get_classlist_single_element_list_equivalent(adata_example):
    res1 = utils.get_classlist(adata_example, classes="cellline")
    res2 = utils.get_classlist(adata_example, classes=["cellline"])
    assert set(res1) == set(res2)

def test_format_log_prefix_invalid_level_raises():
    """Ensure ValueError is raised for an unknown log level."""
    with pytest.raises(ValueError, match="Unknown log level"):
        utils.format_log_prefix("notalevel")

def test_get_samplenames_single_column(adata_example):
    """Return values from one column as list of strings."""
    result = utils.get_samplenames(adata_example, "cellline")
    assert result == adata_example.obs["cellline"].tolist()

def test_get_samplenames_multiple_columns(adata_example):
    """Combine multiple columns per row, separated by comma+space."""
    result = utils.get_samplenames(adata_example, ["cellline", "treatment"])
    expected = [
        f"{row.cellline}, {row.treatment}" for _, row in adata_example.obs.iterrows()
    ]
    assert result == expected

@pytest.mark.parametrize("classes", ["nope", ["cellline", "nope"]])
def test_get_samplenames_missing_column_raises_keyerror(adata_example, classes):
    with pytest.raises(KeyError, match="not found in .obs"):
        utils.get_samplenames(adata_example, classes)

def test_get_samplenames_none_returns_none(adata_example):
    """Return None if classes=None."""
    result = utils.get_samplenames(adata_example, None)
    assert result is None

def test_get_samplenames_invalid_type_raises(adata_example):
    """Raise ValueError for unsupported input types."""
    with pytest.raises(ValueError, match="Invalid input for 'classes'"):
        utils.get_samplenames(adata_example, classes=123)

def test_get_adata_layer_returns_X_dense(adata_example):
    """Return .X as dense numpy array when layer='X'."""
    result = utils.get_adata_layer(adata_example, "X")
    assert isinstance(result, np.ndarray)
    assert np.allclose(result, adata_example.X)

def test_get_adata_layer_returns_specific_layer_dense(adata_example):
    """Return dense matrix from a named layer."""
    adata_example.layers["X_norm"] = scipy.sparse.csr_matrix(adata_example.X)
    result = utils.get_adata_layer(adata_example, "X_norm")
    assert isinstance(result, np.ndarray)
    assert np.allclose(result, adata_example.X)

def test_get_adata_layer_invalid_key_raises(adata_example):
    """Raise ValueError when layer key not found."""
    with pytest.raises(ValueError, match="not found"):
        utils.get_adata_layer(adata_example, "nonexistent")

def test_get_abundance_from_adata_basic(adata_gene):
    df = utils._get_abundance_from_adata(adata_gene)
    # Expected columns
    expected_cols = {"cell", "accession", "abundance", "gene", "x_label_name", "class", "log2_abundance"}
    assert expected_cols.issubset(df.columns)
    # Expected number of rows = n_obs * n_vars
    assert len(df) == adata_gene.n_obs * adata_gene.n_vars

def test_get_abundance_with_classes_str(adata_gene):
    df = utils._get_abundance_from_adata(adata_gene, classes="cellline")
    assert "class" in df.columns
    assert set(df["class"]) == set(adata_gene.obs["cellline"])

def test_get_abundance_with_classes_list(adata_gene):
    df = utils._get_abundance_from_adata(adata_gene, classes=["cellline", "treatment"])
    # Should combine values with underscore
    assert all("_" in c for c in df["class"].unique())

def test_get_abundance_no_log(adata_gene):
    df = utils._get_abundance_from_adata(adata_gene, log=False)
    assert "log2_abundance" not in df.columns

def test_get_abundance_x_label_accession(adata_gene):
    df = utils._get_abundance_from_adata(adata_gene, x_label="accession")
    assert (df["x_label_name"] == df["accession"]).all()

def test_get_abundance_with_namelist(monkeypatch, adata_gene):
    # Mock resolve_accessions to avoid external dependency
    monkeypatch.setattr(utils, "resolve_accessions", lambda ad, n, gene_col=None: ["P1"])
    df = utils._get_abundance_from_adata(adata_gene, namelist=["G1"])
    assert set(df["accession"]) == {"P1"}

class DummyPDataAbundance:
    def __init__(self):
        self.called = False
    def get_abundance(self, *a, **kw):
        self.called = True
        return "pdata_path"

def test_get_abundance_dispatches_to_pdata():
    pdata = DummyPDataAbundance()
    result = utils.get_abundance(pdata)
    assert result == "pdata_path"
    assert pdata.called

def test_get_abundance_falls_back_to_adata(adata_gene, monkeypatch):
    called = {}
    def mock_get_abundance_from_adata(adata, *a, **kw):
        called["yes"] = True
        return "adata_path"
    monkeypatch.setattr(utils, "_get_abundance_from_adata", mock_get_abundance_from_adata)
    result = utils.get_abundance(adata_gene)
    assert result == "adata_path"
    assert called["yes"]

def test_format_class_filter_multi_class_loose():
    result = utils.format_class_filter(["cellline", "treatment"], ["AS", "kd"])
    expected = {'cellline': 'AS', 'treatment': 'kd'}
    assert result == expected

def test_format_class_filter_multi_class_exact_str():
    result = utils.format_class_filter(["cellline", "treatment"], "AS_kd", exact_cases=True)
    expected = [{'cellline': 'AS', 'treatment': 'kd'}]
    assert result == expected

def test_format_class_filter_multi_class_exact_list_strs():
    result = utils.format_class_filter(["cellline", "treatment"], ["AS_kd", "BE_sc"], exact_cases=True)
    expected = [
        {'cellline': 'AS', 'treatment': 'kd'},
        {'cellline': 'BE', 'treatment': 'sc'}
    ]
    assert result == expected

def test_format_class_filter_mismatched_length_raises():
    with pytest.raises(ValueError, match="must match the number of classes"):
        utils.format_class_filter(["cellline", "treatment"], ["AS"], exact_cases=True)

    with pytest.raises(ValueError, match="must align with the number of classes"):
        utils.format_class_filter(["cellline", "treatment"], ["AS"], exact_cases=False)

def test_format_class_filter_invalid_classes_input():
    with pytest.raises(ValueError, match="Invalid input: `classes`"):
        utils.format_class_filter(None, "kd")

def test_resolve_accessions_by_accession(adata_gene):
    result = utils.resolve_accessions(adata_gene, ["P1", "P3"])
    assert result == ["P1", "P3"]

def test_resolve_accessions_by_gene(adata_gene):
    result = utils.resolve_accessions(adata_gene, ["G2"])
    assert result == ["P2"]

def test_resolve_accessions_with_gene_map(adata_gene):
    gene_map = {"custom": "P3"}
    result = utils.resolve_accessions(adata_gene, ["custom"], gene_map=gene_map)
    assert result == ["P3"]

def test_resolve_accessions_with_unmatched(adata_gene, capsys):
    result = utils.resolve_accessions(adata_gene, ["P1", "UnknownGene"])
    captured = capsys.readouterr().out
    assert "UnknownGene" in captured
    assert result == ["P1"]

def test_resolve_accessions_no_valid_names_raises(adata_gene):
    with pytest.raises(ValueError, match="No valid names"):
        utils.resolve_accessions(adata_gene, ["XYZ", "ABC"])

def test_resolve_accessions_empty_namelist(adata_gene):
    result = utils.resolve_accessions(adata_gene, [])
    assert result is None

def test_resolve_accessions_with_pdata(pdata):
    """Integration test: resolve a known gene or accession from real pdata."""
    adata = pdata.prot
    gene_col = "Genes" if "Genes" in adata.var.columns else adata.var.columns[0]
    first_gene = adata.var[gene_col].dropna().iloc[0]
    result = utils.resolve_accessions(adata, [first_gene])
    assert isinstance(result, list)
    assert len(result) == 1
    assert result[0] in adata.var_names

def test_resolve_accessions_all_matches_false_duplicate_gene(adata_duplicate_gene):
    result = utils.resolve_accessions(adata_duplicate_gene, ["GAPDH"], all_matches=False)
    assert result == ["P2"]

def test_resolve_accessions_all_matches_true_duplicate_gene(adata_duplicate_gene):
    result = utils.resolve_accessions(adata_duplicate_gene, ["GAPDH"], all_matches=True)
    assert result == ["P1", "P2"]

def test_resolve_accessions_all_matches_info_message(adata_duplicate_gene, capsys):
    utils.resolve_accessions(adata_duplicate_gene, ["GAPDH"], all_matches=True)
    out = capsys.readouterr().out
    assert "[INFO]" in out
    assert "multiple accessions" in out
    assert "P1" in out and "P2" in out

def test_resolve_accessions_on_empty_return(adata_duplicate_gene):
    result = utils.resolve_accessions(
        adata_duplicate_gene, ["NOT_A_GENE"], on_empty="return"
    )
    assert result == []

def test_resolve_accessions_all_matches_accession_unchanged(adata_duplicate_gene):
    for all_matches in (False, True):
        result = utils.resolve_accessions(
            adata_duplicate_gene, ["P3"], all_matches=all_matches
        )
        assert result == ["P3"]

def test_get_abundance_from_adata_all_matches_expands_isoforms(adata_duplicate_gene):
    df_default = utils._get_abundance_from_adata(
        adata_duplicate_gene, namelist=["GAPDH"], log=False
    )
    df_all = utils._get_abundance_from_adata(
        adata_duplicate_gene, namelist=["GAPDH"], log=False, all_matches=True
    )
    assert set(df_default["accession"]) == {"P2"}
    assert set(df_all["accession"]) == {"P1", "P2"}
    assert len(df_all) == len(df_default) * 2

def test_get_upset_contents_returns_dataframe(monkeypatch, pdata):
    """Test that get_upset_contents returns UpSet-compatible DataFrame."""
    # Mock get_classlist → 2 sample groups
    monkeypatch.setattr(utils, "get_classlist", lambda adata, classes: ["A", "B"])

    # Mock resolve_class_filter → return small adata-like object with .X and .var_names
    class DummyAdata:
        X = scipy.sparse.csr_matrix([[1, 0, np.nan], [2, 0, 3]])
        var_names = np.array(["P1", "P2", "P3"])
    monkeypatch.setattr(utils, "resolve_class_filter", lambda adata, c, v, debug=True: DummyAdata())

    # Mock upsetplot.from_contents
    dummy_df = pd.DataFrame({"A": [1, 0], "B": [0, 1]})
    monkeypatch.setattr(utils.upsetplot, "from_contents", lambda d: dummy_df)

    result = utils.get_upset_contents(pdata, classes="cellline", on="protein", upsetForm=True)
    assert isinstance(result, pd.DataFrame)
    assert result.equals(dummy_df)

def test_get_upset_contents_returns_dict(monkeypatch, pdata):
    """Return dictionary when upsetForm=False."""
    monkeypatch.setattr(utils, "get_classlist", lambda adata, classes: ["X"])
    monkeypatch.setattr(utils, "resolve_class_filter", lambda adata, c, v, debug=True: pdata.prot)

    result = utils.get_upset_contents(pdata, classes="cellline", upsetForm=False)
    assert isinstance(result, dict)
    assert "X" in result
    assert isinstance(result["X"], list)

def test_get_upset_contents_invalid_on_raises(pdata):
    """Raise ValueError for invalid 'on' argument."""
    with pytest.raises(ValueError, match="Invalid value for 'on'"):
        utils.get_upset_contents(pdata, classes="cellline", on="invalid")

def test_get_upset_contents_single_class_list(monkeypatch, pdata):
    """Handle single-element class list gracefully."""
    monkeypatch.setattr(utils, "get_classlist", lambda adata, classes: ["C1"])
    monkeypatch.setattr(utils, "resolve_class_filter", lambda adata, c, v, debug=True: pdata.prot)
    monkeypatch.setattr(utils.upsetplot, "from_contents", lambda d: pd.DataFrame())

    result = utils.get_upset_contents(pdata, classes=["cellline"], upsetForm=True)
    assert isinstance(result, pd.DataFrame)

def test_get_upset_contents_integration_small(pdata):
    """Run real get_upset_contents() on small pdata to ensure it executes."""
    df = utils.get_upset_contents(pdata, classes="cellline", upsetForm=True)
    assert isinstance(df, pd.DataFrame)
    assert not df.empty

def test_get_upset_query_returns_dataframe(monkeypatch):
    dummy_query_result = type("DummyQuery", (), {
        "data": {"id": np.array(["P12345", "Q67890"])}
    })()
    monkeypatch.setattr(utils.upsetplot, "query", lambda c, present, absent: dummy_query_result)
    monkeypatch.setattr(utils, "get_uniprot_fields",
                        lambda ids, verbose=False: pd.DataFrame({"Accession": ids}))
    result = utils.get_upset_query(
        pd.DataFrame(), present=["A"], absent=["B"], fetch_uniprot=True, verbose=False
    )
    assert isinstance(result, pd.DataFrame)
    assert set(result["Accession"]) == {"P12345", "Q67890"}

def test_get_upset_query_handles_empty(monkeypatch, capsys):
    """Handle case where no proteins are found."""
    # Mock return structure of upsetplot.query
    dummy_query_result = type("DummyQuery", (), {"data": {"id": np.array([])}})()
    monkeypatch.setattr(utils.upsetplot, "query", lambda c, present, absent: dummy_query_result)
    
    # Mock get_uniprot_fields to return an empty DataFrame
    monkeypatch.setattr(utils, "get_uniprot_fields", lambda ids, verbose=False: pd.DataFrame())
    
    # Run
    result = utils.get_upset_query(
        pd.DataFrame(), present=["X"], absent=["Y"], fetch_uniprot=True
    )
    captured = capsys.readouterr()
    assert "Getting UpSet query" in captured.out
    assert "No features matched" in captured.out

    assert isinstance(result, pd.DataFrame)
    assert result.empty

def test_get_upset_query_passes_verbose_flag(monkeypatch):
    called = {}

    # Mock upsetplot.query to return .data["id"] as np.array
    dummy_query_result = type("DummyQuery", (), {"data": {"id": np.array(["A1"])}})()
    monkeypatch.setattr(utils.upsetplot, "query", lambda *a, **k: dummy_query_result)

    # Mock get_uniprot_fields to capture arguments
    def mock_get_uniprot_fields(ids, verbose=False):
        called["ids"] = ids
        called["verbose"] = verbose
        return pd.DataFrame({"Accession": ids})
    monkeypatch.setattr(utils, "get_uniprot_fields", mock_get_uniprot_fields)

    # Default verbose=True is forwarded to UniProt
    utils.get_upset_query(
        pd.DataFrame(), present=["A"], absent=["B"], fetch_uniprot=True
    )
    assert called["verbose"] is True
    assert called["ids"] == ["A1"]

    # Explicit verbose=False is also forwarded
    utils.get_upset_query(
        pd.DataFrame(), present=["A"], absent=["B"], fetch_uniprot=True, verbose=False
    )
    assert called["verbose"] is False

def test_get_upset_query_skips_uniprot_when_fetch_false(monkeypatch, pdata):
    """fetch_uniprot=False should not call get_uniprot_fields."""
    accessions = pdata.prot.var_names[:2].tolist()
    dummy_query_result = type("DummyQuery", (), {
        "data": {"id": np.array(accessions)}
    })()
    monkeypatch.setattr(utils.upsetplot, "query", lambda c, present, absent: dummy_query_result)

    called = {"uniprot": False}

    def fail_uniprot(*args, **kwargs):
        called["uniprot"] = True
        raise AssertionError("get_uniprot_fields should not be called")

    monkeypatch.setattr(utils, "get_uniprot_fields", fail_uniprot)

    result = utils.get_upset_query(
        pd.DataFrame(),
        present=["A"],
        absent=["B"],
        fetch_uniprot=False,
        pdata=pdata,
        verbose=False,
    )

    assert not called["uniprot"]
    assert list(result.columns) == ["accession", "gene_primary"]
    assert result["accession"].tolist() == accessions
    assert result["gene_primary"].notna().all()

def test_get_upset_query_fetch_false_verbose_messages(monkeypatch, pdata, capsys):
    """fetch_uniprot=False prints header, branch info, and result lines."""
    accessions = pdata.prot.var_names[:2].tolist()
    dummy_query_result = type("DummyQuery", (), {
        "data": {"id": np.array(accessions)}
    })()
    monkeypatch.setattr(utils.upsetplot, "query", lambda c, present, absent: dummy_query_result)

    result = utils.get_upset_query(
        pd.DataFrame(),
        present=["A"],
        absent=["B"],
        fetch_uniprot=False,
        pdata=pdata,
        verbose=True,
    )
    captured = capsys.readouterr()
    assert "Getting UpSet query" in captured.out
    assert "Building mark_df" in captured.out
    assert "Built query DataFrame" in captured.out
    assert len(result) == 2

def test_get_upset_query_fetch_false_warns_missing_genes(monkeypatch, pdata):
    """fetch_uniprot=False should warn when some gene names are missing."""
    acc_with_gene = pdata.prot.var_names[0]
    acc_missing_gene = pdata.prot.var_names[1]
    pdata.prot.var.at[acc_missing_gene, "Genes"] = pd.NA

    dummy_query_result = type("DummyQuery", (), {
        "data": {"id": np.array([acc_with_gene, acc_missing_gene])}
    })()
    monkeypatch.setattr(utils.upsetplot, "query", lambda c, present, absent: dummy_query_result)

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        result = utils.get_upset_query(
            pd.DataFrame(),
            present=["A"],
            absent=["B"],
            fetch_uniprot=False,
            pdata=pdata,
            verbose=False,
        )

    assert "missing gene names" in str(w[-1].message).lower()
    assert pd.isna(result.loc[result["accession"] == acc_missing_gene, "gene_primary"].iloc[0])

def test_get_upset_query_fetch_false_requires_pdata(monkeypatch):
    dummy_query_result = type("DummyQuery", (), {
        "data": {"id": np.array(["P1"])}
    })()
    monkeypatch.setattr(utils.upsetplot, "query", lambda c, present, absent: dummy_query_result)

    with pytest.raises(ValueError, match="pdata is required"):
        utils.get_upset_query(
            pd.DataFrame(),
            present=["A"],
            absent=["B"],
            fetch_uniprot=False,
            verbose=False,
        )

# test de_reporting helpers
from scpviz.utils import de_reporting

def test_format_de_group_label_default_is_dict_repr_list():
    assert de_reporting.format_de_group_label({"region": "Cortex"}) == "[{'region': 'Cortex'}]"
    assert de_reporting.format_de_group_label(
        [{"cellline": "BE", "treatment": "kd"}]
    ) == "[{'cellline': 'BE', 'treatment': 'kd'}]"
    assert de_reporting.format_de_group_label(
        {"cellline": "BE", "treatment": "kd"}, style="values"
    ) == "BE_kd"
    assert de_reporting.format_de_group_label(
        {"cellline": "BE", "treatment": "kd"}, style="slash"
    ) == "BE/kd"

def test_format_de_comparison_label():
    assert de_reporting.format_de_comparison_label(
        {"region": "Cortex"}, {"region": "SNpc"}
    ) == "[{'region': 'Cortex'}] vs [{'region': 'SNpc'}]"
    assert de_reporting.format_de_comparison_label(
        {"region": "Cortex"}, {"region": "SNpc"}, style="values"
    ) == "Cortex vs SNpc"

def test_format_parsed_group_label_unwraps_dict_repr():
    assert de_reporting.format_parsed_group_label("[{'region': 'Cortex'}]") == "Cortex"
    assert de_reporting.format_parsed_group_label("Cortex") == "Cortex"
    assert de_reporting.format_parsed_group_label(
        "[{'cellline': 'BE', 'treatment': 'kd'}]"
    ) == "BE/kd"

def test_parse_contrast_label():
    assert de_reporting.parse_contrast_label("Cortex vs SNpc") == ("Cortex", "SNpc")
    assert de_reporting.parse_contrast_label("no_separator") is None

def test_format_de_column_hint():
    assert "etc." in de_reporting.format_de_column_hint(correct_fdr=False)
    assert "adj_p_value" in de_reporting.format_de_column_hint(correct_fdr=True)
    mixed_hint = de_reporting.format_de_column_hint(
        correct_fdr=True,
        extra_cols=("contrast", "de_method"),
    )
    assert "contrast" in mixed_hint
    assert "etc." not in mixed_hint

# test de_adata()

@pytest.mark.parametrize("fold_change_mode", ["mean", "pairwise_median"])
@pytest.mark.parametrize("test", ["ttest", "mannwhitneyu", "wilcoxon"])
def test_de_adata_passes_on_valid_inputs(pdata, fold_change_mode, test):
    df = utils.de_adata(pdata.prot, values=[
            {"cellline": "BE", "treatment": "kd"},
            {"cellline": "AS", "treatment": "sc"}
        ],
        method=test, fold_change_mode=fold_change_mode)
    assert isinstance(df, pd.DataFrame)
    assert "p_value" in df.columns
    assert "adj_p_value" not in df.columns
    assert "log2fc" in df.columns
    assert "[{'cellline': 'BE', 'treatment': 'kd'}]" in df.columns
    assert "[{'cellline': 'AS', 'treatment': 'sc'}]" in df.columns

def test_de_adata_raises_on_invalid_foldchange(pdata):
    with pytest.raises(ValueError, match="Unsupported fold_change_mode"):
        utils.de_adata(pdata.prot,
            values=[
                {"cellline": "BE"},
                {"cellline": "AS"}
            ],
            fold_change_mode="bogus"
        )

def test_de_adata_raises_on_single_class(pdata):
    with pytest.raises(ValueError, match="two distinct groups"):
        utils.de_adata(pdata.prot, values=[{"cellline": "BE"}, {"cellline": "BE"}]) 

def test_de_adata_raises_when_values_missing(pdata):
    with pytest.raises(ValueError, match="Please supply"):
        utils.de_adata(pdata.prot, values=None)

def test_de_adata_raises_when_not_two_groups(pdata):
    with pytest.raises(ValueError, match="exactly two"):
        utils.de_adata(pdata.prot, values=[{"cellline":"A"}])

def test_de_adata_legacy_requires_class_type(pdata):
    with pytest.raises(ValueError, match="class_type must be provided"):
        utils.de_adata(
            pdata.prot,
            values=[["A"], ["B"]]   # legacy lists
        )

def test_de_adata_legacy_length_mismatch(pdata):
    with pytest.raises(ValueError, match="Length mismatch"):
        utils.de_adata(
            pdata.prot,
            values=[["A"], ["B","C"]],
            class_type=["cellline","treatment"]
        )

def test_de_adata_group_with_zero_samples(pdata):
    with pytest.raises(ValueError, match="zero samples"):
        utils.de_adata(
            pdata.prot,
            values=[{"cellline":"NONEXIST"}, {"cellline":"AS"}]
        )

def test_de_adata_missing_layer_raises(pdata):
    with pytest.raises(KeyError, match="not found"):
        utils.de_adata(
            pdata.prot,
            values=[{"cellline":"BE"}, {"cellline":"AS"}],
            layer="nonexistent_layer"
        )

def test_de_adata_unlog_branch(pdata):
    df = utils.de_adata(
        adata=pdata.prot,
        values=[{"cellline":"BE"}, {"cellline":"AS"}],
        data_is_log=True,
        log_base=2.0,
        pseudocount=1.0,
    )
    assert "log2fc" in df

def test_de_adata_gene_col_missing(pdata):
    with pytest.raises(KeyError, match="gene_col"):
        utils.de_adata(
            pdata.prot,
            values=[{"cellline":"BE"}, {"cellline":"AS"}],
            gene_col="NONEXISTENT"
        )

def test_de_adata_gene_col_none_fallbacks(pdata):
    df = utils.de_adata(
        pdata.prot,
        values=[{"cellline":"BE"}, {"cellline":"AS"}],
        gene_col=None
    )
    assert "Genes" in df.columns

def test_bh_adjust_pvalues_known_values():
    pvals = np.array([0.01, 0.04, 0.03, 0.005])
    # BH on sorted p: 0.005->0.02, 0.01->0.02, 0.03->0.04, 0.04->0.04
    expected = np.array([0.02, 0.04, 0.04, 0.02])
    result = utils.bh_adjust_pvalues(pvals)
    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-12)

    single = utils.bh_adjust_pvalues([0.03])
    np.testing.assert_allclose(single, [0.03], rtol=0, atol=1e-12)

    with_nan = np.array([np.nan, 0.01, 0.05])
    expected_nan = np.array([np.nan, 0.02, 0.05])
    result_nan = utils.bh_adjust_pvalues(with_nan)
    np.testing.assert_allclose(result_nan, expected_nan, rtol=0, atol=1e-12, equal_nan=True)

def test_de_adata_correct_fdr_adds_adjusted_columns(pdata):
    df = utils.de_adata(
        pdata.prot,
        values=[{"cellline": "BE"}, {"cellline": "AS"}],
        correct_fdr=True,
    )
    assert "adj_p_value" in df.columns
    assert "-log10(adj_p_value)" in df.columns

def test_de_adata_deprecated_pval_alias(pdata, capsys):
    values = [{"cellline": "BE"}, {"cellline": "AS"}]
    df_threshold = utils.de_adata(pdata.prot, values=values, threshold=0.05)
    capsys.readouterr()
    df_pval = utils.de_adata(pdata.prot, values=values, pval=0.05)
    out = capsys.readouterr().out
    assert "deprecated" in out.lower()
    assert df_threshold["significance"].equals(df_pval["significance"])

def test_de_adata_invalid_method(pdata):
    with pytest.raises(ValueError, match="Unsupported method"):
        utils.de_adata(
            pdata.prot,
            values=[
                {"cellline": "BE", "treatment": "kd"},
                {"cellline": "AS", "treatment": "sc"},
            ],
            method="invalid_method"
        )

def test_mask_zeros_as_nan_linear_and_log():
    lin = np.array([[0.0, 1.0, 5.0]])
    assert np.isnan(utils.mask_zeros_as_nan(lin)[0, 0])
    assert utils.mask_zeros_as_nan(lin)[0, 1] == 1.0
    assert lin[0, 0] == 0.0  # input untouched
    # log2(x + 1): original zero -> 0
    out = utils.mask_zeros_as_nan(np.array([[0.0, 3.2]]), data_is_log=True, log_base=2.0, pseudocount=1.0)
    assert np.isnan(out[0, 0]) and out[0, 1] == 3.2
    # log2(x + 0.5): original zero -> -1, and a literal 0 is a real value
    out = utils.mask_zeros_as_nan(np.array([[-1.0, 0.0]]), data_is_log=True, log_base=2.0, pseudocount=0.5)
    assert np.isnan(out[0, 0]) and out[0, 1] == 0.0
    # log10 base
    out = utils.mask_zeros_as_nan(np.array([[np.log10(2.0)]]), data_is_log=True, log_base=10.0, pseudocount=2.0)
    assert np.isnan(out[0, 0])

def test_exclude_sparse_pvalues_counts_and_nans():
    d1 = np.array([[1.0, np.nan, 1.0], [1.0, np.nan, np.nan], [1.0, np.nan, 1.0], [1.0, 1.0, np.nan]])
    d2 = np.ones((4, 3))
    p = np.array([0.01, 0.02, 0.03])
    out, n = utils.exclude_sparse_pvalues(p, d1, d2, 0.5)
    # col0: 100% valid; col1: 25% valid -> excluded; col2: 50% valid -> kept
    assert n == 1
    assert out[0] == 0.01 and np.isnan(out[1]) and out[2] == 0.03

def test_de_adata_zeros_masked_and_sparse_excluded_from_fdr(capsys):
    rng = np.random.default_rng(0)
    X = rng.normal(10, 1, (8, 40))
    X[:3, 0] = 0.0  # protein 0: 1 of 4 valid values in group A after masking
    ad_ = AnnData(X=X, obs=pd.DataFrame({"g": ["A"] * 4 + ["B"] * 4}))
    df = utils.de_adata(ad_, values=[{"g": "A"}, {"g": "B"}], correct_fdr=True,
                        data_is_log=True, log_base=2.0, pseudocount=1.0)
    out = capsys.readouterr().out
    assert "excluded from FDR correction" in out
    assert np.isnan(df.iloc[0]["adj_p_value"])
    assert df.drop(df.index[0])["adj_p_value"].notna().all()
    # zeros no longer drag the group mean down
    assert df.iloc[0][df.attrs["group1_label"]] == pytest.approx(X[3, 0])
    # min_valid_fraction=0 keeps everything testable in the BH family
    df0 = utils.de_adata(ad_, values=[{"g": "A"}, {"g": "B"}], correct_fdr=True,
                         data_is_log=True, min_valid_fraction=0.0)
    assert np.isnan(df0.iloc[0]["p_value"]) or not np.isnan(df0.iloc[0]["adj_p_value"])

def test_de_adata_matches_pdata_de_on_log_layer(pdata):
    """On a log layer both entry points define log2fc as the log-scale mean difference (bug-14)."""
    p = pdata.copy()
    p.log_transform(base=2, pseudocount=1.0)
    values = [{"cellline": "BE"}, {"cellline": "AS"}]
    df_p = p.de(values=values, method="ttest")
    df_a = utils.de_adata(p.prot, values=values, layer="X_log2", data_is_log=True, log_base=2.0, pseudocount=1.0)
    df_p = df_p.reindex(df_a.index)
    np.testing.assert_allclose(df_a["log2fc"].to_numpy(), df_p["log2fc"].to_numpy(), rtol=1e-9, equal_nan=True)
    np.testing.assert_allclose(df_a["p_value"].to_numpy(), df_p["p_value"].to_numpy(), rtol=1e-9, equal_nan=True)

def test_de_adata_log_base_does_not_change_log2fc_or_pvalues():
    rng = np.random.default_rng(0)
    log2 = rng.normal(12, 1, (8, 30))
    obs = pd.DataFrame({"g": ["A"] * 4 + ["B"] * 4})
    log2[:4, :5] += 2.0
    kw = dict(values=[{"g": "A"}, {"g": "B"}], data_is_log=True)
    d2 = utils.de_adata(AnnData(X=log2, obs=obs), log_base=2.0, **kw)
    d10 = utils.de_adata(AnnData(X=log2 * np.log10(2.0), obs=obs), log_base=10.0, **kw)
    np.testing.assert_allclose(d10["log2fc"].to_numpy(), d2["log2fc"].to_numpy(), rtol=1e-9)
    np.testing.assert_allclose(d10["p_value"].to_numpy(), d2["p_value"].to_numpy(), rtol=1e-9)

class DummyPDataMapping:
    def __init__(self, source):
        self.metadata = {"source": source}
        self.pep = type("DummyPep", (), {})()
        self.pep.var = pd.DataFrame({
            "Master Protein Accessions": ["A", "B"],
            "Protein.Group": ["C", "D"],
            "Leading razor protein": ["E", "F"],
        })

@pytest.mark.parametrize("source,expected_col", [
    ("proteomediscoverer", "Master Protein Accessions"),
    ("diann", "Protein.Group"),
    ("spectronaut", "Protein.Group"),
    ("maxquant", "Leading razor protein"),
])
def test_get_pep_prot_mapping_known_sources(source, expected_col):
    pdata = DummyPDataMapping(source)
    result = utils.get_pep_prot_mapping(pdata)
    assert result == expected_col

def test_get_pep_prot_mapping_return_series():
    pdata = DummyPDataMapping("diann")
    series = utils.get_pep_prot_mapping(pdata, return_series=True)
    assert isinstance(series, pd.Series)
    assert series.equals(pdata.pep.var["Protein.Group"])

def test_get_pep_prot_mapping_unknown_source_raises():
    pdata = DummyPDataMapping("unknown_source")
    with pytest.raises(ValueError, match="Unknown data source"):
        utils.get_pep_prot_mapping(pdata)

def _pd_accession_with_peptides(pdata):
    """Return a protein accession with at least one linked peptide in RS."""
    counts = pdata.rs.getnnz(axis=1)
    idx = int(np.argmax(counts))
    return pdata.prot.var_names[idx], counts[idx]

def test_get_peptides_for_accessions_by_accession(pdata):
    acc, n_peps = _pd_accession_with_peptides(pdata)
    df = utils.get_peptides_for_accessions(pdata, [acc])
    assert list(df.columns) == ["accession", "peptide_id", "sequence"]
    assert (df["accession"] == acc).all()
    assert len(df) == n_peps
    assert (df["sequence"] == df["peptide_id"]).all()

def test_get_peptides_for_accessions_by_gene(pdata):
    acc, _ = _pd_accession_with_peptides(pdata)
    gene = str(pdata.prot.var.loc[acc, "Genes"])
    df = utils.get_peptides_for_accessions(pdata, [gene])
    assert not df.empty
    assert (df["accession"] == acc).all()

def test_get_peptides_for_accessions_unknown_warns_partial(pdata, capsys):
    acc, _ = _pd_accession_with_peptides(pdata)
    df = utils.get_peptides_for_accessions(pdata, [acc, "NOT_A_REAL_ID"])
    out = capsys.readouterr().out
    assert "NOT_A_REAL_ID" in out
    assert not df.empty
    assert (df["accession"] == acc).all()

def test_get_peptides_for_accessions_empty_input(pdata):
    df = utils.get_peptides_for_accessions(pdata, [])
    assert df.empty
    assert list(df.columns) == ["accession", "peptide_id", "sequence"]

def test_get_peptides_for_accessions_no_rs_raises(pdata_nopep):
    with pytest.raises(ValueError, match="requires protein, peptide, and RS"):
        utils.get_peptides_for_accessions(pdata_nopep, ["P12345"])

def test_get_accessions_for_peptides_roundtrip(pdata):
    acc, _ = _pd_accession_with_peptides(pdata)
    pep_df = utils.get_peptides_for_accessions(pdata, [acc])
    peptide_id = pep_df.iloc[0]["peptide_id"]
    df = utils.get_accessions_for_peptides(pdata, [peptide_id])
    assert acc in df["accession"].values
    assert (df["peptide_id"] == peptide_id).all()

def test_get_accessions_for_peptides_unknown_warns(pdata, capsys):
    df = utils.get_accessions_for_peptides(pdata, ["NOT_A_REAL_PEPTIDE"])
    out = capsys.readouterr().out
    assert "NOT_A_REAL_PEPTIDE" in out
    assert df.empty

def test_get_peptides_for_accessions_bad_sequence_column(pdata):
    with pytest.raises(ValueError, match="not found in .pep.var"):
        utils.get_peptides_for_accessions(pdata, ["P12345"], sequence_from="NoSuchColumn")

def test_strip_peptide_sequence_pd_annotated():
    raw = "[K].KPVVDCVVSVPCFYTDAER.[R]"
    assert utils.strip_peptide_sequence(raw) == "KPVVDCVVSVPCFYTDAER"

def test_strip_peptide_sequence_pd_with_mod_suffix():
    raw = "[R].MQHNLEQQIQAR.[N] MOD:1xOxidation [M1]"
    assert utils.strip_peptide_sequence(raw) == "MQHNLEQQIQAR"

def test_strip_peptide_sequence_diann_stripped():
    """DIA-NN Stripped.Sequence values are already plain amino-acid strings."""
    assert utils.strip_peptide_sequence("MQHNLEQQIQAR") == "MQHNLEQQIQAR"

def test_strip_peptide_sequence_invalid_returns_none():
    assert utils.strip_peptide_sequence("not-a-sequence") is None

def test_compute_peptide_properties_defaults():
    df = utils.compute_peptide_properties("MQHNLEQQIQAR")
    assert list(df.columns) == ["gravy", "molecular_weight", "isoelectric_point"]
    assert df.iloc[0]["gravy"] == pytest.approx(-1.3917, rel=1e-3)


def test_compute_peptide_properties_length():
    seq = "MQHNLEQQIQAR"
    df = utils.compute_peptide_properties(seq, properties=["length", "gravy"])
    assert list(df.columns) == ["length", "gravy"]
    assert df.iloc[0]["length"] == len(seq)
    assert df.iloc[0]["gravy"] == pytest.approx(-1.3917, rel=1e-3)

def test_compute_peptide_properties_numeric_dtype_with_invalid():
    """Invalid sequences give NaN without making numeric columns object dtype (bug-7)."""
    df = utils.compute_peptide_properties(["MQHNLEQQIQAR", "not-a-sequence"], properties=["length", "gravy"])
    assert df["gravy"].dtype == "float64"
    assert df["length"].dtype == "float64"
    assert df.iloc[1].isna().all()

def test_resolve_peptide_sequence_pd(pdata):
    """Proteome Discoverer: parse Annotated Sequence notation from .pep.var."""
    pep_id = pdata.pep.var_names[0]
    assert "[" in str(pep_id)
    seq = utils.resolve_peptide_sequence(pdata, pep_id)
    assert seq is not None
    assert "[" not in seq
    assert seq == utils.strip_peptide_sequence(
        str(pdata.pep.var.loc[pep_id, "Annotated Sequence"])
    )

def test_get_peptide_properties_by_accession(pdata):
    acc, n_peps = _pd_accession_with_peptides(pdata)
    df = utils.get_peptide_properties(pdata, accessions=[acc], return_copy=True)
    assert len(df) == n_peps
    assert (df["accession"] == acc).all()
    assert df["gravy"].notna().any()
    assert df["peptide_sequence"].str.fullmatch(r"[ACDEFGHIKLMNPQRSTVWY]+").all()
    assert "[" in str(df["peptide_id"].iloc[0])
    assert "[" not in df["peptide_sequence"].iloc[0]

def test_get_peptide_properties_annotates_var(pdata):
    acc, _ = _pd_accession_with_peptides(pdata)
    cols_before = set(pdata.pep.var.columns)
    df = utils.get_peptide_properties(pdata, accessions=[acc], return_copy=False)
    assert {"gravy", "molecular_weight", "isoelectric_point"} <= set(pdata.pep.var.columns)
    pep_id = df.iloc[0]["peptide_id"]
    assert pd.notna(pdata.pep.var.loc[pep_id, "gravy"])

def test_get_peptide_properties_return_copy_skips_var(pdata):
    acc, _ = _pd_accession_with_peptides(pdata)
    df = utils.get_peptide_properties(pdata, accessions=[acc], return_copy=True)
    assert "gravy" in df.columns
    assert "gravy" not in pdata.pep.var.columns

def test_get_peptide_properties_all_requires_force(pdata):
    with pytest.raises(ValueError, match="force=True"):
        utils.get_peptide_properties(pdata, accessions=None, force=False)

def test_pdata_get_peptide_properties_method(pdata):
    acc, _ = _pd_accession_with_peptides(pdata)
    df = pdata.get_peptide_properties(accessions=[acc], return_copy=True)
    assert not df.empty
    assert "peptide_sequence" in df.columns

def test_resolve_peptides_by_accession(pdata):
    acc, n_peps = _pd_accession_with_peptides(pdata)
    pep_ids = utils.resolve_peptides(pdata, [acc], quiet=True)
    assert pep_ids is not None
    assert len(pep_ids) == n_peps
    assert all(pid in set(pdata.pep.var_names.astype(str)) for pid in pep_ids)


def test_resolve_peptides_direct_peptide_id(pdata):
    pep_id = str(pdata.pep.var_names[0])
    out = utils.resolve_peptides(pdata, [pep_id], quiet=True)
    assert out == [pep_id]


def test_resolve_peptides_empty_returns_none(pdata):
    assert utils.resolve_peptides(pdata, []) is None


def test_get_peptide_properties_count_amino_acids_dict(pdata):
    acc, _ = _pd_accession_with_peptides(pdata)
    df = utils.get_peptide_properties(
        pdata,
        properties=["count_amino_acids"],
        accessions=[acc],
        return_copy=True,
    )
    counts = df.iloc[0]["aa_counts"]
    assert isinstance(counts, dict)
    assert sum(counts.values()) == len(df.iloc[0]["peptide_sequence"])


def test_get_peptide_properties_length(pdata):
    acc, _ = _pd_accession_with_peptides(pdata)
    df = utils.get_peptide_properties(
        pdata,
        properties=["length", "gravy"],
        accessions=[acc],
        return_copy=True,
    )
    assert "length" in df.columns
    assert (df["length"] == df["peptide_sequence"].str.len()).all()
    assert df["gravy"].notna().any()

def test_get_datetime_format():
    from scpviz.setup import get_datetime
    dt = get_datetime()
    # Expect format YYYY-MM-DD HH:MM:SS
    assert len(dt.split()) == 2
    assert len(dt.split()[0].split('-')) == 3

def test_print_versions_runs(capsys):
    from scpviz.setup import print_versions
    print_versions()
    captured = capsys.readouterr().out
    assert "scpviz version" in captured
    assert "Core dependencies:" in captured

# get_string_mappings() branches

def test_utils_get_string_mappings_empty_input():
    """Empty / blank identifiers should return an empty mapping table."""
    df = utils.get_string_mappings([None, "", "   "], debug=False)

    assert isinstance(df, pd.DataFrame)
    assert list(df.columns) == ["input_identifier", "string_identifier", "ncbi_taxon_id"]
    assert df.empty

def test_utils_get_string_mappings_string_only(monkeypatch):
    """use_uniprot=False should not touch UniProt and should not error on pd.NA taxon handling."""

    # UniProt must not be called
    monkeypatch.setattr(utils, "_uniprot_get_string_ids", lambda *a, **k: (_ for _ in ()).throw(AssertionError("UniProt called")))

    # STRING returns mappings + taxon
    def fake_string(ids, batch_size=100, caller_identity="scpviz", debug=False):
        return pd.DataFrame(
            {
                "input_identifier": ids,
                "string_identifier": [f"9606.{i}" for i in range(len(ids))],
                "ncbi_taxon_id": ["9606"] * len(ids),
            }
        )

    monkeypatch.setattr(utils, "_string_get_string_ids", fake_string)

    ids = ["P04406", "P55072", "P48431"]
    df = utils.get_string_mappings(ids, use_uniprot=False, use_string=True, debug=False)

    assert df.shape[0] == 3
    assert df["string_identifier"].notna().all()
    assert (df["ncbi_taxon_id"].astype(str) == "9606").all()

def test_utils_get_string_mappings_uniprot_only(monkeypatch):
    """use_string=False should only use UniProt and leave unresolved as NA."""
    # STRING must not be called
    monkeypatch.setattr(utils, "_string_get_string_ids", lambda *a, **k: (_ for _ in ()).throw(AssertionError("STRING called")))

    def fake_uniprot(ids, batch_size=100, standardize=True, debug=False):
        uni_df = pd.DataFrame(
            {
                "input_identifier": ids[:2],
                "string_identifier": ["9606.U1", "9606.U2"],
            }
        )
        species_map = {ids[0]: 9606, ids[1]: 9606}
        return uni_df, species_map

    monkeypatch.setattr(utils, "_uniprot_get_string_ids", fake_uniprot)

    ids = ["P04406", "P55072", "P48431"]
    df = utils.get_string_mappings(ids, use_uniprot=True, use_string=False, debug=False)

    got = df.set_index("input_identifier")
    assert got.loc["P04406", "string_identifier"] == "9606.U1"
    assert got.loc["P55072", "string_identifier"] == "9606.U2"
    assert pd.isna(got.loc["P48431", "string_identifier"])
    assert str(got.loc["P04406", "ncbi_taxon_id"]) == "9606"

def test_utils_get_string_mappings_both_disabled(monkeypatch):
    """If both steps disabled, return rows with NA mapping."""

    # Neither helper should be called
    monkeypatch.setattr(utils, "_uniprot_get_string_ids", lambda *a, **k: (_ for _ in ()).throw(AssertionError("UniProt called")))
    monkeypatch.setattr(utils, "_string_get_string_ids", lambda *a, **k: (_ for _ in ()).throw(AssertionError("STRING called")))

    ids = ["P04406", "P55072", "P48431"]
    df = utils.get_string_mappings(ids, use_uniprot=False, use_string=False, debug=False)

    assert df.shape[0] == 3
    assert df["string_identifier"].isna().all()
    assert df["ncbi_taxon_id"].isna().all()

def test_utils_get_string_mappings_uniprot_failure_falls_back_to_string(monkeypatch):
    """If UniProt fails, should warn and still resolve via STRING when enabled."""

    def fail_uniprot(*args, **kwargs):
        raise RuntimeError("Simulated UniProt failure")

    monkeypatch.setattr(utils, "_uniprot_get_string_ids", fail_uniprot)

    def fake_string(ids, batch_size=100, caller_identity="scpviz", debug=False):
        return pd.DataFrame(
            {
                "input_identifier": ids,
                "string_identifier": [f"9606.S{i}" for i in range(len(ids))],
                "ncbi_taxon_id": ["9606"] * len(ids),
            }
        )

    monkeypatch.setattr(utils, "_string_get_string_ids", fake_string)

    ids = ["P04406", "P55072", "P48431"]
    df = utils.get_string_mappings(ids, use_uniprot=True, use_string=True, debug=False)

    assert df["string_identifier"].notna().all()
    assert (df["ncbi_taxon_id"].astype(str) == "9606").all()

def test_utils_get_string_mappings_string_failure_returns_uniprot_partial(monkeypatch):
    """If STRING fails, should still return whatever UniProt resolved."""

    def fake_uniprot(ids, batch_size=100, standardize=True, debug=False):
        uni_df = pd.DataFrame(
            {
                "input_identifier": [ids[0]],
                "string_identifier": ["9606.U_ONLY"],
            }
        )
        species_map = {ids[0]: 9606}
        return uni_df, species_map

    monkeypatch.setattr(utils, "_uniprot_get_string_ids", fake_uniprot)

    def fail_string(*args, **kwargs):
        raise RuntimeError("Simulated STRING failure")

    monkeypatch.setattr(utils, "_string_get_string_ids", fail_string)

    ids = ["P04406", "P55072", "P48431"]
    df = utils.get_string_mappings(ids, use_uniprot=True, use_string=True, debug=False)

    got = df.set_index("input_identifier")
    assert got.loc["P04406", "string_identifier"] == "9606.U_ONLY"
    assert pd.isna(got.loc["P55072", "string_identifier"])
    assert pd.isna(got.loc["P48431", "string_identifier"])
    assert str(got.loc["P04406", "ncbi_taxon_id"]) == "9606"

def test_utils_get_string_mappings_taxon_priority_uniprot_over_string(monkeypatch):
    """Taxon should prefer UniProt organism_id when available, otherwise fall back to STRING ncbi_taxon_id."""

    def fake_uniprot(ids, batch_size=100, standardize=True, debug=False):
        uni_df = pd.DataFrame(
            {
                "input_identifier": [ids[0]],
                "string_identifier": ["TAX.U"],
            }
        )
        # UniProt says first id is human
        species_map = {ids[0]: 9606}
        return uni_df, species_map

    monkeypatch.setattr(utils, "_uniprot_get_string_ids", fake_uniprot)

    def fake_string(ids, batch_size=100, caller_identity="scpviz", debug=False):
        return pd.DataFrame(
            {
                "input_identifier": ids,
                "string_identifier": [f"TAX.S{i}" for i in range(len(ids))],
                "ncbi_taxon_id": ["10090"] * len(ids),
            }
        )
    monkeypatch.setattr(utils, "_string_get_string_ids", fake_string)

    ids = ["P04406", "P55072"]
    df = utils.get_string_mappings(ids, use_uniprot=True, use_string=True, debug=False)

    got = df.set_index("input_identifier")
    assert str(got.loc["P04406", "ncbi_taxon_id"]) == "9606"   # UniProt wins
    assert str(got.loc["P55072", "ncbi_taxon_id"]) == "10090"  # STRING fallback

# uniprot API tests
# -- local
def test_standardize_uniprot_columns_handles_variants():
    """Ensure UniProt column names are normalized across API naming changes."""
    df = pd.DataFrame(columns=[
        "Entry",
        "Entry Name",
        "Gene Names (primary)",
        "Organism (ID)",
        "Cross-reference (STRING)"
    ])

    std = utils.standardize_uniprot_columns(df)

    expected = {"accession", "id", "gene_primary", "organism_id", "xref_string"}
    assert expected.issubset(set(std.columns))

    # Ensure no spaces or parentheses remain
    for c in std.columns:
        assert " " not in c
        assert "(" not in c
        assert ")" not in c

def test_standardize_uniprot_columns_aliases_and_edgecases():
    """Handle unusual or case-variant UniProt field names."""
    df = pd.DataFrame(columns=[
        "gene_primary_name",
        "organism_identifier",
        "Cross_reference_STRING",
        "STRING",
        "Accession"
    ])

    std = utils.standardize_uniprot_columns(df)

    assert "gene_primary" in std.columns
    assert "organism_id" in std.columns
    assert "xref_string" in std.columns
    assert "accession" in std.columns

def test_map_uniprot_field_accession_to_gene():
    """Basic accession → gene mapping returns correct columns and fields."""
    from_col, to_cols, fields = utils._map_uniprot_field("accession", "gene")
    assert from_col == "accession"
    assert to_cols == ["gene_primary"]
    # accession, from_col, and to_cols are included in required fields
    assert set(["accession", "gene_primary"]).issubset(fields)

def test_map_uniprot_field_gene_to_multiple_targets():
    """Gene → multiple outputs returns combined field list."""
    from_col, to_cols, fields = utils._map_uniprot_field("gene", ["string", "organism_id"])
    assert from_col == "gene_primary"
    assert set(to_cols) == {"xref_string", "organism_id"}
    # Must include accession because gene → X lookups require it
    assert "accession" in fields

@pytest.mark.parametrize("bad_from", ["badtype", "STRING", ""])
def test_map_uniprot_field_invalid_from_type_raises(bad_from):
    """Invalid from_type should raise ValueError."""
    with pytest.raises(ValueError, match="Invalid from_type"):
        utils._map_uniprot_field(bad_from, "gene")

@pytest.mark.parametrize("bad_to", [["gene", "foobar"], "foobar"])
def test_map_uniprot_field_invalid_to_type_raises(bad_to):
    """Invalid to_type should raise ValueError."""
    with pytest.raises(ValueError, match="Invalid to_type"):
        utils._map_uniprot_field("accession", bad_to)

def test_map_uniprot_field_organism_id_cannot_be_source():
    """'organism_id' may not be used as from_type."""
    with pytest.raises(ValueError, match="organism_id' can only be used as a target"):
        utils._map_uniprot_field("organism_id", "gene")

def test_update_missing_genes_accepts_variant_uniprot_columns(monkeypatch, pdata):
    """Simulate UniProt returning variant headers and ensure gene update works."""
    def mock_get_uniprot_fields(ids, search_fields=None, **kwargs):
        return pd.DataFrame({
            "Entry": ids,
            "Gene Names (primary)": ["GENE_" + x for x in ids]
        })

    monkeypatch.setattr(utils, "get_uniprot_fields", mock_get_uniprot_fields)

    # Track which ones we blank out
    target_idx = pdata.prot.var.index[:2]
    pdata.prot.var.loc[target_idx, "Genes"] = pd.NA

    pdata.update_missing_genes(verbose=False)

    # Check only the updated rows
    updated_genes = pdata.prot.var.loc[target_idx, "Genes"]
    assert updated_genes.notna().all()
    assert all(updated_genes.str.startswith("GENE_"))

def test_standardize_uniprot_columns_warns_only_for_critical_fields():
    """Warn only for critical UniProt column drifts (accession/gene/organism/string)."""

    df = pd.DataFrame(columns=[
        "Entry",                     # OK → accession
        "Gene Names",                # critical drift: should warn
        "Organism (ID)",             # OK → organism_id
        "Cross-reference (STRING)",  # OK → xref_string
        "Protein names",             # benign → should NOT warn
        "Length"                     # benign → should NOT warn
    ])

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        utils.standardize_uniprot_columns(df)

    warn_messages = [str(x.message) for x in w]

    # It should warn for "Gene Names" but not "Protein names" or "Length"
    assert any("Gene Names" not in msg for msg in warn_messages)
    assert all("Protein names" not in msg and "Length" not in msg for msg in warn_messages)

    # If a truly new critical drift (e.g. "Gene Symbol") appeared, that would still trigger
    df2 = pd.DataFrame(columns=["Gene Symbol"])
    with warnings.catch_warnings(record=True) as w2:
        warnings.simplefilter("always")
        utils.standardize_uniprot_columns(df2)

    critical_warns = [str(x.message) for x in w2]
    assert any("Gene Symbol" in msg for msg in critical_warns)

def test_standardize_uniprot_columns_emits_warning_on_drift():
    """
    Ensure that critical mapping warnings from standardize_uniprot_columns
    are NOT suppressed by global filters.
    """
    # Make a mock DataFrame with a renamed critical column to simulate drift
    df = pd.DataFrame({
        "EntryNumber": ["P12345"],  # should map to 'accession' but alias not known
        "Gene Name": ["GAPDH"],
        "Organism": ["Homo sapiens"]
    })

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        warnings.filterwarnings("ignore", message=r".*Missing expected UniProt columns.*")
        _ = utils.standardize_uniprot_columns(df)

    # Collect relevant warnings
    messages = [str(x.message) for x in w if "standardize_uniprot_columns" in str(x.message)]
    print("\n[DEBUG] Caught warnings:", messages)

    # It should issue at least one warning mentioning "critical mapping"
    assert any("critical mapping" in msg or "Unrecognized UniProt column" in msg for msg in messages), \
        "❌ No critical mapping warning raised — suppression may be too broad!"

    # Confirm the Missing expected columns warning *is not* caught (it's suppressed globally)
    assert not any("Missing expected UniProt columns" in msg for msg in messages), \
        "❌ Suppression of benign missing-column warnings not active!"

# -- external
@pytest.mark.external
def test_get_uniprot_fields_live_consistency():
    """
    Live integration test for UniProt API.
    - Verifies that standardization produces stable column names.
    - Warns if UniProt schema changes (e.g., column renames or structure drift).
    - Captures standardizer warnings about critical field drift.
    """
    import requests
    proteins = ["P40925", "P40926"]  # citrate synthase & malate dehydrogenase

    try:
        df = utils.get_uniprot_fields(
            proteins,
            batch_size=1,
            verbose=True,
            standardize=False,  # use raw names to detect change
        )
    except requests.exceptions.RequestException as e:
        pytest.skip(f"Skipping UniProt live test due to network issue: {e}")
        return

    assert not df.empty, "❌ UniProt returned an empty DataFrame."

    # Record actual API columns (for debugging or drift detection)
    print("\n[DEBUG] Raw UniProt columns:", list(df.columns))

    # --- Expected keywords we always rely on downstream ---
    core_expected = ["Entry", "Gene", "Organism", "STRING"]
    missing = [k for k in core_expected if not any(k.lower() in c.lower() for c in df.columns)]
    if missing:
        pytest.fail(f"⚠️ UniProt schema drift detected! Missing expected columns: {missing}")

    # --- Capture warnings from the standardizer ---
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        df_std = utils.standardize_uniprot_columns(df)

    warn_messages = [str(x.message) for x in w if "standardize_uniprot_columns" in str(x.message)]

    # --- Canonical columns must exist ---
    canonical = {"accession", "id", "gene_primary", "organism_id", "xref_string"}
    assert canonical.issubset(set(df_std.columns)), (
        f"⚠️ Standardization failed: expected {canonical}, got {set(df_std.columns)}"
    )

    # --- Warn if UniProt changed critical names ---
    if any("critical mapping" in msg for msg in warn_messages):
        pytest.fail(
            "⚠️ UniProt schema drift detected — critical mapping column changed:\n"
            + "\n".join(warn_messages)
        )

    # --- Log new or renamed fields (informational only) ---
    new_fields = [c for c in df.columns if all(k.lower() not in c.lower() for k in core_expected)]
    if new_fields:
        print(f"[INFO] New or renamed UniProt columns detected: {new_fields}")

@pytest.mark.external
def test_get_uniprot_fields_live_standardized_subset():
    """
    Live test of `get_uniprot_fields()` with standardization ON.
    Ensures standardized DataFrame includes expected canonical fields.
    """
    import requests
    proteins = ["P68871", "P69905"]  # Hemoglobin subunits

    try:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            df = utils.get_uniprot_fields(proteins, batch_size=2, verbose=True, standardize=True)
    except requests.exceptions.RequestException as e:
        pytest.skip(f"Skipping UniProt live test due to network issue: {e}")
        return

    assert not df.empty
    assert "accession" in df.columns
    assert "gene_primary" in df.columns or "gene_names" in df.columns
    assert "organism_id" in df.columns
    assert "xref_string" in df.columns

    # Confirm all queried proteins appear
    assert set(proteins).intersection(set(df["accession"])) == set(proteins)

    # Capture and fail on critical mapping warnings
    warn_messages = [str(x.message) for x in w if "standardize_uniprot_columns" in str(x.message)]
    if any("critical mapping" in msg for msg in warn_messages):
        pytest.fail(
            "⚠️ Critical UniProt schema change detected in standardized subset:\n"
            + "\n".join(warn_messages)
        )

class _FakeHTTPResponse:
    def __init__(self, text="", json_data=None, status_code=200):
        self.text = text
        self.status_code = status_code
        self._json = json_data or {}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.exceptions.HTTPError(f"{self.status_code} Server Error")

    def json(self):
        return self._json


def test_get_uniprot_fields_uses_accessions_endpoint(monkeypatch):
    """Accession lookups should hit /uniprotkb/accessions, not a Lucene stream query."""
    calls = []

    def fake_get(url, params=None, **kwargs):
        calls.append((url, params or {}))
        assert "stream" not in url
        accs = (params or {}).get("accessions", "").split(",")
        rows = "\n".join(f"{a}\tGENE_{a}" for a in accs if a)
        return _FakeHTTPResponse("Entry\tGene Names (primary)\n" + rows + "\n")

    monkeypatch.setattr("scpviz.utils.id_maps.requests.get", fake_get)
    monkeypatch.setattr(
        "scpviz.utils.id_maps.requests.post",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("idmapping should not run")),
    )

    df = utils.get_uniprot_fields(
        ["P40925", "P40926"],
        search_fields=["accession", "gene_primary"],
        verbose=False,
        standardize=True,
    )
    assert calls, "Expected a UniProt GET"
    assert all("accessions" in url for url, _ in calls)
    assert set(df["accession"]) == {"P40925", "P40926"}


def test_get_uniprot_fields_skips_invalid_accessions_in_query(monkeypatch):
    """Invalid-format IDs must not be sent to /accessions (that 400s the whole batch)."""
    seen_accessions = []

    def fake_get(url, params=None, **kwargs):
        if "accessions" in url:
            seen_accessions.extend((params or {}).get("accessions", "").split(","))
            accs = [a for a in seen_accessions if a]
            rows = "\n".join(f"{a}\tGENE_{a}" for a in accs)
            return _FakeHTTPResponse("Entry\tGene Names (primary)\n" + rows + "\n")
        return _FakeHTTPResponse(json_data={"jobStatus": "FINISHED", "results": []})

    monkeypatch.setattr("scpviz.utils.id_maps.requests.get", fake_get)
    monkeypatch.setattr(
        "scpviz.utils.id_maps.requests.post",
        lambda *a, **k: _FakeHTTPResponse(json_data={"jobId": "job"}),
    )

    df = utils.get_uniprot_fields(
        ["P40925", "NOT_AN_ID"],
        search_fields=["accession", "gene_primary"],
        verbose=False,
        standardize=True,
    )
    assert "NOT_AN_ID" not in seen_accessions
    assert "P40925" in set(df["accession"])
    assert "NOT_AN_ID" in set(df["accession"])
    assert list(df.columns).count("accession") == 1
    assert list(df.columns).count("gene_primary") == 1


def test_get_uniprot_fields_queries_entry_names_via_stream(monkeypatch):
    """UniProt entry names must use /uniprotkb/stream id: queries, not /accessions."""
    calls = []

    def fake_get(url, params=None, **kwargs):
        calls.append((url, params or {}))
        if "accessions" in url:
            raise AssertionError("entry names must not be sent to /accessions")
        if "stream" in url:
            return _FakeHTTPResponse(
                "Entry\tEntry Name\tGene Names (primary)\nP40925\tMDHC_HUMAN\tMDH1\n"
            )
        raise AssertionError(f"unexpected GET {url}")

    monkeypatch.setattr("scpviz.utils.id_maps.requests.get", fake_get)
    monkeypatch.setattr(
        "scpviz.utils.id_maps.requests.post",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("idmapping should not run")),
    )

    df = utils.get_uniprot_fields(
        ["MDHC_HUMAN"],
        search_fields=["accession", "id", "gene_primary"],
        verbose=False,
        standardize=True,
    )
    assert any("stream" in url for url, _ in calls)
    assert any("id:MDHC_HUMAN" in (params.get("query") or "") for _, params in calls)
    assert "MDHC_HUMAN" in set(df["accession"])
    assert "MDH1" in set(df["gene_primary"].astype(str))


def test_get_uniprot_fields_mixed_accessions_and_entry_names(monkeypatch):
    """A mixed list should split: accessions → /accessions, entry names → stream."""
    seen_accessions = []
    stream_queries = []

    def fake_get(url, params=None, **kwargs):
        if "accessions" in url:
            accs = [a for a in (params or {}).get("accessions", "").split(",") if a]
            seen_accessions.extend(accs)
            rows = "\n".join(f"{a}\tGENE_{a}" for a in accs)
            return _FakeHTTPResponse("Entry\tGene Names (primary)\n" + rows + "\n")
        if "stream" in url:
            stream_queries.append((params or {}).get("query", ""))
            return _FakeHTTPResponse(
                "Entry\tEntry Name\tGene Names (primary)\nP40925\tMDHC_HUMAN\tMDH1\n"
            )
        raise AssertionError(f"unexpected GET {url}")

    monkeypatch.setattr("scpviz.utils.id_maps.requests.get", fake_get)
    monkeypatch.setattr(
        "scpviz.utils.id_maps.requests.post",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("idmapping should not run")),
    )

    df = utils.get_uniprot_fields(
        ["P40926", "MDHC_HUMAN"],
        search_fields=["accession", "gene_primary"],
        verbose=False,
        standardize=True,
    )
    assert seen_accessions == ["P40926"]
    assert any("MDHC_HUMAN" in q for q in stream_queries)
    assert set(df["accession"]) == {"P40926", "MDHC_HUMAN"}


def test_get_uniprot_fields_splits_failed_http_batch(monkeypatch, capsys):
    """A 5xx/timeout on a multi-ID batch should split and retry rather than drop all IDs."""
    import requests

    calls = []

    def fake_worker(batch, search_fields=None, verbose=False):
        calls.append(list(batch))
        if len(batch) > 2:
            raise requests.exceptions.HTTPError("500 Server Error: for url: https://rest.uniprot.org/...")
        return pd.DataFrame({
            "Entry": list(batch),
            "Gene Names (primary)": [f"G{x}" for x in batch],
        })

    monkeypatch.setattr("scpviz.utils.id_maps.get_uniprot_fields_worker", fake_worker)
    df = utils.get_uniprot_fields(
        ["P00001", "P00002", "P00003", "P00004"],
        search_fields=["accession", "gene_primary"],
        batch_size=4,
        verbose=True,
        standardize=True,
    )
    assert any(len(c) > 2 for c in calls)
    assert any(len(c) <= 2 for c in calls)
    assert set(df["accession"]) == {"P00001", "P00002", "P00003", "P00004"}
    out = capsys.readouterr().out
    assert "Retrying as two smaller batches" in out


# test convert_identifier...

@pytest.fixture
def mock_pdata_CI():
    """Mock pAnnData-like object providing accession↔gene mappings."""
    gene_to_acc = {"GAPDH": "P12345", "ACTB": "Q9XYZ1"}
    acc_to_gene = {v: k for k, v in gene_to_acc.items()}

    class MockPdata:
        def get_identifier_maps(self, on="protein"):
            return gene_to_acc, acc_to_gene

    return MockPdata()

@pytest.fixture
def mock_uniprot_CI(monkeypatch):
    """Mock UniProt response used for offline identifier conversion tests."""
    df = pd.DataFrame({
        "accession": ["P12345", "Q9XYZ1"],
        "gene_primary": ["GAPDH", "ACTB"],
        "xref_string": ["9606.ENSP0001", "9606.ENSP0002"],
        "organism_id": [9606, 9606],
    })
    monkeypatch.setattr(utils, "get_uniprot_fields", lambda *a, **k: df.copy())
    monkeypatch.setattr(utils, "standardize_uniprot_columns", lambda x: x)
    return df

# Core Tests

def test_convert_identifiers_empty_input_returns_expected_df():
    """Empty input should return empty dict or DataFrame depending on return_type."""
    res_dict = utils.convert_identifiers([], "accession", "gene", return_type="dict")
    res_df = utils.convert_identifiers([], "accession", "gene", return_type="df")
    assert res_dict == {}
    assert isinstance(res_df, pd.DataFrame)
    assert res_df.empty

def test_convert_identifiers_invalid_return_type_raises(mock_uniprot_CI):
    """Invalid return_type should raise ValueError."""
    with pytest.raises(ValueError):
        utils.convert_identifiers(["P12345"], "accession", "gene", return_type="xyz")

# Cache-based Lookups

def test_convert_identifiers_accession_to_gene_uses_cache(mock_pdata_CI):
    """When pdata provided, accession→gene mapping should use cached map."""
    res = utils.convert_identifiers(["P12345"], "accession", "gene", pdata=mock_pdata_CI, verbose=False)
    assert res["P12345"]["gene"] == "GAPDH"

def test_convert_identifiers_gene_to_accession_uses_cache(mock_pdata_CI):
    """When pdata provided, gene→accession mapping should use cached map."""
    res = utils.convert_identifiers(["GAPDH"], "gene", "accession", pdata=mock_pdata_CI, verbose=False)
    assert res["GAPDH"]["accession"] == "P12345"

# API / Mocked UniProt Lookups

def test_convert_identifiers_accession_to_multiple_targets_triggers_api(monkeypatch, mock_uniprot_CI):
    """Accession→[gene, string, organism_id] should call get_uniprot_fields."""
    called = {}

    def fake_get_uniprot_fields(ids, **kwargs):
        called["ids"] = ids
        return mock_uniprot_CI

    monkeypatch.setattr(utils, "get_uniprot_fields", fake_get_uniprot_fields)

    res = utils.convert_identifiers(["P12345"], "accession", ["gene", "string", "organism_id"], verbose=False)
    assert called["ids"] == ["P12345"]
    assert set(res["P12345"].keys()) == {"gene", "string", "organism_id"}
    assert res["P12345"]["gene"] == "GAPDH"

def test_convert_identifiers_gene_to_string_triggers_nested_call(monkeypatch, mock_uniprot_CI, mock_pdata_CI):
    """Gene→STRING should trigger recursive gene→accession lookup and UniProt query."""
    monkeypatch.setattr(utils, "get_uniprot_fields", lambda *a, **k: mock_uniprot_CI)
    monkeypatch.setattr(utils, "standardize_uniprot_columns", lambda x: x)

    res = utils.convert_identifiers(["GAPDH"], "gene", "string", pdata=mock_pdata_CI, verbose=False)
    assert "GAPDH" in res
    assert res["GAPDH"]["string"].startswith("9606.")

# Output Format Variants

def test_convert_identifiers_return_type_df_and_both(mock_uniprot_CI):
    """Return types 'df' and 'both' should match dict structure."""
    res_df = utils.convert_identifiers(["P12345"], "accession", "gene", return_type="df", verbose=False)
    assert isinstance(res_df, pd.DataFrame)
    assert "gene" in res_df.columns

    res_dict, df = utils.convert_identifiers(["P12345"], "accession", "gene", return_type="both", verbose=False)
    assert isinstance(res_dict, dict)
    assert isinstance(df, pd.DataFrame)
    assert res_dict["P12345"]["gene"] == df.loc[df["accession"] == "P12345", "gene"].iloc[0]

# Edge & Robustness Cases

def test_convert_identifiers_missing_identifier_returns_none(monkeypatch, mock_uniprot_CI):
    """Identifiers not found in UniProt should map to None."""
    df = mock_uniprot_CI[mock_uniprot_CI["accession"] != "MISSING"]
    monkeypatch.setattr(utils, "get_uniprot_fields", lambda *a, **k: df)

    res = utils.convert_identifiers(["MISSING"], "accession", "gene", verbose=False)
    assert res["MISSING"]["gene"] is None

def test_convert_identifiers_warn_on_schema_drift(monkeypatch):
    """Ensure missing xref_string column handled gracefully."""
    df = pd.DataFrame({
        "accession": ["P12345"],
        "gene_primary": ["GAPDH"],
        "organism_id": [9606],
    })
    monkeypatch.setattr(utils, "get_uniprot_fields", lambda *a, **k: df)
    monkeypatch.setattr(utils, "standardize_uniprot_columns", lambda x: x)

    res = utils.convert_identifiers(["P12345"], "accession", "string", verbose=False)
    assert res["P12345"]["string"] is None

# -- statistical
def test_get_pca_importance_dict_basic():
    model = {"PCs": np.array([[0.1, -0.8, 0.3], [0.5, -0.2, 0.4]])}
    df = utils.get_pca_importance(model, ["A", "B", "C"], n=1)
    assert df.shape == (2, 2)
    assert list(df.columns) == ["Principal Component", "Top Features"]
    assert all(isinstance(x, list) for x in df["Top Features"])
    assert df["Principal Component"].tolist() == ["PC1", "PC2"]

def test_get_pca_importance_sklearn_pca():
    from sklearn.decomposition import PCA
    X = np.random.randn(10, 4)
    model = PCA(n_components=2).fit(X)
    df = utils.get_pca_importance(model, [f"f{i}" for i in range(4)], n=2)
    assert all(df["Principal Component"].str.startswith("PC"))
    assert df["Top Features"].apply(lambda x: all(isinstance(f, str) for f in x)).all()

@pytest.mark.parametrize("n", [0, -1, 3, 10])
def test_get_pca_importance_various_n(n):
    pcs = np.array([[0.1, 0.5, 0.9]])
    df = utils.get_pca_importance({"PCs": pcs}, ["a", "b", "c"], n=n)
    assert isinstance(df, pd.DataFrame)
    assert "PC1" in df["Principal Component"].values
    # number of returned features never exceeds available
    assert len(df["Top Features"].iloc[0]) <= 3

def test_get_pca_importance_invalid_inputs():
    with pytest.raises(KeyError):
        utils.get_pca_importance({}, ["a", "b"])

    class Dummy: pass
    with pytest.raises(AttributeError):
        utils.get_pca_importance(Dummy(), ["a", "b"])

    pcs = np.array([[0.1, 0.2, 0.3]])
    with pytest.raises(IndexError):
        utils.get_pca_importance({"PCs": pcs}, ["x", "y"])

# --- layer provenance & log inference ---

class TestInferLayerIsLog:
    def test_log2_name_heuristic(self):
        assert utils.infer_layer_is_log("X_log2") is True

    def test_non_log_name(self):
        assert utils.infer_layer_is_log("X_norm_median") is False

    def test_raw_X(self):
        assert utils.infer_layer_is_log("X") is False

    def test_X_resolves_to_current_log_layer(self):
        """layer='X' follows uns['current_X_layer'] into the provenance registry."""
        adata = AnnData(np.zeros((3, 3)))
        utils.update_layer_provenance(
            adata, "X_norm_median", op="normalize", input_layer="X_raw", method="median"
        )
        utils.update_layer_provenance(
            adata,
            "X_log2",
            op="log_transform",
            input_layer="X_norm_median",
            base="2",
        )
        adata.uns["current_X_layer"] = "X_log2"
        assert utils.infer_layer_is_log("X", adata) is True

    def test_X_resolves_to_current_non_log_layer(self):
        adata = AnnData(np.zeros((3, 3)))
        utils.update_layer_provenance(
            adata, "X_norm_median", op="normalize", input_layer="X_raw", method="median"
        )
        adata.uns["current_X_layer"] = "X_norm_median"
        assert utils.infer_layer_is_log("X", adata) is False

    def test_registry_overrides_name(self):
        """Registry result takes priority over name heuristic."""
        adata = AnnData(np.zeros((3, 3)))
        utils.update_layer_provenance(
            adata, "X_log2", op="normalize", input_layer="X", method="median"
        )
        assert utils.infer_layer_is_log("X_log2", adata) is False

    def test_registry_chain_detects_log(self):
        """Detects log_transform anywhere in the chain."""
        adata = AnnData(np.zeros((3, 3)))
        utils.update_layer_provenance(
            adata, "X_norm_median", op="normalize", input_layer="X", method="median"
        )
        utils.update_layer_provenance(
            adata,
            "X_impute_knn",
            op="impute",
            input_layer="X_norm_median",
            method="knn",
        )
        utils.update_layer_provenance(
            adata,
            "X_log2",
            op="log_transform",
            input_layer="X_impute_knn",
            base="2",
        )
        assert utils.infer_layer_is_log("X_log2", adata) is True

    def test_non_log_chain_returns_false(self):
        adata = AnnData(np.zeros((3, 3)))
        utils.update_layer_provenance(
            adata, "X_log2", op="normalize", input_layer="X", method="median"
        )
        assert utils.infer_layer_is_log("X_log2", adata) is False

class TestUpdateLayerProvenance:
    def _make_adata(self):
        return AnnData(np.zeros((3, 3)))

    def test_stores_record(self):
        adata = self._make_adata()
        utils.update_layer_provenance(
            adata, "X_log2", op="log_transform", input_layer="X", base="2"
        )
        assert "X_log2" in adata.uns["layer_provenance"]
        assert adata.uns["layer_provenance"]["X_log2"]["op"] == "log_transform"

    def test_no_collision_same_op(self):
        adata = self._make_adata()
        utils.update_layer_provenance(adata, "X_log2", op="log_transform", input_layer="X")
        result = utils.update_layer_provenance(
            adata, "X_log2", op="log_transform", input_layer="X"
        )
        assert result == "X_log2"

    def test_collision_different_input_adds_suffix(self, capsys):
        adata = self._make_adata()
        utils.update_layer_provenance(
            adata, "X_log2", op="log_transform", input_layer="X"
        )
        result = utils.update_layer_provenance(
            adata, "X_log2", op="log_transform", input_layer="X_norm_median"
        )
        assert result == "X_log2_1"
        assert "X_log2_1" in adata.uns["layer_provenance"]
        captured = capsys.readouterr()
        assert (
            "already exists" in captured.out.lower()
            or "collision" in captured.out.lower()
        )

    def test_multiple_collisions_increment_suffix(self):
        adata = self._make_adata()
        utils.update_layer_provenance(
            adata, "X_log2", op="log_transform", input_layer="X"
        )
        r1 = utils.update_layer_provenance(
            adata, "X_log2", op="log_transform", input_layer="X_norm_median"
        )
        r2 = utils.update_layer_provenance(
            adata, "X_log2", op="log_transform", input_layer="X_norm_sum"
        )
        assert r1 == "X_log2_1"
        assert r2 == "X_log2_2"

    def test_initialises_registry_if_missing(self):
        adata = self._make_adata()
        assert "layer_provenance" not in adata.uns
        utils.update_layer_provenance(
            adata, "X_log2", op="log_transform", input_layer="X"
        )
        assert "layer_provenance" in adata.uns

class TestResolveInputLayer:
    def _make_adata(self, current_X_layer=None):
        adata = AnnData(np.zeros((3, 3)))
        if current_X_layer is not None:
            adata.uns["current_X_layer"] = current_X_layer
        return adata

    def test_X_resolves_to_X_raw_when_set(self):
        adata = self._make_adata(current_X_layer="X_raw")
        assert utils.resolve_input_layer(adata, "X") == "X_raw"

    def test_X_resolves_to_current_after_normalize(self):
        adata = self._make_adata(current_X_layer="X_norm_median")
        assert utils.resolve_input_layer(adata, "X") == "X_norm_median"

    def test_explicit_layer_returned_unchanged(self):
        adata = self._make_adata(current_X_layer="X_norm_median")
        assert utils.resolve_input_layer(adata, "X_norm_median") == "X_norm_median"

    def test_fallback_when_key_missing(self):
        adata = self._make_adata()
        assert utils.resolve_input_layer(adata, "X") == "X_raw"

# ---------------------------------------------------------------------------
# UniProt retry/backoff and missing-ID warning (no network)
# ---------------------------------------------------------------------------
import requests
from scpviz.utils import id_maps as _id_maps


class _FakeResp:
    def __init__(self, status=200, text="", headers=None):
        self.status_code = status
        self.text = text
        self.headers = headers or {}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.exceptions.HTTPError(f"{self.status_code} error", response=self)


def _tsv(ids):
    return "Entry\tEntry Name\n" + "".join(f"{i}\t{i}_HUMAN\n" for i in ids)


@pytest.fixture
def uniprot_net(monkeypatch):
    """Patch id_maps requests.get/time.sleep; script = {id_tuple_or_'*': [responses...]}."""
    state = {"calls": [], "sleeps": [], "script": {}}

    def fake_get(url, params=None, timeout=None):
        ids = tuple(params["accessions"].split(","))
        state["calls"].append(ids)
        queue = state["script"].get(ids) or state["script"].get("*")
        resp = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(resp, str):  # "ok" -> TSV for the requested IDs
            return _FakeResp(200, _tsv(ids))
        return resp

    monkeypatch.setattr(_id_maps.requests, "get", fake_get)
    monkeypatch.setattr(_id_maps.time, "sleep", lambda s: state["sleeps"].append(s))
    return state


def _run_uniprot(ids, **kw):
    return utils.get_uniprot_fields(ids, search_fields=["id"], verbose=False, **kw)


def test_uniprot_success_no_sleep_no_warning(uniprot_net, capsys):
    uniprot_net["script"]["*"] = ["ok"]
    df = _run_uniprot(["P40925", "P40926"])
    out = capsys.readouterr().out
    assert sorted(df["accession"]) == ["P40925", "P40926"]
    assert uniprot_net["sleeps"] == []
    assert "retrying" not in out and "not returned" not in out


def test_uniprot_429_then_ok_honors_retry_after(uniprot_net, capsys):
    uniprot_net["script"]["*"] = [_FakeResp(429, headers={"Retry-After": "7"}), "ok"]
    df = _run_uniprot(["P40925"])
    out = capsys.readouterr().out
    assert list(df["accession"]) == ["P40925"]
    assert uniprot_net["sleeps"] == [7]
    assert "429" in out and "retrying in 7 s (attempt 1/" in out
    assert len(uniprot_net["calls"]) == 2


def test_uniprot_retry_after_capped_and_date_falls_back(uniprot_net):
    uniprot_net["script"]["*"] = [
        _FakeResp(429, headers={"Retry-After": "9999"}),
        _FakeResp(429, headers={"Retry-After": "Wed, 21 Oct 2026 07:28:00 GMT"}),
        "ok",
    ]
    _run_uniprot(["P40925"])
    assert uniprot_net["sleeps"] == [_id_maps._UNIPROT_BACKOFF_CAP, 4]


def test_uniprot_503_exponential_backoff(uniprot_net):
    uniprot_net["script"]["*"] = [_FakeResp(503), _FakeResp(503), _FakeResp(503), "ok"]
    df = _run_uniprot(["P40925"])
    assert list(df["accession"]) == ["P40925"]
    assert uniprot_net["sleeps"] == [2, 4, 8]


def test_uniprot_connection_error_retried(uniprot_net, monkeypatch):
    seq = [requests.exceptions.ConnectionError("boom"), "ok"]

    def flaky_get(url, params=None, timeout=None):
        item = seq.pop(0)
        if isinstance(item, Exception):
            raise item
        return _FakeResp(200, _tsv(params["accessions"].split(",")))

    monkeypatch.setattr(_id_maps.requests, "get", flaky_get)
    df = _run_uniprot(["P40925"])
    assert list(df["accession"]) == ["P40925"]
    assert uniprot_net["sleeps"] == [2]


@pytest.mark.parametrize("status", [400, 404])
def test_uniprot_non_transient_not_retried(uniprot_net, status):
    uniprot_net["script"]["*"] = [_FakeResp(status)]
    _run_uniprot(["P40925"])
    assert uniprot_net["sleeps"] == []
    assert uniprot_net["calls"] == [("P40925",)]


def test_uniprot_persistent_429_reports_missing(uniprot_net, monkeypatch, capsys):
    monkeypatch.setattr(_id_maps, "_UNIPROT_RETRY_MAX", 2)
    uniprot_net["script"]["*"] = [_FakeResp(429)]
    df = _run_uniprot(["P40925", "P40926"])
    out = capsys.readouterr().out
    assert df.empty
    assert uniprot_net["sleeps"][:2] == [2, 4]
    assert "2 of 2 requested IDs not returned by UniProt" in out
    assert "P40925" in out and "P40926" in out
    # already retried in the worker -> batch is not halved (no multiplied waits)
    assert len(uniprot_net["calls"]) == 3 and uniprot_net["sleeps"] == [2, 4]
    assert "Retrying as two smaller batches" not in out


def test_uniprot_non_transient_error_still_halves(uniprot_net, capsys):
    uniprot_net["script"][("P40925", "P40926")] = [_FakeResp(400)]
    uniprot_net["script"]["*"] = ["ok"]
    df = _run_uniprot(["P40925", "P40926"])
    out = capsys.readouterr().out
    assert sorted(df["accession"]) == ["P40925", "P40926"]
    assert "Retrying as two smaller batches" in out
    assert uniprot_net["sleeps"] == []


@pytest.mark.parametrize("standardize,col", [(True, "accession"), (False, "Entry")])
def test_uniprot_missing_warning_only_when_incomplete(uniprot_net, monkeypatch, capsys, standardize, col):
    monkeypatch.setattr(_id_maps, "_UNIPROT_RETRY_MAX", 1)
    uniprot_net["script"][("P40925",)] = ["ok"]
    uniprot_net["script"][("P40926",)] = [_FakeResp(429)]
    df = utils.get_uniprot_fields(
        ["P40925", "P40926"], search_fields=["id"], batch_size=1,
        verbose=False, standardize=standardize,
    )
    out = capsys.readouterr().out
    assert list(df[col]) == ["P40925"]
    assert "1 of 2 requested IDs not returned by UniProt (e.g. P40926)" in out

    uniprot_net["script"][("P40926",)] = ["ok"]
    utils.get_uniprot_fields(
        ["P40925", "P40926"], search_fields=["id"], batch_size=1,
        verbose=False, standardize=standardize,
    )
    assert "not returned" not in capsys.readouterr().out
