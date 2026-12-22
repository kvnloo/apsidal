"""Regression tests guarding link_genes against non-finite evidence values."""
from __future__ import annotations

import json
import math
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

import apsidal


def _ar1(p: int, rho: float) -> np.ndarray:
    idx = np.arange(p)
    R = rho ** np.abs(idx[:, None] - idx[None, :])
    return 0.5 * (R + R.T)


def _fixture():
    p = 20
    R = _ar1(p, 0.75)
    z = 10.0 * R[:, 5]
    fm = apsidal.finemap(z, R)
    pos = np.arange(100_000, 100_000 + p * 1000, 1000, dtype=np.float64)
    genes = pd.DataFrame({
        "gene_id": ["ENSG1", "ENSG2"],
        "gene_name": ["G1", "G2"],
        "tss": [105_000.0, 115_000.0],
        "start": [104_000.0, 114_000.0],
        "end": [108_000.0, 118_000.0],
    })
    return fm, pos, genes


def _by_name(out: dict) -> dict[str, float]:
    return {g["gene_name"]: float(g["posterior"]) for g in out["gene_scores"]}


def test_link_genes_ignores_nan_and_na_in_eqtl_coloc_and_intaglio():
    """Non-finite or pd.NA pp_h4, snp_pp_h4, or p_link entries must not poison link_genes posteriors."""
    fm, pos, genes = _fixture()
    base = _by_name(apsidal.link_genes(fm, pos, genes))

    # 1. NaN and pd.NA pp_h4 in eqtl_coloc are skipped cleanly
    for bad_pp4 in (float("nan"), pd.NA):
        out_pp4 = apsidal.link_genes(
            fm, pos, genes,
            eqtl_coloc=[{"gene_id": "ENSG1", "pp_h4": bad_pp4, "snp_pp_h4": fm.pip}],
        )
        json.dumps(out_pp4, allow_nan=False)
        scores = _by_name(out_pp4)
        assert all(math.isfinite(v) for v in scores.values())
        assert abs(scores["G1"] - base["G1"]) < 1e-12

    # 2. NaN entry inside snp_pp_h4 is treated as 0.0 (exact match to explicit 0.0)
    sp_nan = fm.pip.copy()
    sp_nan[0] = np.nan
    sp_zero = fm.pip.copy()
    sp_zero[0] = 0.0
    out_sp = apsidal.link_genes(
        fm, pos, genes,
        eqtl_coloc=[{"gene_id": "ENSG1", "pp_h4": 0.9, "snp_pp_h4": sp_nan}],
    )
    out_sp0 = apsidal.link_genes(
        fm, pos, genes,
        eqtl_coloc=[{"gene_id": "ENSG1", "pp_h4": 0.9, "snp_pp_h4": sp_zero}],
    )
    json.dumps(out_sp, allow_nan=False)
    assert abs(_by_name(out_sp)["G1"] - _by_name(out_sp0)["G1"]) < 1e-12
    assert abs(_by_name(out_sp)["G2"] - _by_name(out_sp0)["G2"]) < 1e-12

    # 3. Positive control: finite INTAGLIO link on chrom="chr1" with chrom=1 raises G2 posterior
    idf_pos = pd.DataFrame({
        "chrom": ["chr1"],
        "start": [104_000.0],
        "end": [106_000.0],
        "gene_name": ["G2"],
        "p_link": [0.8],
    })
    pos_scores = _by_name(apsidal.link_genes(fm, pos, genes, chrom=1, intaglio_links=idf_pos))
    assert pos_scores["G2"] > base["G2"] + 0.01

    # 4. NaN and nullable Float64 pd.NA p_link on the exact same matched row are skipped cleanly
    for idf_bad in (
        pd.DataFrame({"chrom": ["chr1"], "start": [104_000.0], "end": [106_000.0], "gene_name": ["G2"], "p_link": [float("nan")]}),
        pd.DataFrame({"chrom": ["chr1"], "start": pd.array([104_000.0], dtype="Float64"), "end": pd.array([106_000.0], dtype="Float64"), "gene_name": ["G2"], "p_link": pd.array([pd.NA], dtype="Float64")}),
    ):
        out_int = apsidal.link_genes(fm, pos, genes, chrom=1, intaglio_links=idf_bad)
        json.dumps(out_int, allow_nan=False)
        scores = _by_name(out_int)
        assert all(math.isfinite(v) for v in scores.values())
        assert abs(scores["G2"] - base["G2"]) < 1e-12


def test_link_genes_rejects_nonfinite_pip():
    """Non-finite finemap_result.pip raises ValueError rather than propagating NaN."""
    fm, pos, genes = _fixture()
    bad_pip = fm.pip.copy()
    bad_pip[0] = np.nan
    with pytest.raises(ValueError, match="pip"):
        apsidal.link_genes(replace(fm, pip=bad_pip), pos, genes)


def test_link_genes_nomos_grn_ignores_nan_inf_and_pd_na():
    """Non-finite entries in nomos_grn.weights or DataFrame weights must not wipe out finite TF links."""
    from types import SimpleNamespace

    fm, pos, genes = _fixture()
    w_clean = np.array([[0.9, 0.0], [0.0, 0.2]], dtype=np.float64)
    w_dirty = np.array([[0.9, np.inf], [np.nan, 0.2]], dtype=np.float64)

    out_clean = apsidal.link_genes(
        fm, pos, genes, nomos_grn=SimpleNamespace(gene_names=["G1", "G2"], weights=w_clean),
    )
    out_dirty = apsidal.link_genes(
        fm, pos, genes, nomos_grn=SimpleNamespace(gene_names=["G1", "G2"], weights=w_dirty),
    )
    json.dumps(out_dirty, allow_nan=False)
    assert abs(_by_name(out_dirty)["G1"] - _by_name(out_clean)["G1"]) < 1e-12
    assert abs(_by_name(out_dirty)["G2"] - _by_name(out_clean)["G2"]) < 1e-12

    df_na = pd.DataFrame({
        "target": ["G1", "G1", "G2"],
        "weight": pd.array([0.9, pd.NA, 0.2], dtype="Float64"),
    })
    out_df = apsidal.link_genes(fm, pos, genes, nomos_grn=df_na)
    assert abs(_by_name(out_df)["G1"] - _by_name(out_clean)["G1"]) < 1e-12


def test_link_genes_intaglio_chrom_case_insensitive():
    """Mixed-case chromosome prefixes (Chr1/CHR1/chr1/1, chrX/chrx) match identically."""
    fm, pos, genes = _fixture()
    base = _by_name(apsidal.link_genes(fm, pos, genes))
    ref = _by_name(
        apsidal.link_genes(
            fm, pos, genes, chrom="chr1",
            intaglio_links=pd.DataFrame({
                "chrom": ["chr1"], "start": [104_000.0], "end": [106_000.0], "gene_name": ["G2"], "p_link": [0.85],
            }),
        )
    )
    assert ref["G2"] > base["G2"] + 0.01

    for q_chrom, row_chrom in [("chr1", "Chr1"), ("CHR1", "1"), (1, "CHR1"), ("chrX", "chrx")]:
        got = _by_name(
            apsidal.link_genes(
                fm, pos, genes, chrom=q_chrom,
                intaglio_links=pd.DataFrame({
                    "chrom": [row_chrom], "start": [104_000.0], "end": [106_000.0], "gene_name": ["G2"], "p_link": [0.85],
                }),
            )
        )
        assert abs(got["G2"] - ref["G2"]) < 1e-12


def test_link_genes_skips_empty_credible_set():
    """An empty credible set indices array must not raise ZeroDivisionError."""
    fm, pos, genes = _fixture()
    fm_with_empty = replace(
        fm,
        credible_sets=[{"indices": [], "component": 0}, *list(fm.credible_sets)],
    )
    out = apsidal.link_genes(fm_with_empty, pos, genes)
    assert len(out["cs_attributions"]) == len(fm.credible_sets)


def test_link_genes_df_grn_fails_closed_and_chrom_cache_key_isolated():
    fm, pos, genes = _fixture()
    base = _by_name(apsidal.link_genes(fm, pos, genes))
    for bad_w in (["high"], ["0,9"], pd.to_datetime(["2026-01-01"]), [1 + 2j], pd.Series([1 + 2j], dtype=object)):
        with pytest.raises((ValueError, TypeError)):
            apsidal.link_genes(fm, pos, genes, nomos_grn=pd.DataFrame({"target": ["G1"], "weight": bad_w}))

    # Mixed True / 1 / NaN / unhashable chrom values must not collide or raise TypeError
    links = pd.DataFrame({
        "chrom": [True, 1, float("nan"), ["1"]],
        "gene_name": ["G2", "G1", "G2", "G2"],
        "start": [104_000, 104_000, 104_000, 104_000],
        "end": [106_000, 106_000, 106_000, 106_000],
        "p_link": [0.9, 0.9, 0.9, 0.9],
    })
    out = apsidal.link_genes(fm, pos, genes, chrom="chr1", intaglio_links=links)
    scores = _by_name(out)
    assert scores["G1"] > base["G1"]
    assert scores["G2"] < base["G2"]


def test_link_genes_isocline_de_nullable_and_text_nan_missing():
    """isocline_de treats pd.NA, None, pd.NaT, non-finite, and text nan scores as missing."""
    fm, pos, genes = _fixture()
    ref = _by_name(apsidal.link_genes(fm, pos, genes, isocline_de=pd.DataFrame({"gene": ["G1"], "lfsr": [0.05]})))
    assert ref["G1"] > _by_name(apsidal.link_genes(fm, pos, genes))["G1"]
    for col in (
        pd.array([0.05, pd.NA], dtype="Float64"),
        pd.Series([0.05, None], dtype=object),
        pd.Series([0.05, pd.NA], dtype=object),
        pd.Series([0.05, pd.NaT], dtype=object),
        pd.Series(["0.05", "nan"], dtype=object),
        pd.Series(["0.05", "NaN"]),
        pd.Series(pd.Categorical(["0.05", "nan"])),
        pd.Series([0.05, np.nan]),
        pd.Series([0.05, np.inf]),
    ):
        out = apsidal.link_genes(fm, pos, genes, isocline_de=pd.DataFrame({"gene": ["G1", "G2"], "lfsr": col}))
        json.dumps(out, allow_nan=False)
        scores = _by_name(out)
        assert abs(scores["G1"] - ref["G1"]) < 1e-12 and abs(scores["G2"] - ref["G2"]) < 1e-12


def test_link_genes_isocline_de_rejects_non_real_and_malformed():
    """isocline_de rejects boolean, complex, temporal (including duration[pyarrow]), and malformed strings."""
    import importlib.util

    fm, pos, genes = _fixture()
    bad_cols = [
        np.array([False, True], dtype=bool),
        pd.array([False, pd.NA], dtype="boolean"),
        pd.Series([False, 0.05], dtype=object),
        np.array([0.05 + 0j, 0.5 + 1j], dtype=np.complex128),
        pd.Series([0.05, np.complex128(0.5 + 1j)], dtype=object),
        pd.to_datetime(["2026-01-01", "2026-01-02"]),
        pd.to_timedelta(["1D", "2D"]),
        pd.Series(["0.05", "bad"]),
    ]
    if importlib.util.find_spec("pyarrow") is not None:
        bad_cols.append(pd.Series([pd.Timedelta("1D"), pd.Timedelta("2D")], dtype="duration[ns][pyarrow]"))
        bad_cols.append(pd.Series([False, True], dtype="bool[pyarrow]"))
    for bad in bad_cols:
        with pytest.raises((TypeError, ValueError)):
            apsidal.link_genes(fm, pos, genes, isocline_de=pd.DataFrame({"gene": ["G1", "G2"], "lfsr": bad}))


def test_link_genes_grn_accepts_boolean_and_rejects_other_non_real():
    """Boolean GRN adjacency matrices/columns stay valid (1.0/0.0) while complex/temporal inputs fail closed."""
    import importlib.util
    from types import SimpleNamespace

    fm, pos, genes = _fixture()
    ref_mat = _by_name(apsidal.link_genes(
        fm, pos, genes,
        nomos_grn=SimpleNamespace(gene_names=["G1", "G2"], weights=np.array([[1.0, 0.0], [0.0, 0.0]])),
    ))
    for wmat in (
        np.array([[True, False], [False, False]], dtype=bool),
        np.array([[True, False], [False, None]], dtype=object),
    ):
        got = _by_name(apsidal.link_genes(fm, pos, genes, nomos_grn=SimpleNamespace(gene_names=["G1", "G2"], weights=wmat)))
        assert abs(got["G1"] - ref_mat["G1"]) < 1e-12 and abs(got["G2"] - ref_mat["G2"]) < 1e-12

    for wcol in (
        np.array([True, False], dtype=bool),
        pd.array([True, pd.NA], dtype="boolean"),
        pd.Series([True, False], dtype=object),
    ):
        got = _by_name(apsidal.link_genes(fm, pos, genes, nomos_grn=pd.DataFrame({"target": ["G1", "G2"], "weight": wcol})))
        assert abs(got["G1"] - ref_mat["G1"]) < 1e-12 and abs(got["G2"] - ref_mat["G2"]) < 1e-12

    with pytest.raises(TypeError):
        apsidal.link_genes(
            fm, pos, genes,
            nomos_grn=SimpleNamespace(gene_names=["G1", "G2"], weights=np.array([[0.9 + 1j, 0.0], [0.0, 0.2]])),
        )
    bad_df_cols = [pd.to_timedelta(["1D", "2D"]), pd.Series([0.5, 1 + 2j], dtype=object)]
    if importlib.util.find_spec("pyarrow") is not None:
        bad_df_cols.append(pd.Series([pd.Timedelta("1D"), pd.Timedelta("2D")], dtype="duration[ns][pyarrow]"))
    for bad in bad_df_cols:
        with pytest.raises(TypeError):
            apsidal.link_genes(fm, pos, genes, nomos_grn=pd.DataFrame({"target": ["G1", "G2"], "weight": bad}))


def test_link_genes_eqtl_coloc_nat_missing_and_non_real_guards():
    """eqtl_coloc skips pd.NaT as missing and rejects boolean/complex/temporal inputs."""
    fm, pos, genes = _fixture()
    base = _by_name(apsidal.link_genes(fm, pos, genes))
    out_nat = apsidal.link_genes(fm, pos, genes, eqtl_coloc=[{"gene_id": "ENSG1", "pp_h4": pd.NaT}])
    assert abs(_by_name(out_nat)["G1"] - base["G1"]) < 1e-12
    for bad_eqtl in (
        {"gene_id": "ENSG1", "pp_h4": True},
        {"gene_id": "ENSG1", "pp_h4": np.complex128(0.9 + 1j)},
        {"gene_id": "ENSG1", "pp_h4": pd.Timestamp("2026-01-01")},
        {"gene_id": "ENSG1", "pp_h4": 0.9, "snp_pp_h4": np.ones(len(pos), dtype=bool)},
        {"gene_id": "ENSG1", "pp_h4": 0.9, "snp_pp_h4": np.full(len(pos), 0.1 + 1j, dtype=np.complex128)},
    ):
        with pytest.raises(TypeError):
            apsidal.link_genes(fm, pos, genes, eqtl_coloc=[bad_eqtl])


def test_link_genes_intaglio_nat_duplicate_cols_and_non_real_guards():
    """intaglio_links skips pd.NaT, uses first duplicate column, and rejects non-real values."""
    fm, pos, genes = _fixture()
    base = _by_name(apsidal.link_genes(fm, pos, genes))
    nat_df = pd.DataFrame({"chrom": ["chr1"], "start": pd.Series([104_000.0], dtype=object), "end": [106_000.0], "gene_name": ["G2"], "p_link": pd.Series([pd.NaT], dtype=object)})
    assert abs(_by_name(apsidal.link_genes(fm, pos, genes, chrom="chr1", intaglio_links=nat_df))["G2"] - base["G2"]) < 1e-12

    dup_df = pd.concat([
        pd.DataFrame({"chrom": ["chr1"], "start": [104_000.0], "end": [106_000.0], "gene_name": ["G2"], "p_link": [0.9]}),
        pd.DataFrame({"start": [0.0], "end": [1.0], "p_link": [0.0]}),
    ], axis=1)
    ref_int = _by_name(apsidal.link_genes(fm, pos, genes, chrom="chr1", intaglio_links=dup_df.iloc[:, :5]))
    got_dup = _by_name(apsidal.link_genes(fm, pos, genes, chrom="chr1", intaglio_links=dup_df))
    assert abs(got_dup["G2"] - ref_int["G2"]) < 1e-12 and got_dup["G2"] > base["G2"]

    for bad_pl in (True, np.complex128(0.8 + 1j), pd.Timestamp("2026-01-01")):
        with pytest.raises(TypeError):
            apsidal.link_genes(
                fm, pos, genes, chrom="chr1",
                intaglio_links=pd.DataFrame({"chrom": ["chr1"], "start": [104_000.0], "end": [106_000.0], "gene_name": ["G2"], "p_link": [bad_pl]}),
            )
def test_link_genes_nullable_int_keys_with_pd_na_chunk_order_invariant():
    """Nullable integer keys (Int64 / int64[pyarrow]) with pd.NA must not cast to '1.0' or depend on row order."""
    import importlib.util

    fm, pos, genes = _fixture()
    genes_num = genes.copy()
    genes_num["gene_name"] = ["1", "2"]
    base = _by_name(apsidal.link_genes(fm, pos, genes_num))
    n_pad = 5000  # spans > 4,096-row chunks

    # INTAGLIO chrom & gene_name as Int64 with pd.NA in the same chunk as matched row
    int_base = pd.DataFrame({
        "chrom": pd.array([1] + [2] * n_pad, dtype="Int64"),
        "gene_name": pd.array([2] + [99] * n_pad, dtype="Int64"),
        "start": [104_000.0] + [1.0] * n_pad,
        "end": [106_000.0] + [2.0] * n_pad,
        "p_link": [0.85] + [0.1] * n_pad,
    })
    int_with_na = int_base.copy()
    int_with_na.loc[10, "chrom"] = pd.NA
    int_with_na.loc[11, "gene_name"] = pd.NA
    int_shuffled = int_with_na.iloc[::-1].reset_index(drop=True)

    ref_int = _by_name(apsidal.link_genes(fm, pos, genes_num, chrom="chr1", intaglio_links=int_base))
    got_na = _by_name(apsidal.link_genes(fm, pos, genes_num, chrom="chr1", intaglio_links=int_with_na))
    got_shuf = _by_name(apsidal.link_genes(fm, pos, genes_num, chrom="chr1", intaglio_links=int_shuffled))
    assert np.isclose(got_na["2"], ref_int["2"])
    assert np.isclose(got_shuf["2"], ref_int["2"])
    assert got_na["2"] > base["2"] + 0.01

    # isocline_de gene column as Int64 with pd.NA across >4,096 rows
    de_base = pd.DataFrame({
        "gene": pd.array([2] + [99] * n_pad, dtype="Int64"),
        "lfsr": [0.05] + [0.5] * n_pad,
    })
    de_with_na = de_base.copy()
    de_with_na.loc[10, "gene"] = pd.NA
    de_shuf = de_with_na.iloc[::-1].reset_index(drop=True)
    ref_de = _by_name(apsidal.link_genes(fm, pos, genes_num, isocline_de=de_base))
    got_de_na = _by_name(apsidal.link_genes(fm, pos, genes_num, isocline_de=de_with_na))
    got_de_shuf = _by_name(apsidal.link_genes(fm, pos, genes_num, isocline_de=de_shuf))
    assert np.isclose(got_de_na["2"], ref_de["2"])
    assert np.isclose(got_de_shuf["2"], ref_de["2"])
    assert got_de_na["2"] > base["2"] + 0.01

    if importlib.util.find_spec("pyarrow") is not None:
        int_pa = pd.DataFrame({
            "chrom": pd.Series([1, pd.NA] + [2] * n_pad, dtype="int64[pyarrow]"),
            "gene_name": pd.Series([2, pd.NA] + [99] * n_pad, dtype="int64[pyarrow]"),
            "start": [104_000.0, 1.0] + [1.0] * n_pad,
            "end": [106_000.0, 2.0] + [2.0] * n_pad,
            "p_link": [0.85, 0.1] + [0.1] * n_pad,
        })
        got_pa = _by_name(apsidal.link_genes(fm, pos, genes_num, chrom="chr1", intaglio_links=int_pa))
        assert np.isclose(got_pa["2"], ref_int["2"])


def test_link_genes_grn_np_matrix_and_blank_string_weight():
    """np.matrix GRN weights (e.g. scipy sparse .todense()) and blank string '' GRN DataFrame weights match main."""
    from types import SimpleNamespace
    import scipy.sparse as sp

    fm, pos, genes = _fixture()
    base = _by_name(apsidal.link_genes(fm, pos, genes))
    w_arr = np.array([[0.9, 0.0, 0.8], [0.0, 0.2, 0.9]], dtype=np.float64)
    # Include a non-locus leading gene so 2D np.matrix column-max bugs silently drop evidence or fail
    ref = _by_name(apsidal.link_genes(
        fm, pos, genes,
        nomos_grn=SimpleNamespace(gene_names=["OTHER", "G1", "G2"], weights=w_arr),
    ))
    got_mat = _by_name(apsidal.link_genes(
        fm, pos, genes,
        nomos_grn=SimpleNamespace(gene_names=["OTHER", "G1", "G2"], weights=sp.csr_matrix(w_arr).todense()),
    ))
    assert np.isclose(got_mat["G1"], ref["G1"])
    assert np.isclose(got_mat["G2"], ref["G2"])
    assert got_mat["G2"] > base["G2"] + 0.01

    # Blank string '' in GRN DataFrame weight treated as missing (matching main's pd.to_numeric)
    ref_df = _by_name(apsidal.link_genes(
        fm, pos, genes,
        nomos_grn=pd.DataFrame({"target": ["G2"], "weight": [0.8]}),
    ))
    for w_col in (
        pd.Series(["0.8", ""], dtype=object),
        pd.Series(["0.8", ""], dtype="string"),
    ):
        got_df = _by_name(apsidal.link_genes(
            fm, pos, genes,
            nomos_grn=pd.DataFrame({"target": ["G2", "G1"], "weight": w_col}),
        ))
        assert np.isclose(got_df["G1"], ref_df["G1"])
        assert np.isclose(got_df["G2"], ref_df["G2"])
    with pytest.raises(ValueError):
        apsidal.link_genes(
            fm, pos, genes,
            nomos_grn=pd.DataFrame({"target": ["G2", "G1"], "weight": pd.Series(["0.8", "  "], dtype=object)}),
        )


def test_link_genes_categorical_integer_keys_with_none_order_invariant():
    """Integer pd.Categorical keys with None stay '1' (not '1.0') across >4,096-row chunks for INTAGLIO, DE, and GRN."""
    fm, pos, genes = _fixture()
    genes_num = genes.copy()
    genes_num["gene_name"] = ["1", "2"]
    base = _by_name(apsidal.link_genes(fm, pos, genes_num))
    n_pad = 4500

    # 1. INTAGLIO chrom & gene_name as integer pd.Categorical with None
    int_ref_df = pd.DataFrame({
        "chrom": [1] + [2] * n_pad,
        "gene_name": [2] + [99] * n_pad,
        "start": [104_000.0] + [1.0] * n_pad,
        "end": [106_000.0] + [2.0] * n_pad,
        "p_link": [0.85] + [0.1] * n_pad,
    })
    int_cat = pd.DataFrame({
        "chrom": pd.Categorical([1, None] + [2] * (n_pad - 1)),
        "gene_name": pd.Categorical([2, None] + [99] * (n_pad - 1)),
        "start": [104_000.0] + [1.0] * n_pad,
        "end": [106_000.0] + [2.0] * n_pad,
        "p_link": [0.85] + [0.1] * n_pad,
    })
    int_cat_shuf = int_cat.iloc[::-1].reset_index(drop=True)
    ref_int = _by_name(apsidal.link_genes(fm, pos, genes_num, chrom="chr1", intaglio_links=int_ref_df))
    got_int = _by_name(apsidal.link_genes(fm, pos, genes_num, chrom="chr1", intaglio_links=int_cat))
    got_int_shuf = _by_name(apsidal.link_genes(fm, pos, genes_num, chrom="chr1", intaglio_links=int_cat_shuf))
    assert np.isclose(got_int["2"], ref_int["2"])
    assert np.isclose(got_int_shuf["2"], ref_int["2"])
    assert got_int["2"] > base["2"] + 0.01

    # 2. isocline_de gene as integer pd.Categorical with None
    de_ref_df = pd.DataFrame({"gene": [2] + [99] * n_pad, "lfsr": [0.05] + [0.5] * n_pad})
    de_cat = pd.DataFrame({
        "gene": pd.Categorical([2, None] + [99] * (n_pad - 1)),
        "lfsr": [0.05] + [0.5] * n_pad,
    })
    de_cat_shuf = de_cat.iloc[::-1].reset_index(drop=True)
    ref_de = _by_name(apsidal.link_genes(fm, pos, genes_num, isocline_de=de_ref_df))
    got_de = _by_name(apsidal.link_genes(fm, pos, genes_num, isocline_de=de_cat))
    got_de_shuf = _by_name(apsidal.link_genes(fm, pos, genes_num, isocline_de=de_cat_shuf))
    assert np.isclose(got_de["2"], ref_de["2"])
    assert np.isclose(got_de_shuf["2"], ref_de["2"])
    assert got_de["2"] > base["2"] + 0.01

    # 3. nomos_grn target as integer pd.Categorical with None
    grn_ref_df = pd.DataFrame({"target": [2] + [99] * n_pad, "weight": [0.85] + [0.1] * n_pad})
    grn_cat = pd.DataFrame({
        "target": pd.Categorical([2, None] + [99] * (n_pad - 1)),
        "weight": [0.85] + [0.1] * n_pad,
    })
    grn_cat_shuf = grn_cat.iloc[::-1].reset_index(drop=True)
    ref_grn = _by_name(apsidal.link_genes(fm, pos, genes_num, nomos_grn=grn_ref_df))
    got_grn = _by_name(apsidal.link_genes(fm, pos, genes_num, nomos_grn=grn_cat))
    got_grn_shuf = _by_name(apsidal.link_genes(fm, pos, genes_num, nomos_grn=grn_cat_shuf))
    assert np.isclose(got_grn["2"], ref_grn["2"])
    assert np.isclose(got_grn_shuf["2"], ref_grn["2"])
    assert got_grn["2"] > base["2"] + 0.01
