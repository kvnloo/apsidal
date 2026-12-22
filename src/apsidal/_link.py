"""Calibrated probabilistic variant-to-gene (V2G) linking."""
from __future__ import annotations

import datetime
import math
from typing import Any

import numpy as np
import pandas as pd

_NON_REAL_SCALARS = (
    bool, np.bool_, complex, np.complexfloating,
    datetime.date, datetime.timedelta, np.datetime64, np.timedelta64,
)


def _reject_non_real_dtype(dt: Any, label: str) -> None:
    if (
        pd.api.types.is_bool_dtype(dt) or pd.api.types.is_complex_dtype(dt)
        or pd.api.types.is_datetime64_any_dtype(dt) or pd.api.types.is_timedelta64_dtype(dt)
    ):
        raise TypeError(f"Unsupported non-numeric {label} dtype: {dt}")


def _numeric_series_f64(ser: pd.Series, label: str) -> np.ndarray:
    """Convert a pandas Series to float64, mapping missing values to NaN and rejecting non-real inputs."""
    dt = ser.dtype
    if isinstance(dt, np.dtype) and dt.kind in ("f", "i", "u"):
        return ser.to_numpy(dtype=np.float64, copy=False)
    if isinstance(dt, pd.CategoricalDtype):
        _reject_non_real_dtype(dt.categories.dtype, label)
    else:
        _reject_non_real_dtype(dt, label)
        if pd.api.types.is_float_dtype(dt) or pd.api.types.is_integer_dtype(dt):
            return ser.to_numpy(dtype=np.float64, na_value=np.nan)
    if dt == object or isinstance(dt, pd.CategoricalDtype):
        if any(issubclass(t, _NON_REAL_SCALARS) for t in set(map(type, ser.to_numpy(copy=False)))):
            raise TypeError(f"Unsupported non-numeric {label} element in {dt} column")
    num = pd.to_numeric(ser, errors="raise")
    _reject_non_real_dtype(num.dtype, label)
    return num.to_numpy(dtype=np.float64, na_value=np.nan)


def _numeric_array_f64(arr: Any, label: str) -> np.ndarray:
    """Convert an array-like to float64 while rejecting bool, complex, and datetime/timedelta inputs."""
    raw = np.asarray(arr)
    if raw.dtype == np.float64:
        return raw
    if raw.dtype.kind in ("b", "c", "M", "m"):
        raise TypeError(f"Unsupported non-numeric {label} dtype: {raw.dtype}")
    if raw.dtype == object and any(issubclass(t, _NON_REAL_SCALARS) for t in set(map(type, raw.ravel()))):
        raise TypeError(f"Unsupported non-numeric {label} element in object array")
    return np.asarray(raw, dtype=np.float64)

def _strip_gene_version(gid: str) -> str:
    return str(gid).split(".")[0]


def _norm_chrom(chrom: Any) -> str:
    s = str(chrom).strip()
    if s[:3].lower() == "chr":
        s = s[3:]
    return s.upper()


def link_genes(
    finemap_result: Any,
    variant_pos: np.ndarray,
    genes: Any,
    chrom: int | str | None = None,
    eqtl_coloc: list[dict[str, Any]] | None = None,
    intaglio_links: Any = None,
    nomos_grn: Any = None,
    isocline_de: Any = None,
    is_coding: np.ndarray | None = None,
    is_exon: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute calibrated locus- and CS-level gene causal posteriors combining functional evidence."""
    pos = np.asarray(variant_pos, dtype=np.float64)
    p = pos.shape[0]
    pip_raw = np.asarray(finemap_result.pip, dtype=np.float64)
    if not np.all(np.isfinite(pos)):
        raise ValueError("variant_pos contains non-finite values")
    if pip_raw.shape != (p,):
        raise ValueError(f"variant_pos length {p} != pip length {pip_raw.shape[0]}")
    if not np.all(np.isfinite(pip_raw)):
        raise ValueError("finemap_result.pip contains non-finite values")
    pip = np.clip(pip_raw, 0.0, 1.0)

    if isinstance(genes, pd.DataFrame):
        gdf = genes.reset_index(drop=True)
    else:
        gdf = pd.DataFrame(genes)
    G = len(gdf)
    if G == 0:
        return {"gene_scores": [], "cs_attributions": [], "diagnostics": {"n_genes": 0, "n_cs": 0}}

    g_ids = [str(x) for x in gdf["gene_id"].tolist()]
    g_names = [str(x) for x in gdf["gene_name"].tolist()] if "gene_name" in gdf.columns else g_ids
    g_tss = np.asarray(gdf["tss"].to_numpy(dtype=np.float64))
    g_start = np.asarray(gdf["start"].to_numpy(dtype=np.float64)) if "start" in gdf.columns else g_tss
    g_end = np.asarray(gdf["end"].to_numpy(dtype=np.float64)) if "end" in gdf.columns else g_tss
    if not (np.all(np.isfinite(g_tss)) and np.all(np.isfinite(g_start)) and np.all(np.isfinite(g_end))):
        raise ValueError("genes coordinates (tss/start/end) contain non-finite values")

    id_to_idx = {_strip_gene_version(gid): i for i, gid in enumerate(g_ids)}
    name_to_idx = {gn: i for i, gn in enumerate(g_names)}

    coding_arr = np.asarray(is_coding, dtype=bool) if is_coding is not None else np.zeros(p, dtype=bool)
    exon_arr = np.asarray(is_exon, dtype=bool) if is_exon is not None else np.zeros(p, dtype=bool)
    if coding_arr.shape != (p,):
        raise ValueError(f"is_coding shape {coding_arr.shape} != ({p},)")
    if exon_arr.shape != (p,):
        raise ValueError(f"is_exon shape {exon_arr.shape} != ({p},)")

    # Variant-level evidence log-odds matrix E[g, j]
    # 1. Smooth TSS + gene-body power-law decay (3D Gaussian-polymer exponent 1.5,
    #    chromatin contact scale d0 = 10 kb): geometric mean of (1 + d_tss/d0) and
    #    (1 + d_body/d0), continuous across gene boundaries with no gene-length floor.
    d_tss = np.abs(pos[None, :] - g_tss[:, None])
    d_body = np.maximum(0.0, np.maximum(g_start[:, None] - pos[None, :], pos[None, :] - g_end[:, None]))
    in_body = d_body == 0.0
    d0 = 10_000.0
    decay = 0.75
    log_dist = -decay * (np.log1p(d_tss / d0) + np.log1p(d_body / d0))

    # 2. Coding and exonic variant-in-gene-body evidence (empirical biological priors)
    log_coding = np.where(in_body & coding_arr[None, :], 3.5, 0.0)
    log_exon = np.where(in_body & exon_arr[None, :] & (~coding_arr[None, :]), 1.2, 0.0)

    # Extract credible sets up front for CS-level eQTL colocalization and attribution
    css = list(getattr(finemap_result, "credible_sets", []) or [])
    cs_idx_list = [np.asarray(cs["indices"], dtype=np.int64) for cs in css]
    nonempty_cs_idx = [idx for idx in cs_idx_list if idx.size > 0]

    # 3. eQTL colocalization evidence (exact CS-level P(H4 on CS_c) = sum_{k in CS_c} pp_h4 * snp_pp_h4[k],
    #    falling back to gene-level pp_h4 when snp_pp_h4 is absent or no CS is called; no double-counting)
    eqtl_gene_pp = np.zeros(G, dtype=np.float64)
    eqtl_var_pp = np.zeros((G, p), dtype=np.float64)
    if eqtl_coloc:
        for item in eqtl_coloc:
            gid = _strip_gene_version(item.get("gene_id", ""))
            gi = id_to_idx.get(gid)
            if gi is None and "gene_name" in item:
                gi = name_to_idx.get(str(item["gene_name"]))
            if gi is None:
                continue
            pp4_raw = item.get("pp_h4", 0.0)
            if isinstance(pp4_raw, _NON_REAL_SCALARS):
                raise TypeError(f"Unsupported non-numeric eqtl_coloc pp_h4 type: {type(pp4_raw).__name__}")
            if pd.isna(pp4_raw):
                continue
            pp4_f = float(pp4_raw)
            if not math.isfinite(pp4_f):
                continue
            pp4 = float(np.clip(pp4_f, 0.0, 1.0))
            if pp4 > eqtl_gene_pp[gi]:
                eqtl_gene_pp[gi] = pp4
            sp = item.get("snp_pp_h4")
            used_snp = False
            if sp is not None:
                sp_raw = _numeric_array_f64(sp, "eqtl_coloc snp_pp_h4")
                if sp_raw.shape == (p,):
                    sp_arr = np.where(np.isfinite(sp_raw), np.clip(sp_raw, 0.0, 1.0), 0.0)
                    var_pp = pp4 * sp_arr
                    if nonempty_cs_idx:
                        eqtl_var_pp[gi] = np.maximum(eqtl_var_pp[gi], var_pp)
                        for idx in nonempty_cs_idx:
                            cs_pp = min(pp4, math.fsum(var_pp[idx].tolist()))
                            eqtl_var_pp[gi, idx] = np.maximum(eqtl_var_pp[gi, idx], cs_pp)
                        used_snp = True
            if not used_snp and pp4 > 0.0:
                eqtl_var_pp[gi] = np.maximum(eqtl_var_pp[gi], pp4)

    # 4. Chromatin accessibility-to-gene links (INTAGLIO format)
    log_intaglio = np.zeros((G, p), dtype=np.float64)
    if intaglio_links is not None and len(intaglio_links) > 0:
        idf = intaglio_links if isinstance(intaglio_links, pd.DataFrame) else pd.DataFrame(intaglio_links)
        chrom_str = None if chrom is None else _norm_chrom(chrom)
        chrom_match: dict[Any, bool] = {}
        check_int_types = any(
            not (isinstance(idf[c].dtype, np.dtype) and idf[c].dtype.kind in ("f", "i", "u"))
            for c in ("start", "end", "p_link")
            if c in idf.columns
        )
        for row in idf.itertuples(index=False):
            if chrom_str is not None and hasattr(row, "chrom"):
                raw_c = row.chrom
                key = raw_c if isinstance(raw_c, str) else str(raw_c)
                matched = chrom_match.get(key)
                if matched is None:
                    matched = _norm_chrom(key) == chrom_str
                    chrom_match[key] = matched
                if not matched:
                    continue
            gn = str(getattr(row, "gene_name", ""))
            gi = name_to_idx.get(gn)
            if gi is None and hasattr(row, "gene_id"):
                gi = id_to_idx.get(_strip_gene_version(str(row.gene_id)))
            if gi is None:
                continue
            st_raw = getattr(row, "start", -1.0)
            en_raw = getattr(row, "end", -1.0)
            pl_raw = getattr(row, "p_link", 0.0)
            if check_int_types:
                if isinstance(st_raw, _NON_REAL_SCALARS) or isinstance(en_raw, _NON_REAL_SCALARS) or isinstance(pl_raw, _NON_REAL_SCALARS):
                    raise TypeError("Unsupported non-numeric intaglio_links coordinate or p_link value")
                if pd.isna(st_raw) or pd.isna(en_raw) or pd.isna(pl_raw):
                    continue
            st = float(st_raw)
            en = float(en_raw)
            pl_f = float(pl_raw)
            if not (math.isfinite(st) and math.isfinite(en) and math.isfinite(pl_f)) or pl_f <= 0.0:
                continue
            pl = 0.999999 if pl_f > 0.999999 else pl_f
            hit = (pos >= st) & (pos <= en)
            if np.any(hit):
                # Zero-tuning log(1 + odds) = -log(1 - p_link)
                log_intaglio[gi, hit] = np.maximum(log_intaglio[gi, hit], -math.log1p(-pl))

    # 5. Gene-level regulatory network centrality (nomos GRNResult or DataFrame)
    log_grn = np.zeros(G, dtype=np.float64)
    if nomos_grn is not None:
        if hasattr(nomos_grn, "gene_names") and hasattr(nomos_grn, "weights"):
            wmat = np.abs(_numeric_array_f64(nomos_grn.weights, "GRN weights"))
            if wmat.ndim == 2 and wmat.shape[0] > 0:
                g_strength = np.max(wmat, axis=0)
                if not np.isfinite(g_strength).all():
                    for j in np.flatnonzero(~np.isfinite(g_strength)):
                        col = wmat[:, j]
                        fin = np.isfinite(col)
                        g_strength[j] = float(np.max(col[fin])) if np.any(fin) else 0.0
            else:
                g_strength = np.zeros(0, dtype=np.float64)
            for gn, val in zip(nomos_grn.gene_names, g_strength.tolist()):
                gi = name_to_idx.get(gn if isinstance(gn, str) else str(gn))
                if gi is not None and val > 0.0:
                    v = math.log1p(val if val < 1.0 else 1.0)
                    if v > log_grn[gi]:
                        log_grn[gi] = v
        elif isinstance(nomos_grn, pd.DataFrame) and len(nomos_grn) > 0:
            gcol = "target" if "target" in nomos_grn.columns else ("gene_name" if "gene_name" in nomos_grn.columns else None)
            wcol = "weight" if "weight" in nomos_grn.columns else None
            if gcol and wcol:
                w_arr = _numeric_series_f64(nomos_grn[wcol], "GRN weight")
                for gn, val_f in zip(nomos_grn[gcol].to_numpy(), w_arr.tolist()):
                    gi = name_to_idx.get(gn if isinstance(gn, str) else str(gn))
                    if gi is not None and math.isfinite(val_f):
                        av = -val_f if val_f < 0.0 else val_f
                        v = math.log1p(av if av < 1.0 else 1.0)
                        if v > log_grn[gi]:
                            log_grn[gi] = v

    # 6. Differential expression / lfsr support (Isocline IsoclineResult or DataFrame)
    log_de = np.zeros(G, dtype=np.float64)
    if isocline_de is not None:
        tdf = isocline_de.table if hasattr(isocline_de, "table") else isocline_de
        if isinstance(tdf, pd.DataFrame) and len(tdf) > 0:
            gcol = "gene" if "gene" in tdf.columns else ("gene_name" if "gene_name" in tdf.columns else None)
            scol = "lfsr" if "lfsr" in tdf.columns else ("padj" if "padj" in tdf.columns else None)
            if gcol and scol:
                s_arr = _numeric_series_f64(tdf[scol], f"DE {scol}")
                for gn, val_f in zip(tdf[gcol].to_numpy(), s_arr.tolist()):
                    gi = name_to_idx.get(gn if isinstance(gn, str) else str(gn))
                    if gi is not None and math.isfinite(val_f):
                        prob_de = 0.0 if val_f >= 1.0 else (1.0 if val_f <= 0.0 else 1.0 - val_f)
                        v = math.log1p(prob_de)
                        if v > log_de[gi]:
                            log_de[gi] = v

    # Combine per-variant gene posterior P(g | variant j is causal)
    # Zero-tuning eQTL colocalization log(1 + odds) = -log(1 - q_eqtl)
    log_eqtl_var = -np.log1p(-np.clip(eqtl_var_pp, 0.0, 0.999999))  # upper clip avoids -log(0) at p=1
    logits_gj = (
        log_dist
        + log_coding
        + log_exon
        + log_intaglio
        + log_eqtl_var
        + log_grn[:, None]
        + log_de[:, None]
    )
    # Include empirical-Bayes unmapped/non-regulatory background state g = 0
    # with sublinear tempered mean contact weight mean(w**decay) so gene-desert
    # false positives are damped while preserving sum_g P(g | j) < 1 and
    # cross-element activity scaling (reuses decay = 0.75 as outer tempering exponent).
    if p > 0:
        w0 = np.mean(np.sort(np.exp(decay * log_dist), axis=0), axis=0, keepdims=True)
        log_w0 = np.log(np.maximum(w0, 1e-300))
        mx = np.maximum(np.max(logits_gj, axis=0, keepdims=True), log_w0)
        ex = np.exp(logits_gj - mx)
        denom = np.sum(np.sort(ex, axis=0), axis=0, keepdims=True) + np.exp(log_w0 - mx)
        p_g_given_j = ex / np.maximum(denom, 1e-12)
    else:
        p_g_given_j = np.zeros((G, 0), dtype=np.float64)

    # Per-CS attribution
    cs_attributions: list[dict[str, Any]] = []
    alpha = np.asarray(getattr(finemap_result, "alpha", np.zeros((0, p))), dtype=np.float64)
    for cs_i, (cs, idx) in enumerate(zip(css, cs_idx_list)):
        if idx.size == 0:
            continue
        comp = int(cs.get("component", -1))
        if 0 <= comp < alpha.shape[0]:
            w_j = alpha[comp, idx]
        else:
            w_j = pip[idx]
        w_sum = float(np.sum(w_j))
        if w_sum <= 1e-12:
            w_j = np.full(len(idx), 1.0 / len(idx))
        else:
            w_j = w_j / w_sum
        p_g_cs = np.sum(p_g_given_j[:, idx] * w_j[None, :], axis=1)
        cs_attributions.append({
            "cs_index": int(cs_i),
            "component": comp,
            "gene_posteriors": {g_names[g]: float(p_g_cs[g]) for g in range(G)},
            "top_gene": g_names[int(np.argmax(p_g_cs))],
            "top_posterior": float(np.max(p_g_cs)),
        })

    # Locus-level gene posterior via exact law of total probability over mutually exclusive
    # variants within a credible set, normalized by max(1.0, pip_sum) when multiple signals exist.
    pip_sum = float(np.sum(pip))
    if pip_sum > 1e-12:
        post_g = np.sum(p_g_given_j * pip[None, :], axis=1) / max(1.0, pip_sum)
        log_ev_g = np.sum(logits_gj * pip[None, :], axis=1) / pip_sum
    else:
        post_g = np.zeros(G, dtype=np.float64)
        log_ev_g = np.zeros(G, dtype=np.float64)

    # Normalize safely to guarantee sum <= 1.0
    tot = math.fsum(post_g.tolist())
    if tot > 1.0:
        post_g = post_g / tot

    gene_scores = []
    for g in range(G):
        gene_scores.append({
            "gene_id": g_ids[g],
            "gene_name": g_names[g],
            "posterior": float(post_g[g]),
            "log_evidence": float(log_ev_g[g]),
            "min_dist_tss": float(np.min(d_tss[g])) if p > 0 else 0.0,
            "max_eqtl_pp_h4": float(eqtl_gene_pp[g]),
            "has_coding_variant": bool(np.any(in_body[g] & coding_arr)),
        })
    gene_scores.sort(key=lambda d: (-d["posterior"], d["min_dist_tss"]))

    return {
        "gene_scores": gene_scores,
        "cs_attributions": cs_attributions,
        "diagnostics": {
            "n_genes": int(G),
            "n_variants": int(p),
            "n_cs": int(len(css)),
            "pip_sum": float(pip_sum),
            "posterior_sum": float(np.sum(post_g)),
            "n_eqtl_coloc": int(len(eqtl_coloc)) if eqtl_coloc else 0,
        },
    }
