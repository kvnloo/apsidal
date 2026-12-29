"""Command-line interface for APSIDAL (`.pbx` inspection & single-cell cis-eQTL fine-mapping)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from ._insample import finemap_qtl
from ._pbx import pbx_summary


def _load_matrix(path: str) -> np.ndarray:
    p = Path(path)
    if p.suffix == ".npy":
        return np.asarray(np.load(p), dtype=np.float64)
    if p.suffix == ".npz":
        with np.load(p) as z:
            key = "X" if "X" in z.files else z.files[0]
            return np.asarray(z[key], dtype=np.float64)
    return np.asarray(np.loadtxt(p, delimiter="\t" if p.suffix in (".tsv", ".txt") else ","), dtype=np.float64)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="apsidal", description="APSIDAL fine-mapping & .pbx CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_info = sub.add_parser("pbx-info", help="Print JSON summary of a local or HTTP(S) .pbx file")
    p_info.add_argument("source", help="Path or HTTP(S) URL to a .pbx file")

    p_qtl = sub.add_parser("finemap-qtl", help="Fine-map cis-eQTL from genotypes + .pbx single-cell file")
    p_qtl.add_argument("--genotypes", required=True, help="Path to n x p genotype matrix (.npy/.npz/.tsv/.csv)")
    p_qtl.add_argument("--pbx", required=True, help="Path or HTTP(S) URL to a .pbx file")
    p_qtl.add_argument("--gene", required=True, help="Gene symbol or Ensembl gene ID")
    p_qtl.add_argument("--donor-col", default=None, help="Cell metadata column for donor pseudobulk")
    p_qtl.add_argument("--sample-ids", "--donors", "--donors-file", dest="sample_ids", default=None, help="Optional newline-delimited sample IDs matching genotype rows")
    p_qtl.add_argument("--cell-type-col", default=None, help="Cell metadata column for cell-type subsetting")
    p_qtl.add_argument("--cell-type", default=None, help="Cell-type value to retain")
    p_qtl.add_argument("--covariate-cols", default=None, help="Comma-separated cell metadata columns to include as covariates")
    p_qtl.add_argument("--aggregate", default="log1p_cpm", choices=["log1p_cpm", "mean_log1p_cp10k", "sum", "mean"])
    p_qtl.add_argument("--rank-int", action="store_true", help="Apply Blom rank-based inverse normal transformation")
    p_qtl.add_argument("--seed", type=int, default=1)
    p_qtl.add_argument("--out", default=None, help="Optional JSON output path (defaults to stdout)")

    args = parser.parse_args(argv)
    if args.cmd == "pbx-info":
        print(json.dumps(pbx_summary(args.source), indent=2))
        return 0

    X = _load_matrix(args.genotypes)
    sample_ids = None
    if args.sample_ids:
        sample_ids = [ln.strip() for ln in Path(args.sample_ids).read_text(encoding="utf-8").splitlines() if ln.strip()]
    cov_cols = [c.strip() for c in args.covariate_cols.split(",") if c.strip()] if args.covariate_cols else None
    res = finemap_qtl(
        X, args.pbx,
        gene=args.gene, donor_col=args.donor_col, sample_ids=sample_ids,
        cell_type_col=args.cell_type_col, cell_type=args.cell_type,
        covariate_cols=cov_cols, aggregate=args.aggregate, rank_int=args.rank_int,
        seed=int(args.seed),
    )
    payload: dict[str, Any] = {
        "gene_name": (res.diagnostics.get("pbx") or {}).get("gene_name"),
        "n_variants": int(len(res.pip)),
        "n_credible_sets": int(len(res.credible_sets)),
        "credible_sets": res.credible_sets,
        "max_pip": float(np.max(res.pip)) if len(res.pip) else 0.0,
        "top_variants": [
            {"index": int(i), "pip": float(res.pip[i]), "effect": float(res.beta_mean[i])}
            for i in np.argsort(-res.pip)[:10]
        ],
        "pbx": res.diagnostics.get("pbx"),
    }
    txt = json.dumps(payload, indent=2)
    if args.out:
        Path(args.out).write_text(txt + "\n", encoding="utf-8")
    else:
        print(txt)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
