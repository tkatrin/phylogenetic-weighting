from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.end_to_end_benchmark import write_raw_family_fastas
from analysis.phylo_local import parse_pandit_families


EXPECTED_FAMILIES = {
    "train": 180,
    "validation": 60,
    "test": 60,
}


def prepare_full_split(
    result_dir: str | Path,
    pandit_path: str | Path,
    output_dir: str | Path,
) -> dict:
    result_dir = Path(result_dir)
    pandit_path = Path(pandit_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    split = pd.read_csv(result_dir / "family_split.csv")
    weights = pd.read_csv(result_dir / "gsc94_weights.csv")
    if split["FAM"].duplicated().any():
        raise AssertionError("Each family must occur once in family_split")
    observed = split.groupby("split")["FAM"].nunique().to_dict()
    if observed != EXPECTED_FAMILIES:
        raise AssertionError(
            f"Expected split {EXPECTED_FAMILIES}, observed {observed}"
        )
    if weights["FAM"].nunique() != sum(EXPECTED_FAMILIES.values()):
        raise AssertionError("Weights must contain exactly 300 families")
    rows = weights.merge(
        split[["FAM", "split", "size_bin"]],
        on="FAM",
        how="left",
        validate="many_to_one",
    )
    if rows["split"].isna().any():
        raise AssertionError("Every weighted row needs a split assignment")
    family_sizes = rows.groupby("FAM").size()
    family_ano = rows.groupby("FAM")["ANO"].first()
    if not np.array_equal(family_sizes.sort_index(), family_ano.sort_index()):
        raise AssertionError("ANO must equal sequence row count")
    if rows.duplicated(["FAM", "sequence"]).any():
        raise AssertionError("Sequence names must be unique within family")
    sums = rows.groupby("FAM")["phylo_weight"].sum()
    if not np.allclose(
        sums.sort_index(),
        family_ano.sort_index(),
        rtol=1e-5,
        atol=1e-5,
    ):
        raise AssertionError("GSC94 weights must sum to ANO in every family")
    rows = rows.sort_values(
        ["split", "FAM", "sequence"],
        kind="mergesort",
    ).reset_index(drop=True)
    rows.to_csv(
        output_dir / "full_300_rows.csv.gz",
        index=False,
        compression="gzip",
    )
    split.to_csv(output_dir / "family_split.csv", index=False)

    families = parse_pandit_families(pandit_path, rows["FAM"].unique())
    fasta_manifest = write_raw_family_fastas(
        rows,
        families,
        output_dir / "raw_fastas",
    )
    fasta_manifest = fasta_manifest.merge(
        split[["FAM", "split"]],
        on="FAM",
        how="left",
        validate="one_to_one",
    )
    fasta_manifest.to_csv(
        output_dir / "raw_fasta_manifest.csv",
        index=False,
    )
    split_hash = hashlib.sha256(
        split.sort_values("FAM").to_csv(index=False).encode()
    ).hexdigest()
    summary = {
        "n_families": int(rows["FAM"].nunique()),
        "n_sequences": int(len(rows)),
        "split_families": observed,
        "split_sequences": (
            rows.groupby("split").size().astype(int).to_dict()
        ),
        "split_manifest_sha256_sorted_by_family": split_hash,
        "target": "GSC94 midpoint-rooted weights",
        "normalization": "non-negative; sum within family equals ANO",
        "raw_fasta": "PANDIT alignment gaps removed before embedding",
        "test_labels_used_for_preparation_only": (
            "copied into the sealed row table; model-selection code must "
            "not access them before final evaluation"
        ),
    }
    (output_dir / "preparation_summary.json").write_text(
        json.dumps(summary, indent=2)
    )
    return {
        "rows": rows,
        "split": split,
        "fasta_manifest": fasta_manifest,
        "summary": summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument("--pandit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = prepare_full_split(
        args.result_dir,
        args.pandit,
        args.output,
    )
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
