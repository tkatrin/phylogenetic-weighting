from __future__ import annotations

import json
import os
import platform
import re
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.classical_comparison import (
    CLUSTERING_THRESHOLDS,
    _evaluate_predictions,
    _prediction_part,
    assemble_nested_classical_predictions,
    coarse_taxon_group,
    extract_organism_code,
    gap_ignored_identity_matrix,
    inverse_group_size_weights,
    select_nested_clustering_thresholds,
    clustering_component_weights,
)
from analysis.phylo_local import alignment_matrix, henikoff_weights


def ungap_sequence(sequence: str) -> str:
    result = sequence.replace("-", "").replace(".", "").replace("*", "").upper()
    result = re.sub(r"[^ACDEFGHIKLMNPQRSTVWYBXZUO]", "X", result)
    if not result:
        raise ValueError("Raw sequence is empty after removing gaps")
    return result


def write_raw_family_fastas(
    rows: pd.DataFrame,
    families: dict[str, dict],
    output_dir: str | Path,
) -> pd.DataFrame:
    """Materialize the common benchmark input: one unaligned FASTA per family."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for family_id, group in rows.groupby("FAM", sort=False):
        path = output_dir / f"{family_id}.fasta"
        lines = []
        raw_lengths = []
        alignment = families[family_id]["ASQ"]
        for name in group["sequence"].astype(str):
            raw = ungap_sequence(alignment[name])
            lines.extend([f">{name}\n", f"{raw}\n"])
            raw_lengths.append(len(raw))
        path.write_text("".join(lines))
        records.append(
            {
                "FAM": family_id,
                "ANO": len(group),
                "raw_residues": int(sum(raw_lengths)),
                "min_raw_length": int(min(raw_lengths)),
                "max_raw_length": int(max(raw_lengths)),
                "fasta_bytes": path.stat().st_size,
                "fasta_path": str(path),
            }
        )
    return pd.DataFrame(records)


def read_fasta(path: str | Path) -> tuple[list[str], list[str]]:
    names: list[str] = []
    sequences: list[str] = []
    current_name: str | None = None
    current_parts: list[str] = []
    with Path(path).open() as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if current_name is not None:
                    names.append(current_name)
                    sequences.append("".join(current_parts).upper())
                current_name = line[1:].split(maxsplit=1)[0]
                current_parts = []
            else:
                if current_name is None:
                    raise ValueError(f"Sequence before header in {path}")
                current_parts.append(line)
    if current_name is not None:
        names.append(current_name)
        sequences.append("".join(current_parts).upper())
    if not names or len(names) != len(sequences):
        raise ValueError(f"Invalid or empty FASTA: {path}")
    return names, sequences


def parse_fasta_text(payload: str) -> dict[str, str]:
    names: list[str] = []
    sequences: list[str] = []
    current_name: str | None = None
    current_parts: list[str] = []
    for raw_line in payload.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if current_name is not None:
                names.append(current_name)
                sequences.append("".join(current_parts).upper())
            current_name = line[1:].split(maxsplit=1)[0]
            current_parts = []
        else:
            if current_name is None:
                raise ValueError("Sequence before header in MAFFT output")
            current_parts.append(line)
    if current_name is not None:
        names.append(current_name)
        sequences.append("".join(current_parts).upper())
    if not names:
        raise ValueError("MAFFT returned an empty alignment")
    lengths = {len(sequence) for sequence in sequences}
    if len(lengths) != 1:
        raise ValueError(f"MAFFT alignment lengths differ: {sorted(lengths)}")
    return dict(zip(names, sequences, strict=True))


def run_mafft(
    fasta_path: str | Path,
    threads: int = -1,
    timeout_seconds: float = 7200,
) -> tuple[dict[str, str], dict[str, float | int]]:
    """Build an MSA from raw FASTA with MAFFT --auto and measure wall time."""
    command = [
        "mafft",
        "--auto",
        "--amino",
        "--thread",
        str(threads),
        "--quiet",
        str(fasta_path),
    ]
    started = time.perf_counter()
    completed = subprocess.run(
        command,
        check=False,
        capture_output=True,
        text=True,
        timeout=timeout_seconds,
        env=os.environ.copy(),
    )
    alignment_seconds = time.perf_counter() - started
    if completed.returncode != 0:
        raise RuntimeError(
            f"MAFFT failed for {fasta_path}: {completed.stderr[-2000:]}"
        )
    started = time.perf_counter()
    alignment = parse_fasta_text(completed.stdout)
    parse_seconds = time.perf_counter() - started
    alignment_length = len(next(iter(alignment.values())))
    return alignment, {
        "mafft_seconds": alignment_seconds,
        "alignment_parse_seconds": parse_seconds,
        "alignment_length": alignment_length,
        "mafft_threads": threads,
    }


def benchmark_classical_from_raw_fastas(
    rows: pd.DataFrame,
    raw_fasta_dir: str | Path,
    thresholds: tuple[float, ...] = CLUSTERING_THRESHOLDS,
    mafft_threads: int = -1,
) -> dict[str, pd.DataFrame]:
    """Run taxonomic, Henikoff and clustering pipelines from raw FASTA."""
    raw_fasta_dir = Path(raw_fasta_dir)
    fixed_parts = []
    candidate_parts = []
    runtime_rows = []
    component_runtime_rows = []
    groups = list(rows.groupby("FAM", sort=False))

    for position, (family_id, target) in enumerate(groups, start=1):
        target = target.reset_index(drop=True)
        fasta_path = raw_fasta_dir / f"{family_id}.fasta"

        started = time.perf_counter()
        names, _ = read_fasta(fasta_path)
        fasta_read_seconds = time.perf_counter() - started
        if names != target["sequence"].astype(str).tolist():
            raise ValueError(f"Raw FASTA order mismatch for {family_id}")

        started = time.perf_counter()
        organism_prediction = inverse_group_size_weights(
            [extract_organism_code(name) for name in names]
        )
        taxonomic_organism_compute_seconds = time.perf_counter() - started

        started = time.perf_counter()
        coarse_prediction = inverse_group_size_weights(
            [
                coarse_taxon_group(extract_organism_code(name))
                for name in names
            ]
        )
        taxonomic_coarse_compute_seconds = time.perf_counter() - started

        alignment, mafft_timing = run_mafft(
            fasta_path,
            threads=mafft_threads,
        )
        started = time.perf_counter()
        encoded = alignment_matrix(alignment, names)
        alignment_encode_seconds = time.perf_counter() - started

        started = time.perf_counter()
        henikoff_prediction = henikoff_weights(encoded)
        henikoff_compute_seconds = time.perf_counter() - started

        started = time.perf_counter()
        identity = gap_ignored_identity_matrix(encoded)
        clustering_identity_seconds = time.perf_counter() - started

        fixed_parts.extend(
            [
                _prediction_part(
                    target,
                    henikoff_prediction,
                    "henikoff_end_to_end",
                ),
                _prediction_part(
                    target,
                    organism_prediction,
                    "taxonomic_organism_code_end_to_end",
                ),
                _prediction_part(
                    target,
                    coarse_prediction,
                    "taxonomic_coarse_end_to_end",
                ),
            ]
        )
        for threshold in thresholds:
            started = time.perf_counter()
            prediction = clustering_component_weights(identity, threshold)
            component_seconds = time.perf_counter() - started
            candidate_parts.append(
                _prediction_part(
                    target,
                    prediction,
                    f"clustering_end_to_end_t{threshold:.2f}",
                    threshold,
                )
            )
            component_runtime_rows.append(
                {
                    "FAM": family_id,
                    "ANO": len(target),
                    "threshold": threshold,
                    "component_seconds": component_seconds,
                }
            )

        runtime_rows.append(
            {
                "FAM": family_id,
                "ANO": len(target),
                "raw_residues": int(sum(len(sequence) for sequence in alignment.values())
                                    - sum(sequence.count("-") for sequence in alignment.values())),
                "fasta_read_seconds": fasta_read_seconds,
                **mafft_timing,
                "alignment_encode_seconds": alignment_encode_seconds,
                "henikoff_compute_seconds": henikoff_compute_seconds,
                "clustering_identity_seconds": clustering_identity_seconds,
                "taxonomic_organism_compute_seconds": (
                    taxonomic_organism_compute_seconds
                ),
                "taxonomic_coarse_compute_seconds": (
                    taxonomic_coarse_compute_seconds
                ),
            }
        )
        if position % 10 == 0 or position == len(groups):
            elapsed = sum(row["mafft_seconds"] for row in runtime_rows)
            print(
                f"raw classical: {position}/{len(groups)} families; "
                f"MAFFT {elapsed:.1f} s"
            )

    candidate_predictions = pd.concat(candidate_parts, ignore_index=True)
    fixed_predictions = pd.concat(fixed_parts, ignore_index=True)
    return {
        "candidate_predictions": candidate_predictions,
        "candidate_evaluation": _evaluate_predictions(candidate_predictions),
        "fixed_predictions": fixed_predictions,
        "runtime": pd.DataFrame(runtime_rows),
        "component_runtime": pd.DataFrame(component_runtime_rows),
    }


def assemble_end_to_end_classical_results(
    classical: dict[str, pd.DataFrame],
    folds: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    selected, selection_scores = select_nested_clustering_thresholds(
        classical["candidate_evaluation"],
        folds,
    )
    predictions = assemble_nested_classical_predictions(
        classical["candidate_predictions"],
        classical["fixed_predictions"],
        folds,
        selected,
    )
    predictions["method_name"] = predictions["method_name"].replace(
        {
            "clustering_nested_threshold": (
                "clustering_end_to_end_nested_threshold"
            )
        }
    )
    evaluation = _evaluate_predictions(predictions)

    outer = folds[folds["role"].eq("outer_test")][
        ["outer_fold", "FAM"]
    ].merge(selected, on="outer_fold", validate="many_to_one")
    selected_component = classical["component_runtime"].merge(
        outer[["FAM", "selected_threshold"]],
        left_on=["FAM", "threshold"],
        right_on=["FAM", "selected_threshold"],
        validate="one_to_one",
    )[["FAM", "component_seconds"]]
    runtime = classical["runtime"].merge(
        selected_component,
        on="FAM",
        validate="one_to_one",
    )
    runtime["taxonomic_organism_code_end_to_end_seconds"] = (
        runtime["fasta_read_seconds"]
        + runtime["taxonomic_organism_compute_seconds"]
    )
    runtime["taxonomic_coarse_end_to_end_seconds"] = (
        runtime["fasta_read_seconds"]
        + runtime["taxonomic_coarse_compute_seconds"]
    )
    shared_alignment = (
        runtime["mafft_seconds"]
        + runtime["alignment_parse_seconds"]
        + runtime["alignment_encode_seconds"]
    )
    runtime["henikoff_end_to_end_seconds"] = (
        shared_alignment + runtime["henikoff_compute_seconds"]
    )
    runtime["clustering_end_to_end_nested_threshold_seconds"] = (
        shared_alignment
        + runtime["clustering_identity_seconds"]
        + runtime["component_seconds"]
    )

    long_parts = []
    for method_name in [
        "taxonomic_organism_code_end_to_end",
        "taxonomic_coarse_end_to_end",
        "henikoff_end_to_end",
        "clustering_end_to_end_nested_threshold",
    ]:
        column = f"{method_name}_seconds"
        part = runtime[["FAM", "ANO", "raw_residues", column]].rename(
            columns={column: "seconds"}
        )
        part["method_name"] = method_name
        long_parts.append(part)
    runtime_long = pd.concat(long_parts, ignore_index=True)
    summary_rows = []
    for method_name, group in runtime_long.groupby(
        "method_name",
        sort=False,
    ):
        summary_rows.append(
            {
                "method_name": method_name,
                "n_families": group["FAM"].nunique(),
                "n_sequences": int(group["ANO"].sum()),
                "n_residues": int(group["raw_residues"].sum()),
                "total_seconds": float(group["seconds"].sum()),
                "median_family_seconds": float(group["seconds"].median()),
                "p95_family_seconds": float(group["seconds"].quantile(0.95)),
                "max_family_seconds": float(group["seconds"].max()),
            }
        )
    return {
        "selected_thresholds": selected,
        "selection_scores": selection_scores,
        "predictions": predictions,
        "evaluation": evaluation,
        "runtime_raw": runtime,
        "runtime_by_family": runtime_long,
        "runtime_summary": pd.DataFrame(summary_rows),
    }


def mafft_version() -> str:
    completed = subprocess.run(
        ["mafft", "--version"],
        capture_output=True,
        text=True,
        check=True,
    )
    return (completed.stdout or completed.stderr).strip()


def save_classical_end_to_end(
    result: dict[str, pd.DataFrame],
    output_dir: str | Path,
) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    files = {
        "selected_thresholds": "selected_threshold_by_fold.csv",
        "selection_scores": "inner_validation_threshold_scores.csv",
        "predictions": "classical_outer_predictions.csv.gz",
        "evaluation": "classical_per_family_metrics.csv",
        "runtime_raw": "classical_runtime_raw.csv",
        "runtime_by_family": "classical_runtime_by_family.csv",
        "runtime_summary": "classical_runtime_summary.csv",
    }
    for key, filename in files.items():
        path = output_dir / filename
        result[key].to_csv(
            path,
            index=False,
            compression="gzip" if path.suffix == ".gz" else None,
        )
    mafft_threads = result["runtime_raw"]["mafft_threads"].unique()
    if len(mafft_threads) != 1:
        raise ValueError("Expected one MAFFT thread setting")
    context = {
        "input": "one unaligned raw FASTA per family",
        "mafft_version": mafft_version(),
        "mafft_command": (
            "mafft --auto --amino --thread "
            f"{int(mafft_threads[0])} --quiet FAMILY.fasta"
        ),
        "machine": {
            "system": platform.system(),
            "release": platform.release(),
            "architecture": platform.machine(),
            "logical_cpu_count": os.cpu_count(),
        },
        "software_installation_and_download_time_included": False,
        "alignment_reuse_note": (
            "MAFFT was executed once per family; its measured time is charged "
            "independently to both Henikoff and clustering totals."
        ),
    }
    (output_dir / "classical_runtime_context.json").write_text(
        json.dumps(context, indent=2)
    )
