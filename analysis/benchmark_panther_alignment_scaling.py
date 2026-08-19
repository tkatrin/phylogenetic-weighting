from __future__ import annotations

import argparse
import hashlib
import json
import platform
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.end_to_end_benchmark import mafft_version, run_mafft
from analysis.evaluate_panther_fresh_holdout import load_frozen_clustering_config
from analysis.panther_external_dataset import load_panther_family
from analysis.phylo_local import alignment_matrix, henikoff_weights
from analysis.run_panther_external_study import _selected_clustering_prediction


def mafft_auto_strategy(n_sequences: int, max_length: int) -> str:
    """Mirror the --auto thresholds in the MAFFT 7.526 launcher."""
    if max_length < 3000 and n_sequences < 100:
        return "L-INS-i (max 1000 iterations)"
    if max_length < 1000 and n_sequences < 200:
        return "L-INS-i (max 2 iterations)"
    if max_length < 10000 and n_sequences < 500:
        return "FFT-NS-i (max 2 iterations)"
    if n_sequences < 20000:
        return "FFT-NS-2"
    if n_sequences < 100000:
        return "FFT-large-NS-2"
    if n_sequences < 200000:
        return "FFT-large-NS-1"
    return "DPPartTree-1" if max_length < 3000 else "PartTree-1"


def _write_raw_fasta(path: Path, raw: dict[str, str]) -> None:
    with path.open("w") as handle:
        for name, sequence in raw.items():
            handle.write(f">{name}\n{sequence}\n")


def _save_rows(rows: list[dict[str, object]], path: Path) -> None:
    frame = pd.DataFrame(rows).sort_values(["ANO", "FAM"]).reset_index(drop=True)
    frame.to_csv(path, index=False)


def alignment_sha256(alignment: dict[str, str], names: list[str]) -> str:
    """Hash the exact ordered MAFFT alignment used to derive weights."""
    digest = hashlib.sha256()
    for name in names:
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(alignment[name].replace(".", "-").encode("ascii"))
        digest.update(b"\0")
    return digest.hexdigest()


def save_classical_predictions(
    path: Path,
    names: list[str],
    henikoff: np.ndarray,
    clustering: np.ndarray,
    alignment_hash: str,
) -> None:
    n = len(names)
    henikoff = np.asarray(henikoff, dtype=float)
    clustering = np.asarray(clustering, dtype=float)
    if henikoff.shape != (n,) or clustering.shape != (n,):
        raise ValueError("Classical predictions must align with sequence names")
    if not np.isfinite(np.concatenate([henikoff, clustering])).all():
        raise ValueError("Classical predictions must be finite")
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "sequence": names,
            "henikoff_weight": henikoff,
            "clustering_weight": clustering,
            "alignment_sha256": alignment_hash,
        }
    ).to_csv(path, index=False, compression="gzip")


def classical_prediction_artifact_complete(
    path: Path,
    expected_n: int,
    expected_hash: str | None = None,
) -> bool:
    if not path.exists():
        return False
    try:
        frame = pd.read_csv(path)
    except (OSError, ValueError):
        return False
    required = {
        "sequence",
        "henikoff_weight",
        "clustering_weight",
        "alignment_sha256",
    }
    if required - set(frame) or len(frame) != expected_n:
        return False
    weights = frame[["henikoff_weight", "clustering_weight"]].to_numpy(dtype=float)
    hashes = frame["alignment_sha256"].drop_duplicates().astype(str).tolist()
    if not np.isfinite(weights).all() or np.any(weights < 0) or len(hashes) != 1:
        return False
    if not np.allclose(weights.sum(axis=0), expected_n, atol=1e-5):
        return False
    return expected_hash is None or hashes[0] == expected_hash


def benchmark_panther_alignment_scaling(
    dataset_dir: str | Path,
    embedding_runtime_path: str | Path,
    head_runtime_path: str | Path,
    classical_protocol_path: str | Path,
    output_dir: str | Path,
    family_ids: list[str] | None = None,
    mafft_threads: int = 10,
    timeout_seconds: float = 7200,
    reuse: bool = False,
    save_predictions: bool = False,
) -> pd.DataFrame:
    dataset_dir = Path(dataset_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    result_path = output_dir / "runtime_by_family.csv"
    prediction_dir = output_dir / "classical_predictions"
    if save_predictions:
        prediction_dir.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(dataset_dir / "family_manifest.csv")
    embeddings = pd.read_csv(embedding_runtime_path)
    heads = pd.read_csv(head_runtime_path)
    runtime = manifest.merge(
        embeddings[["FAM", "embedding_seconds", "raw_residues"]],
        on="FAM",
        validate="one_to_one",
    ).merge(
        heads[["FAM", "total_head_seconds"]],
        on="FAM",
        validate="one_to_one",
    )
    if family_ids:
        unknown = sorted(set(family_ids) - set(runtime["FAM"]))
        if unknown:
            raise ValueError(f"Unknown families: {unknown}")
        order = {family_id: index for index, family_id in enumerate(family_ids)}
        runtime = runtime[runtime["FAM"].isin(family_ids)].copy()
        runtime["requested_order"] = runtime["FAM"].map(order)
        runtime = runtime.sort_values("requested_order")
    else:
        runtime = runtime.sort_values(["ANO", "raw_residues"], ascending=False)

    existing: list[dict[str, object]] = []
    if reuse and result_path.exists():
        existing = pd.read_csv(result_path).to_dict("records")
        if save_predictions:
            existing = [
                row
                for row in existing
                if classical_prediction_artifact_complete(
                    prediction_dir / f"{row['FAM']}.csv.gz",
                    int(row["ANO"]),
                    (
                        str(row["mafft_alignment_sha256"])
                        if pd.notna(row.get("mafft_alignment_sha256"))
                        else None
                    ),
                )
            ]
    completed = {str(row["FAM"]) for row in existing}
    config = load_frozen_clustering_config(classical_protocol_path)
    rows = list(existing)
    total = len(runtime)
    for position, row in enumerate(runtime.itertuples(index=False), start=1):
        family_id = str(row.FAM)
        if family_id in completed:
            print(f"MAFFT scaling: reuse {family_id} ({position}/{total})", flush=True)
            continue
        family = load_panther_family(dataset_dir / "families", family_id)
        raw = family["RAW"]
        names = list(raw)
        with tempfile.TemporaryDirectory(prefix="panther-mafft-") as directory:
            fasta_path = Path(directory) / f"{family_id}.fasta"
            _write_raw_fasta(fasta_path, raw)
            alignment, mafft_timing = run_mafft(
                fasta_path,
                threads=mafft_threads,
                timeout_seconds=timeout_seconds,
            )
        encode_started = time.perf_counter()
        encoded = alignment_matrix(alignment, names)
        encode_seconds = time.perf_counter() - encode_started
        henikoff_started = time.perf_counter()
        henikoff = henikoff_weights(encoded)
        henikoff_seconds = time.perf_counter() - henikoff_started
        cluster_started = time.perf_counter()
        clustering = _selected_clustering_prediction(encoded, config)
        cluster_seconds = time.perf_counter() - cluster_started
        audit_started = time.perf_counter()
        alignment_hash = alignment_sha256(alignment, names)
        audit_hash_seconds = time.perf_counter() - audit_started
        artifact_save_seconds = 0.0
        artifact_relative_path = None
        if save_predictions:
            artifact_path = prediction_dir / f"{family_id}.csv.gz"
            save_started = time.perf_counter()
            save_classical_predictions(
                artifact_path,
                names,
                henikoff,
                clustering,
                alignment_hash,
            )
            artifact_save_seconds = time.perf_counter() - save_started
            artifact_relative_path = str(artifact_path.relative_to(output_dir))
        shared = (
            float(mafft_timing["mafft_seconds"])
            + float(mafft_timing["alignment_parse_seconds"])
            + encode_seconds
        )
        sa_total = float(row.embedding_seconds + row.total_head_seconds)
        rows.append(
            {
                "FAM": family_id,
                "ANO": int(row.ANO),
                "raw_residues": int(row.raw_residues),
                "raw_length_median": float(row.raw_length_median),
                "raw_length_max": int(row.raw_length_max),
                "panther_alignment_length": int(row.alignment_length),
                "mafft_auto_strategy": mafft_auto_strategy(
                    int(row.ANO), int(row.raw_length_max)
                ),
                **mafft_timing,
                "alignment_encode_seconds": encode_seconds,
                "henikoff_compute_seconds": henikoff_seconds,
                "clustering_compute_seconds": cluster_seconds,
                "mafft_alignment_sha256": alignment_hash,
                "audit_hash_seconds_not_in_pipeline": audit_hash_seconds,
                "prediction_artifact_save_seconds_not_in_pipeline": artifact_save_seconds,
                "prediction_artifact": artifact_relative_path,
                "henikoff_end_to_end_seconds": shared + henikoff_seconds,
                "clustering_end_to_end_seconds": shared + cluster_seconds,
                "sa_embedding_seconds": float(row.embedding_seconds),
                "sa_head_seconds": float(row.total_head_seconds),
                "sa_end_to_end_seconds": sa_total,
                "sa_over_henikoff": sa_total / (shared + henikoff_seconds),
                "sa_over_clustering": sa_total / (shared + cluster_seconds),
            }
        )
        _save_rows(rows, result_path)
        print(
            f"MAFFT scaling: {family_id} {position}/{total}; "
            f"N={int(row.ANO)}, residues={int(row.raw_residues)}, "
            f"MAFFT={float(mafft_timing['mafft_seconds']):.2f}s, "
            f"SaAMPLIFY={sa_total:.2f}s",
            flush=True,
        )

    result = pd.read_csv(result_path)
    summary = {
        "dataset": str(dataset_dir),
        "families": int(result["FAM"].nunique()),
        "sequences": int(result["ANO"].sum()),
        "raw_residues": int(result["raw_residues"].sum()),
        "mafft_version": mafft_version(),
        "mafft_command": f"mafft --auto --amino --thread {mafft_threads} --quiet FAMILY.fasta",
        "mafft_auto_threshold_source": "installed MAFFT 7.526 launcher lines 1290-1336",
        "machine": {
            "system": platform.system(),
            "release": platform.release(),
            "architecture": platform.machine(),
        },
        "sa_model_load_seconds_not_charged_per_family": True,
        "sa_embedding_model_already_loaded": True,
        "classical_predictions_saved_from_same_mafft_run": save_predictions,
        "prediction_artifact_io_included_in_pipeline_time": False,
        "classical_pipeline_time_definition": (
            "MAFFT wall-clock + alignment parse + alignment encode + "
            "the selected weighting computation"
        ),
        "installation_and_download_time_included": False,
    }
    (output_dir / "protocol.json").write_text(json.dumps(summary, indent=2))
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Raw-FASTA MAFFT versus SaAMPLIFY scaling on PANTHER"
    )
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--embedding-runtime-path", type=Path, required=True)
    parser.add_argument("--head-runtime-path", type=Path, required=True)
    parser.add_argument("--classical-protocol-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--families", nargs="*")
    parser.add_argument("--mafft-threads", type=int, default=10)
    parser.add_argument("--timeout-seconds", type=float, default=7200)
    parser.add_argument("--reuse", action="store_true")
    parser.add_argument(
        "--save-predictions",
        action="store_true",
        help="Persist Henikoff and frozen clustering weights from the timed MAFFT run.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = benchmark_panther_alignment_scaling(
        dataset_dir=args.dataset_dir,
        embedding_runtime_path=args.embedding_runtime_path,
        head_runtime_path=args.head_runtime_path,
        classical_protocol_path=args.classical_protocol_path,
        output_dir=args.output_dir,
        family_ids=args.families,
        mafft_threads=args.mafft_threads,
        timeout_seconds=args.timeout_seconds,
        reuse=args.reuse,
        save_predictions=args.save_predictions,
    )
    columns = [
        "FAM",
        "ANO",
        "raw_residues",
        "mafft_auto_strategy",
        "henikoff_end_to_end_seconds",
        "clustering_end_to_end_seconds",
        "sa_end_to_end_seconds",
        "sa_over_henikoff",
        "sa_over_clustering",
    ]
    print(result.sort_values("ANO")[columns].to_string(index=False))


if __name__ == "__main__":
    main()
