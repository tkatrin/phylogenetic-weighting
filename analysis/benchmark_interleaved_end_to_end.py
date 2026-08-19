from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analysis.amplify_models import (
    MODEL_SPECS,
    configure_for_embedding,
    embed_family_pooled_and_projected_summaries,
    fixed_gaussian_projection,
    install_non_cuda_xformers_compat,
    synchronize,
    torch_dtype,
)
from analysis.benchmark_panther_alignment_scaling import (
    _write_raw_fasta,
    mafft_auto_strategy,
)
from analysis.end_to_end_benchmark import mafft_version, run_mafft
from analysis.evaluate_panther_fresh_holdout import (
    _fresh_rows,
    _load_final_models,
    load_frozen_clustering_config,
)
from analysis.panther_external_dataset import load_panther_family
from analysis.phylo_local import alignment_matrix, henikoff_weights, json_default
from analysis.run_panther_adaptive_transfer import (
    _fixed_native_geometry,
    build_external_fold_features,
)
from analysis.run_panther_external_study import _selected_clustering_prediction
from analysis.run_panther_sa_embeddings import sanitize_amplify_sequence
from analysis.refit_panther_multiscale_final import METHOD
from analysis.sa_residue_models import residue_static_features_from_arrays
from analysis.tree_wasserstein_models import FamilyKernelStore


DEFAULT_SEED = 20260819
PIPELINES = ("sa_amplify", "mafft")
RUNTIME_COLUMNS = (
    "sa_end_to_end_seconds",
    "henikoff_end_to_end_seconds",
    "clustering_end_to_end_seconds",
)


def scheduled_families(
    manifest: pd.DataFrame,
    repeat: int,
    seed: int = DEFAULT_SEED,
) -> list[str]:
    """Return a deterministic independently shuffled order for one repeat."""
    if repeat < 0:
        raise ValueError("repeat must be non-negative")
    family_ids = manifest["FAM"].astype(str).to_numpy(copy=True)
    return np.random.default_rng(seed + 10_007 * repeat).permutation(family_ids).tolist()


def scheduled_pipeline_order(
    sampling_rank: int,
    repeat: int,
    seed: int = DEFAULT_SEED,
) -> tuple[str, str]:
    """Randomize method order reproducibly without depending on Python hashes."""
    rng = np.random.default_rng(seed + 1_000_003 * repeat + int(sampling_rank))
    order = rng.permutation(np.asarray(PIPELINES, dtype=object)).tolist()
    return str(order[0]), str(order[1])


def aggregate_interleaved_runtime(runtime: pd.DataFrame) -> pd.DataFrame:
    """Use the pre-registered sum of within-family repeat medians."""
    missing = {"FAM", "repeat", *RUNTIME_COLUMNS} - set(runtime)
    if missing:
        raise ValueError(f"Missing runtime columns: {sorted(missing)}")
    if runtime[["FAM", "repeat"]].duplicated().any():
        raise ValueError("Runtime contains duplicate family-repeat rows")
    medians = runtime.groupby("FAM", sort=False)[list(RUNTIME_COLUMNS)].median()
    labels = {
        "sa_end_to_end_seconds": METHOD,
        "henikoff_end_to_end_seconds": "mafft_henikoff_end_to_end",
        "clustering_end_to_end_seconds": "mafft_frozen_clustering_end_to_end",
    }
    return pd.DataFrame(
        [
            {
                "method_name": labels[column],
                "families": len(medians),
                "repeat_rows": len(runtime),
                "sum_family_median_seconds": float(medians[column].sum()),
                "median_family_seconds": float(medians[column].median()),
            }
            for column in RUNTIME_COLUMNS
        ]
    )


@torch.inference_mode()
def predict_frozen_head(
    family_id: str,
    names: list[str],
    artifacts: dict[str, np.ndarray],
    models: list[tuple[int, torch.nn.Module]],
    stage_dir: Path,
    device: torch.device,
) -> tuple[np.ndarray, dict[str, float]]:
    """Run the frozen family head directly on newly computed embeddings."""
    started = time.perf_counter()
    rows = _fresh_rows(family_id, names)
    embeddings = np.asarray(artifacts["embeddings"], dtype=np.float32)
    residue_static = residue_static_features_from_arrays(
        artifacts["summaries"],
        artifacts["lengths"],
    )
    feature_started = time.perf_counter()
    fixed_native = _fixed_native_geometry(embeddings)
    features, latent = build_external_fold_features(
        rows,
        embeddings,
        residue_static,
        stage_dir,
        fixed_native=fixed_native,
    )
    kernel_store = FamilyKernelStore(rows, latent)
    feature_tensor = torch.from_numpy(features).to(device)
    distance, statistics = kernel_store.tensors(family_id, device)
    synchronize(device)
    feature_seconds = time.perf_counter() - feature_started

    forward_started = time.perf_counter()
    prediction = np.zeros(len(names), dtype=np.float64)
    for _, model in models:
        output = model(feature_tensor, distance, statistics)
        synchronize(device)
        prediction += output["weight"].float().cpu().numpy()
    forward_seconds = time.perf_counter() - forward_started
    prediction /= len(models)
    prediction *= len(names) / prediction.sum()
    if not np.isfinite(prediction).all() or np.any(prediction <= 0):
        raise ValueError(f"Invalid model prediction for {family_id}")
    return prediction, {
        "sa_feature_seconds": feature_seconds,
        "sa_five_seed_forward_seconds": forward_seconds,
        "sa_head_seconds": time.perf_counter() - started,
    }


def run_sa_pipeline(
    family_id: str,
    raw: dict[str, str],
    model,
    tokenizer,
    projection: np.ndarray,
    models: list[tuple[int, torch.nn.Module]],
    stage_dir: Path,
    device: torch.device,
    *,
    token_budget: int,
    max_batch_size: int,
    max_residues_per_chunk: int,
) -> tuple[np.ndarray, dict[str, float | int]]:
    started = time.perf_counter()
    names = list(raw)
    sanitized = [sanitize_amplify_sequence(raw[name]) for name in names]
    sequences = [item[0] for item in sanitized]
    replacements = sum(item[1] for item in sanitized)
    artifacts, embedding_timing = embed_family_pooled_and_projected_summaries(
        model,
        tokenizer,
        sequences,
        projection,
        device,
        token_budget=token_budget,
        max_batch_size=max_batch_size,
        expected_dimension=projection.shape[0],
        max_residues_per_chunk=max_residues_per_chunk,
    )
    prediction, head_timing = predict_frozen_head(
        family_id,
        names,
        artifacts,
        models,
        stage_dir,
        device,
    )
    result = {
        **embedding_timing,
        **head_timing,
        "sanitized_residues": replacements,
        "sa_end_to_end_seconds": time.perf_counter() - started,
    }
    del artifacts
    return prediction, result


def run_classical_pipelines(
    family_id: str,
    raw: dict[str, str],
    clustering_config: pd.Series,
    *,
    mafft_threads: int,
    timeout_seconds: float,
) -> dict[str, float | int | str]:
    names = list(raw)
    with tempfile.TemporaryDirectory(prefix="panther-interleaved-mafft-") as directory:
        fasta_path = Path(directory) / f"{family_id}.fasta"
        write_started = time.perf_counter()
        _write_raw_fasta(fasta_path, raw)
        fasta_write_seconds = time.perf_counter() - write_started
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
    clustering_started = time.perf_counter()
    clustering = _selected_clustering_prediction(encoded, clustering_config)
    clustering_seconds = time.perf_counter() - clustering_started
    if not np.allclose(henikoff.sum(), len(names), atol=1e-5):
        raise AssertionError("Henikoff weights are not normalized")
    if not np.allclose(clustering.sum(), len(names), atol=1e-5):
        raise AssertionError("Clustering weights are not normalized")
    shared = (
        fasta_write_seconds
        + float(mafft_timing["mafft_seconds"])
        + float(mafft_timing["alignment_parse_seconds"])
        + encode_seconds
    )
    return {
        "fasta_write_seconds": fasta_write_seconds,
        **mafft_timing,
        "alignment_encode_seconds": encode_seconds,
        "henikoff_compute_seconds": henikoff_seconds,
        "clustering_compute_seconds": clustering_seconds,
        "henikoff_end_to_end_seconds": shared + henikoff_seconds,
        "clustering_end_to_end_seconds": shared + clustering_seconds,
    }


def _load_reference_predictions(path: Path | None) -> dict[str, pd.Series]:
    if path is None:
        return {}
    frame = pd.read_csv(path)
    frame = frame[frame["method_name"].eq(METHOD)]
    return {
        str(family_id): group.set_index("sequence")["prediction_weight"]
        for family_id, group in frame.groupby("FAM", sort=False)
    }


def _save_runtime(rows: list[dict[str, object]], path: Path) -> None:
    pd.DataFrame(rows).sort_values(["repeat", "repeat_position"]).to_csv(
        path,
        index=False,
    )


def benchmark_interleaved_end_to_end(
    dataset_dir: str | Path,
    checkpoint_root: str | Path,
    stage_dir: str | Path,
    classical_protocol_path: str | Path,
    output_dir: str | Path,
    *,
    cache_dir: str | Path = ".hf-cache-amplify",
    reference_predictions_path: str | Path | None = None,
    device_name: str = "mps",
    dtype_name: str = "bfloat16",
    repeats: int = 3,
    seed: int = DEFAULT_SEED,
    token_budget: int = 8192,
    max_batch_size: int = 128,
    max_residues_per_chunk: int = 1022,
    mafft_threads: int = 10,
    timeout_seconds: float = 7200,
    reuse: bool = False,
    limit_families: int | None = None,
) -> pd.DataFrame:
    dataset_dir = Path(dataset_dir)
    checkpoint_root = Path(checkpoint_root)
    stage_dir = Path(stage_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    runtime_path = output_dir / "runtime_by_family_repeat.csv"
    manifest = pd.read_csv(dataset_dir / "family_manifest.csv").sort_values(
        "sampling_rank"
    )
    if limit_families is not None:
        manifest = manifest.iloc[:limit_families].copy()
    manifest["raw_residues"] = [
        sum(
            map(
                len,
                load_panther_family(dataset_dir / "families", str(family_id))[
                    "RAW"
                ].values(),
            )
        )
        for family_id in manifest["FAM"]
    ]
    metadata = manifest.set_index("FAM").to_dict("index")
    clustering_config = load_frozen_clustering_config(classical_protocol_path)
    reference = _load_reference_predictions(
        Path(reference_predictions_path) if reference_predictions_path else None
    )

    device = torch.device(device_name)
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is unavailable")
    dtype = torch_dtype(dtype_name)
    used_xformers_compat = install_non_cuda_xformers_compat(device)
    from transformers import AutoModel, AutoTokenizer

    spec = MODEL_SPECS["sa_amplify_120m"]
    projection = fixed_gaussian_projection(
        spec.embedding_dimension,
        128,
        20260729,
    )
    synchronize(device)
    load_started = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(
        spec.model_id,
        trust_remote_code=True,
        cache_dir=cache_dir,
        revision=spec.revision,
        local_files_only=True,
    )
    model = AutoModel.from_pretrained(
        spec.model_id,
        trust_remote_code=True,
        cache_dir=cache_dir,
        revision=spec.revision,
        local_files_only=True,
    )
    model = model.to(dtype=dtype, device=device).eval()
    patched_attention = configure_for_embedding(model, device)
    head_models = _load_final_models(checkpoint_root, device)
    synchronize(device)
    model_load_seconds = time.perf_counter() - load_started

    warmup_id = str(manifest.sort_values("raw_residues").iloc[0]["FAM"])
    warmup_family = load_panther_family(dataset_dir / "families", warmup_id)
    warmup_started = time.perf_counter()
    warmup_prediction, _ = run_sa_pipeline(
        warmup_id,
        warmup_family["RAW"],
        model,
        tokenizer,
        projection,
        head_models,
        stage_dir,
        device,
        token_budget=token_budget,
        max_batch_size=max_batch_size,
        max_residues_per_chunk=max_residues_per_chunk,
    )
    run_classical_pipelines(
        warmup_id,
        warmup_family["RAW"],
        clustering_config,
        mafft_threads=mafft_threads,
        timeout_seconds=timeout_seconds,
    )
    warmup_seconds = time.perf_counter() - warmup_started
    if warmup_id in reference:
        names = list(warmup_family["RAW"])
        expected = reference[warmup_id].loc[names].to_numpy(dtype=float)
        if float(np.max(np.abs(warmup_prediction - expected))) > 5e-3:
            raise AssertionError("Fresh warmup prediction differs from frozen prediction")

    rows: list[dict[str, object]] = []
    if reuse and runtime_path.exists():
        existing = pd.read_csv(runtime_path)
        finite = np.isfinite(existing[list(RUNTIME_COLUMNS)].to_numpy(dtype=float)).all(
            axis=1
        )
        rows = existing.loc[finite].to_dict("records")
    completed = {(int(row["repeat"]), str(row["FAM"])) for row in rows}
    total = repeats * len(manifest)
    for repeat in range(repeats):
        for repeat_position, family_id in enumerate(
            scheduled_families(manifest, repeat, seed),
            start=1,
        ):
            if (repeat, family_id) in completed:
                continue
            family = load_panther_family(dataset_dir / "families", family_id)
            raw = family["RAW"]
            family_meta = metadata[family_id]
            order = scheduled_pipeline_order(
                int(family_meta["sampling_rank"]),
                repeat,
                seed,
            )
            result: dict[str, object] = {}
            for pipeline in order:
                if pipeline == "sa_amplify":
                    prediction, timing = run_sa_pipeline(
                        family_id,
                        raw,
                        model,
                        tokenizer,
                        projection,
                        head_models,
                        stage_dir,
                        device,
                        token_budget=token_budget,
                        max_batch_size=max_batch_size,
                        max_residues_per_chunk=max_residues_per_chunk,
                    )
                    result.update(timing)
                    if family_id in reference:
                        names = list(raw)
                        expected = reference[family_id].loc[names].to_numpy(dtype=float)
                        max_error = float(
                            np.max(np.abs(prediction - expected))
                        )
                        result["reference_prediction_max_abs_error"] = max_error
                        if max_error > 5e-3:
                            raise AssertionError(
                                f"Fresh prediction differs from frozen prediction "
                                f"for {family_id}"
                            )
                else:
                    result.update(
                        run_classical_pipelines(
                            family_id,
                            raw,
                            clustering_config,
                            mafft_threads=mafft_threads,
                            timeout_seconds=timeout_seconds,
                        )
                    )
            completed_count = repeat * len(manifest) + repeat_position
            rows.append(
                {
                    "repeat": repeat,
                    "repeat_position": repeat_position,
                    "FAM": family_id,
                    "ANO": int(family_meta["ANO"]),
                    "raw_residues": int(family_meta["raw_residues"]),
                    "raw_length_median": float(family_meta["raw_length_median"]),
                    "raw_length_max": int(family_meta["raw_length_max"]),
                    "sampling_rank": int(family_meta["sampling_rank"]),
                    "mafft_auto_strategy": mafft_auto_strategy(
                        int(family_meta["ANO"]),
                        int(family_meta["raw_length_max"]),
                    ),
                    "pipeline_order": "->".join(order),
                    "load_average_1m": float(os.getloadavg()[0]),
                    **result,
                }
            )
            _save_runtime(rows, runtime_path)
            print(
                f"Interleaved: {completed_count}/{total}; repeat={repeat}; "
                f"{family_id}; order={'->'.join(order)}; "
                f"Sa={float(result['sa_end_to_end_seconds']):.2f}s; "
                f"MAFFT+Hen={float(result['henikoff_end_to_end_seconds']):.2f}s",
                flush=True,
            )
            del family, raw
            if repeat_position % 20 == 0:
                gc.collect()
                if device.type == "mps":
                    torch.mps.empty_cache()

    runtime = pd.DataFrame(rows).sort_values(["repeat", "repeat_position"])
    summary = aggregate_interleaved_runtime(runtime)
    summary.to_csv(output_dir / "runtime_summary.csv", index=False)
    protocol = {
        "dataset": str(dataset_dir),
        "families": int(manifest["FAM"].nunique()),
        "sequences": int(manifest["ANO"].sum()),
        "raw_residues": int(manifest["raw_residues"].sum()),
        "repeats": repeats,
        "schedule_seed": seed,
        "schedule": "family shuffle per repeat; within-family pipeline order randomization",
        "warmup_family": warmup_id,
        "warmup_seconds_excluded": warmup_seconds,
        "model_load_seconds_excluded": model_load_seconds,
        "mafft_version": mafft_version(),
        "mafft_threads": mafft_threads,
        "sa_model_id": spec.model_id,
        "sa_model_revision": spec.revision,
        "device": str(device),
        "dtype": str(next(model.parameters()).dtype),
        "token_budget": token_budget,
        "max_batch_size": max_batch_size,
        "max_residues_per_chunk": max_residues_per_chunk,
        "used_non_cuda_xformers_compat": used_xformers_compat,
        "patched_non_cuda_attention_reshape": patched_attention,
        "temporary_fasta_write_included": True,
        "input_family_load_included": False,
        "runtime_estimator": "sum of within-family medians across repeats",
        "machine": {
            "system": platform.system(),
            "release": platform.release(),
            "architecture": platform.machine(),
        },
    }
    (output_dir / "protocol.json").write_text(
        json.dumps(protocol, indent=2, ensure_ascii=False, default=json_default)
    )
    return runtime


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Interleave complete SaAMPLIFY and MAFFT weighting pipelines"
    )
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--stage-dir", type=Path, required=True)
    parser.add_argument("--classical-protocol-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=Path(".hf-cache-amplify"))
    parser.add_argument("--reference-predictions-path", type=Path)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--token-budget", type=int, default=8192)
    parser.add_argument("--max-batch-size", type=int, default=128)
    parser.add_argument("--max-residues-per-chunk", type=int, default=1022)
    parser.add_argument("--mafft-threads", type=int, default=10)
    parser.add_argument("--timeout-seconds", type=float, default=7200)
    parser.add_argument("--reuse", action="store_true")
    parser.add_argument("--limit-families", type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    runtime = benchmark_interleaved_end_to_end(
        args.dataset_dir,
        args.checkpoint_root,
        args.stage_dir,
        args.classical_protocol_path,
        args.output_dir,
        cache_dir=args.cache_dir,
        reference_predictions_path=args.reference_predictions_path,
        device_name=args.device,
        dtype_name=args.dtype,
        repeats=args.repeats,
        seed=args.seed,
        token_budget=args.token_budget,
        max_batch_size=args.max_batch_size,
        max_residues_per_chunk=args.max_residues_per_chunk,
        mafft_threads=args.mafft_threads,
        timeout_seconds=args.timeout_seconds,
        reuse=args.reuse,
        limit_families=args.limit_families,
    )
    print(aggregate_interleaved_runtime(runtime).to_string(index=False))


if __name__ == "__main__":
    main()
