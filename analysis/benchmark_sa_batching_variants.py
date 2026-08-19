from __future__ import annotations

import argparse
import gc
import json
import platform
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
from analysis.benchmark_interleaved_end_to_end import (
    DEFAULT_SEED,
    _load_reference_predictions,
    predict_frozen_head,
)
from analysis.evaluate_panther_fresh_holdout import _load_final_models
from analysis.panther_external_dataset import load_panther_family
from analysis.phylo_local import json_default
from analysis.refit_panther_multiscale_final import METHOD
from analysis.run_panther_sa_embeddings import sanitize_amplify_sequence


EXACT = "exact_cross_family_batching"
BUDGETED = "budgeted_two_windows"
VARIANTS = (EXACT, BUDGETED)


def build_family_cohorts(
    manifest: pd.DataFrame,
    residue_budget: int = 250_000,
) -> list[list[str]]:
    """Pack adjacent manifest families without splitting a family."""
    if residue_budget < 1:
        raise ValueError("residue_budget must be positive")
    required = {"FAM", "raw_residues"}
    missing = required - set(manifest)
    if missing:
        raise ValueError(f"Missing cohort columns: {sorted(missing)}")
    cohorts: list[list[str]] = []
    current: list[str] = []
    current_residues = 0
    for row in manifest.itertuples(index=False):
        residues = int(row.raw_residues)
        if current and current_residues + residues > residue_budget:
            cohorts.append(current)
            current = []
            current_residues = 0
        current.append(str(row.FAM))
        current_residues += residues
        if current_residues >= residue_budget:
            cohorts.append(current)
            current = []
            current_residues = 0
    if current:
        cohorts.append(current)
    return cohorts


def aggregate_variant_runtime(runtime: pd.DataFrame) -> pd.DataFrame:
    required = {"variant", "repeat", "cohort", "cohort_seconds"}
    missing = required - set(runtime)
    if missing:
        raise ValueError(f"Missing runtime columns: {sorted(missing)}")
    totals = (
        runtime.groupby(["variant", "repeat"], sort=False)["cohort_seconds"]
        .sum()
        .rename("repeat_total_seconds")
        .reset_index()
    )
    repeat_summary = (
        totals.groupby("variant", sort=False)["repeat_total_seconds"]
        .agg(["count", "mean", "median", "min", "max"])
        .rename(columns={"count": "repeats"})
        .reset_index()
    )
    primary = (
        runtime.groupby(["variant", "cohort"], sort=False)["cohort_seconds"]
        .median()
        .groupby("variant")
        .sum()
        .rename("sum_cohort_median_seconds")
        .reset_index()
    )
    return repeat_summary.merge(primary, on="variant", validate="one_to_one")


def _manifest_with_residues(dataset_dir: Path) -> pd.DataFrame:
    manifest = pd.read_csv(dataset_dir / "family_manifest.csv").sort_values(
        "sampling_rank"
    )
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
    return manifest


def _run_cohort_variant(
    variant: str,
    cohort: list[str],
    families: dict[str, dict],
    model,
    tokenizer,
    projection: np.ndarray,
    head_models: list[tuple[int, torch.nn.Module]],
    stage_dir: Path,
    device: torch.device,
    *,
    token_budget: int,
    max_batch_size: int,
    max_residues_per_chunk: int,
) -> tuple[list[dict[str, object]], dict[str, float | int]]:
    started = time.perf_counter()
    sequences: list[str] = []
    family_slices: dict[str, slice] = {}
    family_names: dict[str, list[str]] = {}
    replacements = 0
    for family_id in cohort:
        raw = families[family_id]["RAW"]
        names = list(raw)
        begin = len(sequences)
        sanitized = [sanitize_amplify_sequence(raw[name]) for name in names]
        sequences.extend(item[0] for item in sanitized)
        replacements += sum(item[1] for item in sanitized)
        family_slices[family_id] = slice(begin, len(sequences))
        family_names[family_id] = names
    max_chunks = 2 if variant == BUDGETED else None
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
        max_chunks_per_sequence=max_chunks,
    )
    prediction_rows: list[dict[str, object]] = []
    total_head_seconds = 0.0
    for family_id in cohort:
        family_slice = family_slices[family_id]
        family_artifacts = {
            key: value[family_slice]
            for key, value in artifacts.items()
            if key in {"embeddings", "summaries", "lengths", "embedded_lengths"}
        }
        prediction, head_timing = predict_frozen_head(
            family_id,
            family_names[family_id],
            family_artifacts,
            head_models,
            stage_dir,
            device,
        )
        total_head_seconds += head_timing["sa_head_seconds"]
        prediction_rows.extend(
            {
                "variant": variant,
                "FAM": family_id,
                "sequence": name,
                "prediction_weight": float(prediction[index]),
                "embedded_residues": int(
                    family_artifacts["embedded_lengths"][index]
                ),
                "raw_residues": int(family_artifacts["lengths"][index]),
            }
            for index, name in enumerate(family_names[family_id])
        )
    timing = {
        **embedding_timing,
        "families": len(cohort),
        "sequences": len(sequences),
        "sanitized_residues": replacements,
        "head_seconds": total_head_seconds,
        "cohort_seconds": time.perf_counter() - started,
    }
    del artifacts
    return prediction_rows, timing


def benchmark_sa_batching_variants(
    dataset_dir: str | Path,
    checkpoint_root: str | Path,
    stage_dir: str | Path,
    output_dir: str | Path,
    *,
    cache_dir: str | Path = ".hf-cache-amplify",
    reference_predictions_path: str | Path | None = None,
    device_name: str = "mps",
    dtype_name: str = "bfloat16",
    repeats: int = 3,
    seed: int = DEFAULT_SEED,
    residue_budget: int = 250_000,
    token_budget: int = 8192,
    max_batch_size: int = 128,
    max_residues_per_chunk: int = 1022,
    reuse: bool = False,
    limit_families: int | None = None,
) -> pd.DataFrame:
    dataset_dir = Path(dataset_dir)
    checkpoint_root = Path(checkpoint_root)
    stage_dir = Path(stage_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    runtime_path = output_dir / "runtime_by_cohort_repeat.csv"
    prediction_path = output_dir / "predictions_repeat0.csv.gz"
    manifest = _manifest_with_residues(dataset_dir)
    if limit_families is not None:
        manifest = manifest.iloc[:limit_families].copy()
    cohorts = build_family_cohorts(manifest, residue_budget)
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
    projection = fixed_gaussian_projection(spec.embedding_dimension, 128, 20260729)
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

    warmup_family_id = str(manifest.iloc[0]["FAM"])
    warmup_families = {
        warmup_family_id: load_panther_family(
            dataset_dir / "families", warmup_family_id
        )
    }
    warmup_started = time.perf_counter()
    _run_cohort_variant(
        EXACT,
        [warmup_family_id],
        warmup_families,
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
    warmup_seconds = time.perf_counter() - warmup_started

    runtime_rows: list[dict[str, object]] = []
    prediction_rows: list[dict[str, object]] = []
    if reuse and runtime_path.exists():
        runtime_rows = pd.read_csv(runtime_path).to_dict("records")
    if reuse and prediction_path.exists():
        prediction_rows = pd.read_csv(prediction_path).to_dict("records")
    completed = {
        (int(row["repeat"]), int(row["cohort"]), str(row["variant"]))
        for row in runtime_rows
    }
    total = repeats * len(cohorts) * len(VARIANTS)
    done = len(completed)
    for repeat in range(repeats):
        cohort_order = np.random.default_rng(seed + repeat).permutation(
            len(cohorts)
        )
        for position, cohort_index in enumerate(cohort_order, start=1):
            cohort = cohorts[int(cohort_index)]
            families = {
                family_id: load_panther_family(
                    dataset_dir / "families", family_id
                )
                for family_id in cohort
            }
            variant_order = list(VARIANTS)
            if (repeat + position) % 2:
                variant_order.reverse()
            for variant in variant_order:
                key = (repeat, int(cohort_index), variant)
                if key in completed:
                    continue
                predictions, timing = _run_cohort_variant(
                    variant,
                    cohort,
                    families,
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
                max_error = np.nan
                if variant == EXACT and reference:
                    errors = []
                    for row in predictions:
                        errors.append(
                            abs(
                                float(row["prediction_weight"])
                                - float(
                                    reference[str(row["FAM"])].loc[
                                        str(row["sequence"])
                                    ]
                                )
                            )
                        )
                    max_error = max(errors, default=0.0)
                    if max_error > 5e-3:
                        raise AssertionError(
                            "Cross-family batching changed frozen predictions"
                        )
                runtime_rows.append(
                    {
                        "repeat": repeat,
                        "cohort": int(cohort_index),
                        "cohort_position": position,
                        "variant": variant,
                        "family_ids": ";".join(cohort),
                        "reference_prediction_max_abs_error": max_error,
                        **timing,
                    }
                )
                if repeat == 0:
                    prediction_rows.extend(predictions)
                    pd.DataFrame(prediction_rows).to_csv(
                        prediction_path,
                        index=False,
                        compression="gzip",
                    )
                pd.DataFrame(runtime_rows).sort_values(
                    ["repeat", "cohort_position", "variant"]
                ).to_csv(runtime_path, index=False)
                done += 1
                print(
                    f"Sa variants: {done}/{total}; repeat={repeat}; "
                    f"cohort={int(cohort_index)}; {variant}; "
                    f"families={len(cohort)}; seconds={timing['cohort_seconds']:.2f}",
                    flush=True,
                )
            del families
            gc.collect()
            if device.type == "mps":
                torch.mps.empty_cache()

    runtime = pd.DataFrame(runtime_rows)
    aggregate_variant_runtime(runtime).to_csv(
        output_dir / "runtime_summary.csv", index=False
    )
    protocol = {
        "dataset": str(dataset_dir),
        "families": int(manifest["FAM"].nunique()),
        "sequences": int(manifest["ANO"].sum()),
        "raw_residues": int(manifest["raw_residues"].sum()),
        "variants": list(VARIANTS),
        "repeats": repeats,
        "schedule_seed": seed,
        "cohorts": len(cohorts),
        "cohort_residue_budget": residue_budget,
        "cohort_order": "adjacent sampling-rank families, shuffled by cohort per repeat",
        "variant_order": "alternating within each cohort",
        "primary_runtime_estimator": "sum of within-cohort medians over repeats",
        "model_load_seconds_excluded": model_load_seconds,
        "warmup_seconds_excluded": warmup_seconds,
        "token_budget": token_budget,
        "max_batch_size": max_batch_size,
        "max_residues_per_chunk": max_residues_per_chunk,
        "budgeted_max_chunks_per_sequence": 2,
        "used_non_cuda_xformers_compat": used_xformers_compat,
        "patched_non_cuda_attention_reshape": patched_attention,
        "device": str(device),
        "dtype": str(next(model.parameters()).dtype),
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
        description="Benchmark frozen exact and budgeted SaAMPLIFY batching"
    )
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--checkpoint-root", type=Path, required=True)
    parser.add_argument("--stage-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, default=Path(".hf-cache-amplify"))
    parser.add_argument("--reference-predictions-path", type=Path)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--dtype", default="bfloat16")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--residue-budget", type=int, default=250_000)
    parser.add_argument("--token-budget", type=int, default=8192)
    parser.add_argument("--max-batch-size", type=int, default=128)
    parser.add_argument("--max-residues-per-chunk", type=int, default=1022)
    parser.add_argument("--reuse", action="store_true")
    parser.add_argument("--limit-families", type=int)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    runtime = benchmark_sa_batching_variants(
        args.dataset_dir,
        args.checkpoint_root,
        args.stage_dir,
        args.output_dir,
        cache_dir=args.cache_dir,
        reference_predictions_path=args.reference_predictions_path,
        device_name=args.device,
        dtype_name=args.dtype,
        repeats=args.repeats,
        seed=args.seed,
        residue_budget=args.residue_budget,
        token_budget=args.token_budget,
        max_batch_size=args.max_batch_size,
        max_residues_per_chunk=args.max_residues_per_chunk,
        reuse=args.reuse,
        limit_families=args.limit_families,
    )
    print(aggregate_variant_runtime(runtime).to_string(index=False))


if __name__ == "__main__":
    main()
