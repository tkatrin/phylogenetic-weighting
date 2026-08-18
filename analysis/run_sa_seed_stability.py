from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from analysis.deepsets_model import (
    DeepSetsConfig,
    TrainingConfig,
    predict_families,
)
from analysis.distillation import (
    StudentPCAControl,
    build_augmented_features,
    center_embeddings_within_families,
    latent_geometry_features,
)
from analysis.embedding_feature_study import load_ordered_embeddings
from analysis.phylo_local import METRIC_NAMES, json_default
from analysis.run_sa_advanced_full_split import (
    _final_rows,
    _validate_full_rows,
)
from analysis.run_sa_advanced_models import _standardize
from analysis.sa_advanced_models import (
    GraphSpec,
    RankingObjective,
    build_family_graphs,
    predict_graph_model,
    refit_graph_model,
    refit_ranking_model,
)


STANDARD_METHOD = "sa_seed__standard_mlp"
GRAPH_METHOD = "sa_seed__graph_network"
ESMC_METHOD = "ridge_a10_pca_density"
DEFAULT_SEEDS = (42, 43, 44, 45, 46)


def hierarchical_paired_bootstrap(
    evaluation: pd.DataFrame,
    first: str,
    second: str,
    metric: str,
    n_boot: int = 4_000,
    seed: int = 42,
) -> dict:
    required = {"seed", "FAM", "method_name", metric}
    missing = required - set(evaluation)
    if missing:
        raise ValueError(f"Evaluation is missing columns: {sorted(missing)}")
    wide = evaluation.pivot(
        index=["seed", "FAM"],
        columns="method_name",
        values=metric,
    )
    if first not in wide or second not in wide:
        raise KeyError(f"Missing comparison method: {first} or {second}")
    differences = (wide[first] - wide[second]).unstack("FAM")
    if differences.isna().any().any():
        raise ValueError("Every seed/family pair must contain both methods")
    matrix = differences.to_numpy(dtype=np.float64)
    n_seeds, n_families = matrix.shape
    if n_seeds < 2 or n_families < 2:
        raise ValueError("Hierarchical bootstrap needs at least 2 seeds/families")
    rng = np.random.default_rng(seed)
    seed_draws = rng.integers(
        n_seeds,
        size=(n_boot, n_seeds),
    )
    family_draws = rng.integers(
        n_families,
        size=(n_boot, n_seeds, n_families),
    )
    sampled = matrix[
        seed_draws[:, :, None],
        family_draws,
    ].mean(axis=(1, 2))
    seed_macro = matrix.mean(axis=1)
    return {
        "first": first,
        "second": second,
        "metric": metric,
        "n_seeds": n_seeds,
        "n_families": n_families,
        "mean_delta": float(matrix.mean()),
        "ci_2.5": float(np.quantile(sampled, 0.025)),
        "ci_97.5": float(np.quantile(sampled, 0.975)),
        "seed_delta_std": float(seed_macro.std(ddof=1)),
        "seed_delta_min": float(seed_macro.min()),
        "seed_delta_max": float(seed_macro.max()),
        "win_rate_seed_family": float((matrix > 0).mean()),
    }


def _load_frozen_features(
    rows: pd.DataFrame,
    embedding_dir: Path,
    advanced_root: Path,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    final_rows = _final_rows(_validate_full_rows(rows))
    embeddings = load_ordered_embeddings(final_rows, embedding_dir)
    centered = center_embeddings_within_families(
        final_rows,
        embeddings,
    )
    projector = StudentPCAControl.load(
        advanced_root / "final_stage" / "centered_pca256.npz"
    )
    latent = projector.transform(centered)[:, :128]
    latent_geometry, _ = latent_geometry_features(final_rows, latent)
    native_state = np.load(
        advanced_root / "final_stage" / "native_geometry.npz"
    )
    native_geometry = native_state["geometry"].astype(np.float32)
    if native_geometry.shape != (len(final_rows), 96):
        raise AssertionError("Frozen native geometry has unexpected shape")
    augmented = build_augmented_features(
        embeddings,
        native_geometry,
        latent,
        latent_geometry,
    )
    train_mask = final_rows["split"].eq("train").to_numpy()
    standardized, mean, scale = _standardize(augmented, train_mask)

    checkpoint = torch.load(
        advanced_root / "sa_full__standard_mlp.pt",
        map_location="cpu",
        weights_only=False,
    )
    if not np.allclose(mean, checkpoint["feature_mean"], rtol=1e-5, atol=1e-6):
        raise AssertionError("Frozen feature mean differs from primary run")
    if not np.allclose(
        scale,
        checkpoint["feature_scale"],
        rtol=1e-5,
        atol=1e-6,
    ):
        raise AssertionError("Frozen feature scale differs from primary run")
    return final_rows, standardized, latent, np.vstack([mean, scale])


def _seed_complete(seed_dir: Path) -> bool:
    return all(
        (seed_dir / name).exists()
        for name in (
            "standard_predictions.csv.gz",
            "standard_evaluation.csv",
            "standard_history.csv",
            "standard_checkpoint.pt",
            "graph_predictions.csv.gz",
            "graph_evaluation.csv",
            "graph_history.csv",
            "graph_checkpoint.pt",
            "runtime.csv",
        )
    )


def _load_seed(seed_dir: Path) -> dict[str, pd.DataFrame]:
    return {
        "predictions": pd.concat(
            [
                pd.read_csv(seed_dir / "standard_predictions.csv.gz"),
                pd.read_csv(seed_dir / "graph_predictions.csv.gz"),
            ],
            ignore_index=True,
            sort=False,
        ),
        "evaluation": pd.concat(
            [
                pd.read_csv(seed_dir / "standard_evaluation.csv"),
                pd.read_csv(seed_dir / "graph_evaluation.csv"),
            ],
            ignore_index=True,
            sort=False,
        ),
        "history": pd.concat(
            [
                pd.read_csv(seed_dir / "standard_history.csv"),
                pd.read_csv(seed_dir / "graph_history.csv"),
            ],
            ignore_index=True,
            sort=False,
        ),
        "runtime": pd.read_csv(seed_dir / "runtime.csv"),
    }


def _save_checkpoint(
    path: Path,
    result: dict,
    metadata: dict,
) -> None:
    torch.save(
        {
            "state_dict": result["model"].cpu().state_dict(),
            **metadata,
        },
        path,
    )


def run_seed_stability(
    rows: pd.DataFrame,
    embedding_dir: str | Path,
    advanced_root: str | Path,
    original_result_dir: str | Path,
    output_dir: str | Path,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    device_name: str = "cpu",
    reuse: bool = False,
) -> dict:
    if len(seeds) < 3 or len(set(seeds)) != len(seeds):
        raise ValueError("Provide at least three distinct seeds")
    embedding_dir = Path(embedding_dir)
    advanced_root = Path(advanced_root)
    original_result_dir = Path(original_result_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(device_name)

    print("Reconstructing the frozen train+validation feature pipeline")
    final_rows, standardized, latent, standardizer = _load_frozen_features(
        rows,
        embedding_dir,
        advanced_root,
    )
    standard_primary = torch.load(
        advanced_root / "sa_full__standard_mlp.pt",
        map_location="cpu",
        weights_only=False,
    )
    graph_primary = torch.load(
        advanced_root / "sa_full__graph_inner_selected.pt",
        map_location="cpu",
        weights_only=False,
    )
    standard_config = DeepSetsConfig(**standard_primary["model_config"])
    graph_spec = GraphSpec(**graph_primary["graph_spec"])
    standard_objective = RankingObjective(
        **standard_primary["ranking_objective"]
    )
    graph_objective = RankingObjective(**graph_primary["ranking_objective"])
    if standard_objective != graph_objective:
        raise AssertionError("Both frozen models must use the same objective")
    standard_epochs = int(standard_primary["selected_epochs"])
    graph_epochs = int(graph_primary["selected_epochs"])
    base_training = TrainingConfig(**standard_primary["training_config"])
    if standard_epochs != 5 or graph_epochs != 8:
        raise AssertionError("Frozen epoch counts unexpectedly changed")
    if graph_spec.name != "knn10_layers2":
        raise AssertionError("Frozen graph configuration unexpectedly changed")

    print(f"Building the frozen k={graph_spec.k} family graphs")
    graphs = build_family_graphs(
        final_rows,
        latent,
        k_values=(graph_spec.k,),
    )[graph_spec.k]
    parts = {
        "predictions": [],
        "evaluation": [],
        "history": [],
        "runtime": [],
    }
    for position, seed in enumerate(seeds, start=1):
        seed_dir = output_dir / f"seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        if reuse and _seed_complete(seed_dir):
            print(f"Seed {seed}: reusing completed artifacts")
            completed = _load_seed(seed_dir)
            for key, value in completed.items():
                parts[key].append(value)
            continue
        print(f"\n========== Seed {seed} ({position}/{len(seeds)}) ==========")
        training = replace(base_training, seed=int(seed))

        standard_result = refit_ranking_model(
            final_rows,
            standardized,
            standard_config,
            training,
            standard_objective,
            standard_epochs,
            device,
        )
        standard_predictions, standard_evaluation = predict_families(
            standard_result["model"],
            standardized,
            final_rows,
            "test",
            device,
            STANDARD_METHOD,
        )
        standard_predictions["seed"] = seed
        standard_evaluation["seed"] = seed
        standard_history = standard_result["history"].copy()
        standard_history["seed"] = seed
        standard_history["method_name"] = STANDARD_METHOD
        _save_checkpoint(
            seed_dir / "standard_checkpoint.pt",
            standard_result,
            {
                "seed": seed,
                "model_config": asdict(standard_config),
                "training_config": asdict(training),
                "ranking_objective": asdict(standard_objective),
                "selected_epochs": standard_epochs,
                "feature_mean": standardizer[0],
                "feature_scale": standardizer[1],
                "selection": "frozen before multi-seed test evaluation",
            },
        )

        graph_result = refit_graph_model(
            final_rows,
            standardized,
            graphs,
            graph_spec,
            training,
            graph_objective,
            graph_epochs,
            device,
        )
        graph_predictions, graph_evaluation = predict_graph_model(
            graph_result["model"],
            standardized,
            final_rows,
            graphs,
            "test",
            device,
            GRAPH_METHOD,
        )
        graph_predictions["seed"] = seed
        graph_evaluation["seed"] = seed
        graph_history = graph_result["history"].copy()
        graph_history["seed"] = seed
        graph_history["method_name"] = GRAPH_METHOD
        _save_checkpoint(
            seed_dir / "graph_checkpoint.pt",
            graph_result,
            {
                "seed": seed,
                "graph_spec": asdict(graph_spec),
                "training_config": asdict(training),
                "ranking_objective": asdict(graph_objective),
                "selected_epochs": graph_epochs,
                "feature_mean": standardizer[0],
                "feature_scale": standardizer[1],
                "selection": "frozen before multi-seed test evaluation",
            },
        )
        runtime = pd.DataFrame(
            [
                {
                    "seed": seed,
                    "method_name": STANDARD_METHOD,
                    "fit_seconds": standard_result["training_seconds"],
                    "selected_epochs": standard_epochs,
                },
                {
                    "seed": seed,
                    "method_name": GRAPH_METHOD,
                    "fit_seconds": graph_result["training_seconds"],
                    "selected_epochs": graph_epochs,
                },
            ]
        )
        standard_predictions.to_csv(
            seed_dir / "standard_predictions.csv.gz",
            index=False,
            compression="gzip",
        )
        standard_evaluation.to_csv(
            seed_dir / "standard_evaluation.csv",
            index=False,
        )
        standard_history.to_csv(
            seed_dir / "standard_history.csv",
            index=False,
        )
        graph_predictions.to_csv(
            seed_dir / "graph_predictions.csv.gz",
            index=False,
            compression="gzip",
        )
        graph_evaluation.to_csv(
            seed_dir / "graph_evaluation.csv",
            index=False,
        )
        graph_history.to_csv(
            seed_dir / "graph_history.csv",
            index=False,
        )
        runtime.to_csv(seed_dir / "runtime.csv", index=False)
        for key, value in (
            (
                "predictions",
                pd.concat(
                    [standard_predictions, graph_predictions],
                    ignore_index=True,
                    sort=False,
                ),
            ),
            (
                "evaluation",
                pd.concat(
                    [standard_evaluation, graph_evaluation],
                    ignore_index=True,
                    sort=False,
                ),
            ),
            (
                "history",
                pd.concat(
                    [standard_history, graph_history],
                    ignore_index=True,
                    sort=False,
                ),
            ),
            ("runtime", runtime),
        ):
            parts[key].append(value)
        print(
            f"Seed {seed}: standard Spearman="
            f"{standard_evaluation['spearman'].mean():.4f}; "
            f"graph={graph_evaluation['spearman'].mean():.4f}"
        )

    combined = {
        key: pd.concat(value, ignore_index=True, sort=False)
        for key, value in parts.items()
    }
    evaluation = combined["evaluation"]
    expected_rows = len(seeds) * 2 * 60
    if len(evaluation) != expected_rows:
        raise AssertionError(
            f"Expected {expected_rows} evaluation rows, got {len(evaluation)}"
        )
    if evaluation.groupby(["seed", "method_name", "FAM"]).size().ne(1).any():
        raise AssertionError("Every seed/method/family must be unique")

    baseline = pd.read_csv(
        original_result_dir / "test_per_family_eval.csv"
    )
    baseline = baseline[baseline["method_name"].eq(ESMC_METHOD)].copy()
    baseline_parts = []
    for seed in seeds:
        part = baseline.copy()
        part["seed"] = seed
        baseline_parts.append(part)
    comparison_evaluation = pd.concat(
        [evaluation, *baseline_parts],
        ignore_index=True,
        sort=False,
    )
    per_seed_records = []
    for (method_name, seed), group in comparison_evaluation.groupby(
        ["method_name", "seed"],
        sort=False,
    ):
        record = {
            "method_name": method_name,
            "seed": int(seed),
            "n_families": int(group["FAM"].nunique()),
        }
        for metric in METRIC_NAMES:
            record[metric] = float(group[metric].mean())
        per_seed_records.append(record)
    per_seed_summary = pd.DataFrame(per_seed_records)

    aggregate_records = []
    for method_name, group in per_seed_summary.groupby("method_name"):
        record = {
            "method_name": method_name,
            "n_seeds": int(group["seed"].nunique()),
        }
        for metric in METRIC_NAMES:
            values = group[metric].to_numpy(dtype=np.float64)
            record[f"{metric}_seed_mean"] = float(values.mean())
            record[f"{metric}_seed_std"] = float(values.std(ddof=1))
            record[f"{metric}_seed_min"] = float(values.min())
            record[f"{metric}_seed_max"] = float(values.max())
        aggregate_records.append(record)
    seed_summary = pd.DataFrame(aggregate_records).sort_values(
        "spearman_seed_mean",
        ascending=False,
    )
    comparisons = pd.DataFrame(
        [
            hierarchical_paired_bootstrap(
                comparison_evaluation,
                first,
                second,
                metric,
            )
            for first, second in (
                (GRAPH_METHOD, STANDARD_METHOD),
                (GRAPH_METHOD, ESMC_METHOD),
                (STANDARD_METHOD, ESMC_METHOD),
            )
            for metric in METRIC_NAMES
        ]
    )
    inference_runtime = (
        evaluation.groupby(["method_name", "seed"])[
            "forward_seconds_single"
        ]
        .agg(["median", "sum"])
        .reset_index()
        .rename(
            columns={
                "median": "median_seconds_per_family",
                "sum": "seconds_for_60_families",
            }
        )
    )
    interpretation = {
        "seeds": list(seeds),
        "n_seeds": len(seeds),
        "selection_repeated": False,
        "features_refit": False,
        "frozen_feature_source": str(
            advanced_root / "final_stage"
        ),
        "standard_epochs": standard_epochs,
        "graph_epochs": graph_epochs,
        "graph_spec": asdict(graph_spec),
        "test_families_per_seed": 60,
        "uncertainty": (
            "hierarchical bootstrap resampling seeds and families"
        ),
    }
    combined["predictions"].to_csv(
        output_dir / "test_predictions_all_seeds.csv.gz",
        index=False,
        compression="gzip",
    )
    evaluation.to_csv(
        output_dir / "test_evaluation_all_seeds.csv",
        index=False,
    )
    comparison_evaluation.to_csv(
        output_dir / "comparison_evaluation_all_seeds.csv",
        index=False,
    )
    per_seed_summary.to_csv(
        output_dir / "per_seed_summary.csv",
        index=False,
    )
    seed_summary.to_csv(output_dir / "seed_summary.csv", index=False)
    comparisons.to_csv(
        output_dir / "hierarchical_comparisons.csv",
        index=False,
    )
    combined["history"].to_csv(
        output_dir / "training_history.csv",
        index=False,
    )
    combined["runtime"].to_csv(
        output_dir / "fit_runtime.csv",
        index=False,
    )
    inference_runtime.to_csv(
        output_dir / "inference_runtime.csv",
        index=False,
    )
    (output_dir / "interpretation.json").write_text(
        json.dumps(interpretation, indent=2, default=json_default)
    )
    print(seed_summary.to_string(index=False))
    return {
        **combined,
        "comparison_evaluation": comparison_evaluation,
        "per_seed_summary": per_seed_summary,
        "seed_summary": seed_summary,
        "comparisons": comparisons,
        "inference_runtime": inference_runtime,
        "interpretation": interpretation,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--embedding-dir", type=Path, required=True)
    parser.add_argument("--advanced-root", type=Path, required=True)
    parser.add_argument("--original-result-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--reuse", action="store_true")
    args = parser.parse_args()
    run_seed_stability(
        pd.read_csv(args.rows),
        args.embedding_dir,
        args.advanced_root,
        args.original_result_dir,
        args.output,
        tuple(args.seeds),
        args.device,
        args.reuse,
    )


if __name__ == "__main__":
    main()
