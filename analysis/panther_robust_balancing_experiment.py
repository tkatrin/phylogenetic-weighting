from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import time
from dataclasses import asdict, replace
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch
from torch import nn

from analysis.deepsets_model import family_indices, set_reproducible_seed
from analysis.distillation import center_embeddings_within_families
from analysis.embedding_feature_study import load_ordered_embeddings
from analysis.panther_external_dataset import load_panther_family
from analysis.phylo_local import (
    alignment_matrix,
    effective_size,
    henikoff_weights,
    paired_bootstrap,
)
from analysis.phylogenetic_weight_metrics import (
    log_neff_error,
    quantile_balanced_absolute_error,
    representation_weighted_rmse,
)
from analysis.run_adaptive_kernel_tree_cv import _load_cached_stage_features
from analysis.run_panther_external_study import (
    HENIKOFF,
    PANTHER_SELECTED_CLUSTERING,
    _selected_clustering_prediction,
)
from analysis.sa_residue_models import load_residue_static_features
from analysis.train_panther_adaptive_final import build_panther_development_rows
from analysis.tree_wasserstein_models import (
    TREE_OBJECTIVES,
    AdaptiveKernelConfig,
    AdaptiveKernelWeighting,
    FamilyKernelStore,
    MultiScaleAdaptiveWeighting,
    MultiScaleKernelConfig,
    RobustBalancingObjective,
    TreeGeometry,
    TreeTrainingConfig,
    build_tree_geometries,
    robust_balancing_loss,
    tree_objective_loss,
)


CURRENT_BALANCED = "current_arch__balanced_loss"
CURRENT_ROBUST = "current_arch__robust_loss"
MULTISCALE_BALANCED = "multiscale_arch__balanced_loss"
MULTISCALE_ROBUST = "multiscale_arch__robust_loss"
ROBUST_ENSEMBLE = "multiscale_or_selected__robust_seed_ensemble"
VARIANTS = (
    CURRENT_BALANCED,
    CURRENT_ROBUST,
    MULTISCALE_BALANCED,
    MULTISCALE_ROBUST,
)
ERROR_METRICS = (
    "representation_weighted_rmse",
    "quantile_balanced_mae",
    "log_neff_error",
    "phylogenetic_z2",
    "normalized_tree_wasserstein",
    "rmse",
    "mae",
    "mae_high_positive",
)


def robust_selection_score(metrics: dict[str, float], z2_gate: float) -> float:
    """Lexicographic-like score: quality first, with a hard Z2 pressure."""
    core = (
        metrics["representation_weighted_rmse"]
        + 0.25 * metrics["quantile_balanced_mae"]
        + 0.25 * metrics["log_neff_error"]
    )
    violation = max(metrics["phylogenetic_z2"] - z2_gate, 0.0)
    return float(core + 100.0 * violation)


def _prediction_metrics(
    geometry: TreeGeometry,
    prediction: np.ndarray,
) -> dict[str, float]:
    target = geometry.target_weights.astype(np.float64)
    prediction = np.asarray(prediction, dtype=np.float64)
    probability = prediction / prediction.sum()
    predicted_mass = geometry.descendant_matrix.astype(np.float64) @ probability
    difference = predicted_mass - geometry.target_edge_mass.astype(np.float64)
    branch = geometry.branch_lengths.astype(np.float64)
    z2 = math.sqrt(float(np.sum(branch * difference**2)) / max(branch.sum(), 1e-12))
    numerator = float(np.sum(branch * np.abs(difference)))
    denominator = float(
        np.sum(branch * (predicted_mass + geometry.target_edge_mass))
    )
    strata = quantile_balanced_absolute_error(target, prediction)
    return {
        "representation_weighted_rmse": representation_weighted_rmse(
            target, prediction
        ),
        "quantile_balanced_mae": strata["quantile_balanced_mae"],
        "log_neff_error": log_neff_error(target, prediction),
        "phylogenetic_z2": z2,
        "normalized_tree_wasserstein": (
            numerator / denominator if denominator > 1e-12 else math.nan
        ),
        "rmse": float(np.sqrt(np.mean((prediction - target) ** 2))),
        "mae": float(np.mean(np.abs(prediction - target))),
        "mae_zero": strata.get("mae_zero", math.nan),
        "mae_low_positive": strata.get("mae_low_positive", math.nan),
        "mae_middle_positive": strata.get("mae_middle_positive", math.nan),
        "mae_high_positive": strata.get("mae_high_positive", math.nan),
        "target_neff": effective_size(target),
        "predicted_neff": effective_size(prediction),
    }


def _forward(
    model: nn.Module,
    features: np.ndarray,
    index: np.ndarray,
    kernel_store: FamilyKernelStore,
    family_id: str,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    feature_tensor = torch.from_numpy(features[index]).to(device=device, dtype=torch.float32)
    distances, statistics = kernel_store.tensors(family_id, device)
    return model(feature_tensor, distances, statistics)


@torch.inference_mode()
def _evaluate_model(
    model: nn.Module,
    rows: pd.DataFrame,
    features: np.ndarray,
    kernel_store: FamilyKernelStore,
    geometries: dict[str, TreeGeometry],
    split: str,
    device: torch.device,
    method_name: str,
    collect_predictions: bool = True,
) -> tuple[dict[str, float], pd.DataFrame, pd.DataFrame]:
    model.eval()
    metric_rows = []
    prediction_parts = []
    for family_id, index in family_indices(rows, split).items():
        output = _forward(model, features, index, kernel_store, family_id, device)
        prediction = output["weight"].float().cpu().numpy()
        metrics = _prediction_metrics(geometries[family_id], prediction)
        metric_rows.append(
            {
                "method_name": method_name,
                "FAM": family_id,
                "ANO": len(index),
                **metrics,
            }
        )
        if collect_predictions:
            part = rows.loc[
                index, ["FAM", "ANO", "sequence", "phylo_weight"]
            ].copy()
            part["prediction_weight"] = prediction
            part["method_name"] = method_name
            prediction_parts.append(part)
    frame = pd.DataFrame(metric_rows)
    macro = {
        metric: float(frame[metric].mean())
        for metric in ERROR_METRICS
    }
    predictions = (
        pd.concat(prediction_parts, ignore_index=True)
        if prediction_parts
        else pd.DataFrame()
    )
    return macro, frame, predictions


def _loss(
    output: dict[str, torch.Tensor],
    geometry: TreeGeometry,
    objective_name: str,
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, float]]:
    if objective_name == "balanced":
        return tree_objective_loss(
            output,
            geometry,
            TREE_OBJECTIVES[1],
            device,
        )
    if objective_name == "robust":
        return robust_balancing_loss(
            output,
            geometry,
            RobustBalancingObjective(),
            device,
        )
    raise KeyError(objective_name)


def _train_epoch(
    model: nn.Module,
    rows: pd.DataFrame,
    features: np.ndarray,
    kernel_store: FamilyKernelStore,
    geometries: dict[str, TreeGeometry],
    objective_name: str,
    config: TreeTrainingConfig,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    rng: np.random.Generator,
) -> dict[str, float]:
    model.train()
    groups = family_indices(rows, "train")
    order = list(groups)
    rng.shuffle(order)
    optimizer.zero_grad(set_to_none=True)
    totals: dict[str, list[float]] = {}
    for position, family_id in enumerate(order, start=1):
        output = _forward(
            model, features, groups[family_id], kernel_store, family_id, device
        )
        loss, components = _loss(
            output, geometries[family_id], objective_name, device
        )
        (loss / config.accumulation_families).backward()
        if position % config.accumulation_families == 0 or position == len(order):
            nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        for name, value in components.items():
            totals.setdefault(name, []).append(value)
    return {name: float(np.mean(values)) for name, values in totals.items()}


def _fit_with_validation(
    model: nn.Module,
    rows: pd.DataFrame,
    features: np.ndarray,
    kernel_store: FamilyKernelStore,
    geometries: dict[str, TreeGeometry],
    objective_name: str,
    config: TreeTrainingConfig,
    z2_gate: float,
    device: torch.device,
    method_name: str,
) -> dict:
    set_reproducible_seed(config.seed)
    model = model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2, min_lr=1e-5
    )
    rng = np.random.default_rng(config.seed)
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    best_score = math.inf
    stale = 0
    history = []
    started = time.perf_counter()
    for epoch in range(1, config.max_epochs + 1):
        train_metrics = _train_epoch(
            model,
            rows,
            features,
            kernel_store,
            geometries,
            objective_name,
            config,
            optimizer,
            device,
            rng,
        )
        validation, _, _ = _evaluate_model(
            model,
            rows,
            features,
            kernel_store,
            geometries,
            "validation",
            device,
            method_name,
            collect_predictions=False,
        )
        score = robust_selection_score(validation, z2_gate)
        scheduler.step(score)
        history.append(
            {
                "epoch": epoch,
                "selection_score": score,
                "z2_gate": z2_gate,
                "z2_gate_satisfied": validation["phylogenetic_z2"] <= z2_gate,
                **{f"validation_{key}": value for key, value in validation.items()},
                **{f"train_{key}": value for key, value in train_metrics.items()},
            }
        )
        if score < best_score - config.min_delta:
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            best_score = score
            stale = 0
        else:
            stale += 1
        if epoch == 1 or epoch % 5 == 0:
            print(
                f"{method_name} epoch {epoch}: repr={validation['representation_weighted_rmse']:.4f}, "
                f"Z2={validation['phylogenetic_z2']:.4f}, score={score:.4f}",
                flush=True,
            )
        if stale >= config.patience:
            break
    model.load_state_dict(best_state)
    macro, per_family, predictions = _evaluate_model(
        model,
        rows,
        features,
        kernel_store,
        geometries,
        "validation",
        device,
        method_name,
    )
    return {
        "model": model,
        "best_epoch": best_epoch,
        "selection_score": robust_selection_score(macro, z2_gate),
        "validation_metrics": macro,
        "per_family": per_family,
        "predictions": predictions,
        "history": pd.DataFrame(history),
        "training_seconds": time.perf_counter() - started,
    }


def _refit_fixed_epochs(
    model: nn.Module,
    rows: pd.DataFrame,
    features: np.ndarray,
    kernel_store: FamilyKernelStore,
    geometries: dict[str, TreeGeometry],
    objective_name: str,
    config: TreeTrainingConfig,
    epochs: int,
    device: torch.device,
) -> tuple[nn.Module, pd.DataFrame, float]:
    set_reproducible_seed(config.seed)
    model = model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    rng = np.random.default_rng(config.seed)
    history = []
    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        values = _train_epoch(
            model,
            rows,
            features,
            kernel_store,
            geometries,
            objective_name,
            config,
            optimizer,
            device,
            rng,
        )
        history.append({"epoch": epoch, **values})
    return model, pd.DataFrame(history), time.perf_counter() - started


def _model_factory(architecture: str, input_dim: int) -> tuple[Callable[[], nn.Module], dict]:
    if architecture == "current":
        config = AdaptiveKernelConfig(input_dim=input_dim)
        return lambda: AdaptiveKernelWeighting(config), asdict(config)
    if architecture == "multiscale":
        config = MultiScaleKernelConfig(input_dim=input_dim)
        return lambda: MultiScaleAdaptiveWeighting(config), asdict(config)
    raise KeyError(architecture)


def _classical_validation(
    rows: pd.DataFrame,
    geometries: dict[str, TreeGeometry],
    dataset_dir: Path,
    classical_protocol_path: Path,
) -> pd.DataFrame:
    config = pd.Series(
        json.loads(classical_protocol_path.read_text())["panther_selected_clustering"]
    )
    records = []
    validation_families = rows.loc[rows["split"].eq("validation"), "FAM"].unique()
    for family_id in validation_families:
        family = load_panther_family(dataset_dir / "families", family_id)
        names = list(family["ASQ"])
        encoded = alignment_matrix(family["ASQ"], names)
        predictions = {
            HENIKOFF: henikoff_weights(encoded),
            PANTHER_SELECTED_CLUSTERING: _selected_clustering_prediction(
                encoded, config
            ),
        }
        for method, prediction in predictions.items():
            records.append(
                {
                    "method_name": method,
                    "FAM": family_id,
                    "ANO": len(names),
                    **_prediction_metrics(geometries[family_id], prediction),
                }
            )
    return pd.DataFrame(records)


def _summary(per_family: pd.DataFrame) -> pd.DataFrame:
    return (
        per_family.groupby("method_name", as_index=False)[list(ERROR_METRICS)]
        .mean()
        .sort_values("representation_weighted_rmse")
    )


def run_robust_balancing_experiment(
    dataset_dir: str | Path,
    embedding_root: str | Path,
    stage_dir: str | Path,
    classical_protocol_path: str | Path,
    output_dir: str | Path,
    device_name: str = "mps",
    max_epochs: int = 20,
    patience: int = 4,
    seeds: tuple[int, ...] = (42, 43, 44, 45, 46),
    reuse: bool = False,
) -> dict:
    dataset_dir = Path(dataset_dir)
    embedding_root = Path(embedding_root)
    stage_dir = Path(stage_dir)
    classical_protocol_path = Path(classical_protocol_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(device_name)
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is unavailable")

    rows, families = build_panther_development_rows(dataset_dir)
    if set(rows["split"]) != {"train", "validation"}:
        raise AssertionError("Only development train/validation rows are allowed")
    embeddings = load_ordered_embeddings(rows, embedding_root / "embeddings")
    centered = center_embeddings_within_families(rows, embeddings)
    residue_static = load_residue_static_features(
        rows, embedding_root / "residue_summaries"
    )
    features, latent = _load_cached_stage_features(
        rows, embeddings, centered, residue_static, stage_dir
    )
    kernel_store = FamilyKernelStore(rows, latent)
    geometries = build_tree_geometries(rows, families, rooting="as_is")
    classical = _classical_validation(
        rows, geometries, dataset_dir, classical_protocol_path
    )
    classical.to_csv(output_dir / "classical_validation_metrics.csv", index=False)
    classical_z2 = classical.groupby("method_name")["phylogenetic_z2"].mean()
    z2_baseline = float(classical_z2.min())
    z2_gate = 1.05 * z2_baseline
    training_config = TreeTrainingConfig(
        seed=42, max_epochs=max_epochs, patience=patience
    )

    variant_results = []
    metric_parts = [classical]
    prediction_parts = []
    factories: dict[str, tuple[Callable[[], nn.Module], str, str, dict]] = {}
    for variant in VARIANTS:
        architecture = "multiscale" if variant.startswith("multiscale") else "current"
        objective_name = "robust" if "robust" in variant else "balanced"
        factory, model_config = _model_factory(architecture, features.shape[1])
        factories[variant] = (factory, architecture, objective_name, model_config)
        variant_dir = output_dir / variant
        variant_dir.mkdir(parents=True, exist_ok=True)
        complete = all(
            (variant_dir / name).exists()
            for name in (
                "selection.json",
                "checkpoint.pt",
                "validation_metrics.csv",
                "validation_predictions.csv.gz",
                "training_history.csv",
            )
        )
        if reuse and complete:
            selection = json.loads((variant_dir / "selection.json").read_text())
            per_family = pd.read_csv(variant_dir / "validation_metrics.csv")
            predictions = pd.read_csv(variant_dir / "validation_predictions.csv.gz")
            print(f"Robust ablation reused: {variant}", flush=True)
        else:
            print(f"Robust ablation training: {variant}", flush=True)
            result = _fit_with_validation(
                factory(),
                rows,
                features,
                kernel_store,
                geometries,
                objective_name,
                training_config,
                z2_gate,
                device,
                variant,
            )
            selection = {
                "variant": variant,
                "architecture": architecture,
                "objective": objective_name,
                "selected_epochs": int(result["best_epoch"]),
                "selection_score": float(result["selection_score"]),
                "z2_gate": z2_gate,
                "z2_gate_satisfied": result["validation_metrics"]["phylogenetic_z2"] <= z2_gate,
                "validation_metrics": result["validation_metrics"],
                "training_seconds": result["training_seconds"],
                "model_config": model_config,
                "disclosed_test_used": False,
            }
            (variant_dir / "selection.json").write_text(
                json.dumps(selection, indent=2)
            )
            result["history"].to_csv(variant_dir / "training_history.csv", index=False)
            per_family = result["per_family"]
            predictions = result["predictions"]
            per_family.to_csv(variant_dir / "validation_metrics.csv", index=False)
            predictions.to_csv(
                variant_dir / "validation_predictions.csv.gz",
                index=False,
                compression="gzip",
            )
            torch.save(
                {
                    "state_dict": {
                        key: value.detach().cpu()
                        for key, value in result["model"].state_dict().items()
                    },
                    **selection,
                },
                variant_dir / "checkpoint.pt",
            )
            del result
            gc.collect()
            if device.type == "mps":
                torch.mps.empty_cache()
        variant_results.append(selection)
        metric_parts.append(per_family)
        prediction_parts.append(predictions)

    selection_frame = pd.DataFrame(
        [
            {
                "variant": item["variant"],
                "architecture": item["architecture"],
                "objective": item["objective"],
                "selected_epochs": item["selected_epochs"],
                "selection_score": item["selection_score"],
                "z2_gate": item["z2_gate"],
                "z2_gate_satisfied": item["z2_gate_satisfied"],
                **item["validation_metrics"],
            }
            for item in variant_results
        ]
    ).sort_values(
        ["z2_gate_satisfied", "selection_score"], ascending=[False, True]
    )
    selected_variant = str(selection_frame.iloc[0]["variant"])
    selection_frame["selected"] = selection_frame["variant"].eq(selected_variant)
    selection_frame.to_csv(output_dir / "architecture_objective_selection.csv", index=False)

    selected_epochs = int(selection_frame.iloc[0]["selected_epochs"])
    factory, architecture, objective_name, model_config = factories[selected_variant]
    seed_prediction_parts = []
    seed_metric_parts = []
    seed_runtime = []
    for seed in sorted(set(map(int, seeds))):
        seed_dir = output_dir / "selected_seed_ensemble" / f"seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        if reuse and (seed_dir / "validation_predictions.csv.gz").exists():
            predictions = pd.read_csv(seed_dir / "validation_predictions.csv.gz")
            per_family = pd.read_csv(seed_dir / "validation_metrics.csv")
            runtime = json.loads((seed_dir / "runtime.json").read_text())
        else:
            print(
                f"Selected refit seed {seed}: {selected_variant}, epochs={selected_epochs}",
                flush=True,
            )
            model, history, elapsed = _refit_fixed_epochs(
                factory(),
                rows,
                features,
                kernel_store,
                geometries,
                objective_name,
                replace(training_config, seed=seed),
                selected_epochs,
                device,
            )
            _, per_family, predictions = _evaluate_model(
                model,
                rows,
                features,
                kernel_store,
                geometries,
                "validation",
                device,
                f"{selected_variant}__seed_{seed}",
            )
            history.to_csv(seed_dir / "training_history.csv", index=False)
            predictions.to_csv(
                seed_dir / "validation_predictions.csv.gz",
                index=False,
                compression="gzip",
            )
            per_family.to_csv(seed_dir / "validation_metrics.csv", index=False)
            torch.save(
                {
                    "state_dict": {
                        key: value.detach().cpu()
                        for key, value in model.state_dict().items()
                    },
                    "seed": seed,
                    "variant": selected_variant,
                    "architecture": architecture,
                    "objective": objective_name,
                    "epochs": selected_epochs,
                    "model_config": model_config,
                    "disclosed_test_used": False,
                },
                seed_dir / "checkpoint.pt",
            )
            runtime = {"seed": seed, "training_seconds": elapsed, "epochs": selected_epochs}
            (seed_dir / "runtime.json").write_text(json.dumps(runtime, indent=2))
            del model
            gc.collect()
            if device.type == "mps":
                torch.mps.empty_cache()
        predictions["seed"] = seed
        per_family["seed"] = seed
        seed_prediction_parts.append(predictions)
        seed_metric_parts.append(per_family)
        seed_runtime.append(runtime)

    seed_predictions = pd.concat(seed_prediction_parts, ignore_index=True)
    ensemble = (
        seed_predictions.groupby(
            ["FAM", "ANO", "sequence", "phylo_weight"],
            as_index=False,
            sort=False,
        )["prediction_weight"]
        .mean()
    )
    ensemble["method_name"] = ROBUST_ENSEMBLE
    ensemble_metric_rows = []
    for family_id, group in ensemble.groupby("FAM", sort=False):
        expected_names = rows.loc[
            rows["FAM"].eq(family_id) & rows["split"].eq("validation"),
            "sequence",
        ].astype(str).tolist()
        ordered_prediction = (
            group.set_index("sequence")
            .loc[expected_names, "prediction_weight"]
            .to_numpy()
        )
        ensemble_metric_rows.append(
            {
                "method_name": ROBUST_ENSEMBLE,
                "FAM": family_id,
                "ANO": int(group["ANO"].iloc[0]),
                **_prediction_metrics(
                    geometries[family_id], ordered_prediction
                ),
            }
        )
    ensemble_metrics = pd.DataFrame(ensemble_metric_rows)
    ensemble.to_csv(
        output_dir / "selected_seed_ensemble_predictions.csv.gz",
        index=False,
        compression="gzip",
    )
    ensemble_metrics.to_csv(
        output_dir / "selected_seed_ensemble_metrics.csv", index=False
    )
    pd.concat(seed_metric_parts, ignore_index=True).to_csv(
        output_dir / "selected_seed_metrics.csv", index=False
    )
    pd.DataFrame(seed_runtime).to_csv(output_dir / "selected_seed_runtime.csv", index=False)

    all_metrics = pd.concat([*metric_parts, ensemble_metrics], ignore_index=True)
    all_metrics.to_csv(output_dir / "all_validation_metrics.csv", index=False)
    summary = _summary(all_metrics)
    summary.to_csv(output_dir / "validation_summary.csv", index=False)
    comparisons = pd.DataFrame(
        [
            paired_bootstrap(
                all_metrics,
                ROBUST_ENSEMBLE,
                baseline,
                metric,
                n_boot=4000,
                seed=20260804,
            )
            for baseline in (HENIKOFF, PANTHER_SELECTED_CLUSTERING)
            for metric in ERROR_METRICS
        ]
    )
    comparisons.to_csv(output_dir / "paired_comparisons.csv", index=False)
    protocol = {
        "purpose": "exploratory architecture decision for robust balancing",
        "hypothesis_source": "diagnostic analysis of the disclosed fresh-200",
        "selection_population": "original PANTHER train-600/validation-200 only",
        "disclosed_old_test_200_used": False,
        "disclosed_fresh_test_200_used_for_training_or_selection": False,
        "primary_development_metric": "representation_weighted_rmse",
        "secondary_development_metrics": ["quantile_balanced_mae", "log_neff_error"],
        "z2_noninferiority_gate": z2_gate,
        "z2_gate_definition": "1.05 times the better validation Z2 of Henikoff and frozen PANTHER clustering",
        "selection_score": "repr-RMSE + .25*qbalanced-MAE + .25*log-Neff + 100*max(Z2-gate,0)",
        "variants": list(VARIANTS),
        "selected_variant": selected_variant,
        "selected_epochs": selected_epochs,
        "ensemble_seeds": sorted(set(map(int, seeds))),
        "confirmation_required": "new PANTHER families with sampling_rank > 1258",
    }
    (output_dir / "protocol.json").write_text(
        json.dumps(protocol, indent=2, ensure_ascii=False)
    )
    return {
        "selection": selection_frame,
        "summary": summary,
        "comparisons": comparisons,
        "protocol": protocol,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="PANTHER robust-balancing ablation")
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--embedding-root", type=Path, required=True)
    parser.add_argument("--stage-dir", type=Path, required=True)
    parser.add_argument("--classical-protocol-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--max-epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--seeds", nargs="+", type=int, default=(42, 43, 44, 45, 46))
    parser.add_argument("--reuse", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = run_robust_balancing_experiment(
        dataset_dir=args.dataset_dir,
        embedding_root=args.embedding_root,
        stage_dir=args.stage_dir,
        classical_protocol_path=args.classical_protocol_path,
        output_dir=args.output_dir,
        device_name=args.device,
        max_epochs=args.max_epochs,
        patience=args.patience,
        seeds=tuple(args.seeds),
        reuse=args.reuse,
    )
    print(result["selection"].to_string(index=False))
    print(result["summary"].to_string(index=False))


if __name__ == "__main__":
    main()
