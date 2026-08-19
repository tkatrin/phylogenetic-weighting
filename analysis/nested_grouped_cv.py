from __future__ import annotations

import gc
import json
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import pdist, squareform
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import StandardScaler
from torch import nn

from analysis.deepsets_model import (
    DeepSetsConfig,
    FamilyDeepSets,
    TrainingConfig,
    family_indices,
    family_loss,
    fit_feature_standardizer,
    predict_families,
    set_reproducible_seed,
    train_family_model,
)
from analysis.embedding_feature_study import (
    GEOMETRY_BASE_NAMES,
    FeatureStudyConfig,
    distance_geometry_features,
    fit_evolutionary_distance_probe,
    load_ordered_embeddings,
)
from analysis.phylo_local import (
    METRIC_NAMES,
    aggregate_evaluation,
    json_default,
    paired_bootstrap,
    parse_pandit_families,
)


CV_METHODS = ("nested_pca_density", "nested_full_geometry")


@dataclass(frozen=True)
class NestedCVConfig:
    seed: int = 42
    outer_folds: int = 5
    inner_validation_fraction: float = 0.20
    size_bins: int = 5
    pca_components: int = 64
    cache_version: int = 1
    expected_families: int = 180


def make_nested_family_folds(
    rows: pd.DataFrame,
    config: NestedCVConfig,
) -> pd.DataFrame:
    """Create deterministic family-level outer folds and inner holdouts."""
    family = (
        rows.groupby("FAM", sort=False)
        .agg(ANO=("ANO", "first"), n_rows=("sequence", "size"))
        .reset_index()
    )
    if not np.array_equal(family["ANO"], family["n_rows"]):
        raise AssertionError("ANO must equal the number of sequence rows")
    family["size_bin"] = pd.qcut(
        family["ANO"].rank(method="first"),
        q=config.size_bins,
        labels=False,
    ).astype(int)
    outer = StratifiedKFold(
        n_splits=config.outer_folds,
        shuffle=True,
        random_state=config.seed,
    )
    records = []
    for fold, (outer_train, outer_test) in enumerate(
        outer.split(family, family["size_bin"])
    ):
        outer_train_frame = family.iloc[outer_train]
        inner = StratifiedShuffleSplit(
            n_splits=1,
            test_size=config.inner_validation_fraction,
            random_state=config.seed + fold,
        )
        inner_train_position, inner_validation_position = next(
            inner.split(
                outer_train_frame,
                outer_train_frame["size_bin"],
            )
        )
        roles = {
            family_id: "outer_test"
            for family_id in family.iloc[outer_test]["FAM"]
        }
        roles.update(
            {
                family_id: "inner_train"
                for family_id in outer_train_frame.iloc[
                    inner_train_position
                ]["FAM"]
            }
        )
        roles.update(
            {
                family_id: "inner_validation"
                for family_id in outer_train_frame.iloc[
                    inner_validation_position
                ]["FAM"]
            }
        )
        if set(roles) != set(family["FAM"]):
            raise AssertionError(f"Incomplete roles in fold {fold}")
        for row in family.itertuples(index=False):
            records.append(
                {
                    "outer_fold": fold,
                    "FAM": row.FAM,
                    "ANO": row.ANO,
                    "size_bin": row.size_bin,
                    "role": roles[row.FAM],
                }
            )
    result = pd.DataFrame(records)
    outer_counts = (
        result[result["role"].eq("outer_test")]
        .groupby("FAM")
        .size()
    )
    if not outer_counts.eq(1).all() or len(outer_counts) != len(family):
        raise AssertionError("Every family must be outer test exactly once")
    return result


def pca_density_features_for_fold(
    embeddings: np.ndarray,
    density: np.ndarray,
    fit_mask: np.ndarray,
    components: int,
    seed: int,
) -> np.ndarray:
    """Fit embedding scaling and PCA only on the supplied family rows."""
    scaler = StandardScaler()
    scaled_fit = scaler.fit_transform(embeddings[fit_mask])
    pca = PCA(
        n_components=components,
        svd_solver="randomized",
        random_state=seed,
    )
    pca.fit(scaled_fit)
    projected = np.empty(
        (len(embeddings), components),
        dtype=np.float32,
    )
    for start in range(0, len(embeddings), 4096):
        stop = min(start + 4096, len(embeddings))
        projected[start:stop] = pca.transform(
            scaler.transform(embeddings[start:stop])
        ).astype(np.float32)
    return np.hstack([density, projected]).astype(np.float32)


def _fold_saliency_geometry(
    rows: pd.DataFrame,
    embeddings: np.ndarray,
    fixed_geometry: np.ndarray,
    top_indices: np.ndarray,
    raw_coefficient: np.ndarray,
) -> tuple[np.ndarray, pd.DataFrame]:
    if fixed_geometry.shape != (len(rows), 2 * len(GEOMETRY_BASE_NAMES)):
        raise ValueError("Expected cached cosine and Euclidean geometry")
    saliency = np.empty(
        (len(rows), len(GEOMETRY_BASE_NAMES)),
        dtype=np.float32,
    )
    weights = np.abs(raw_coefficient[top_indices]).astype(np.float32)
    positive = weights[weights > 1e-12]
    weights /= float(positive.mean()) if len(positive) else 1.0
    runtimes = []
    for family_id, group in rows.groupby("FAM", sort=False):
        index = group.index.to_numpy()
        started = time.perf_counter()
        weighted = embeddings[index][:, top_indices] * weights
        distance = squareform(
            pdist(weighted, metric="cityblock")
        ).astype(np.float32)
        saliency[index] = distance_geometry_features(distance)
        runtimes.append(
            {
                "FAM": family_id,
                "ANO": len(index),
                "saliency_geometry_seconds": time.perf_counter() - started,
            }
        )
    return (
        np.hstack([fixed_geometry, saliency]).astype(np.float32),
        pd.DataFrame(runtimes),
    )


def prepare_fold_geometry(
    rows: pd.DataFrame,
    embeddings: np.ndarray,
    fixed_geometry: np.ndarray,
    top_indices: np.ndarray,
    raw_coefficient: np.ndarray,
    cache_path: str | Path,
    config: NestedCVConfig,
) -> tuple[np.ndarray, pd.DataFrame]:
    cache_path = Path(cache_path)
    runtime_path = cache_path.with_name(
        f"{cache_path.stem}_runtime.csv"
    )
    if cache_path.exists() and runtime_path.exists():
        cache = np.load(cache_path)
        if (
            int(cache["version"][0]) == config.cache_version
            and int(cache["n_rows"][0]) == len(rows)
            and np.array_equal(cache["top_indices"], top_indices)
        ):
            return cache["geometry"].astype(np.float32), pd.read_csv(runtime_path)
    geometry, runtime = _fold_saliency_geometry(
        rows,
        embeddings,
        fixed_geometry,
        top_indices,
        raw_coefficient,
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        version=np.asarray([config.cache_version], dtype=np.int64),
        n_rows=np.asarray([len(rows)], dtype=np.int64),
        top_indices=top_indices,
        geometry=geometry,
    )
    runtime.to_csv(runtime_path, index=False)
    return geometry, runtime


def standardize_for_mask(
    features: np.ndarray,
    fit_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean, scale = fit_feature_standardizer(features, fit_mask)
    standardized = ((features - mean) / scale).astype(np.float32)
    return standardized, mean, scale


def train_fixed_epoch_model(
    rows: pd.DataFrame,
    standardized_features: np.ndarray,
    model_config: DeepSetsConfig,
    training_config: TrainingConfig,
    epochs: int,
    device: torch.device,
    method_name: str,
) -> dict:
    """Refit on all outer-training families for an inner-selected epoch count."""
    if epochs < 1:
        raise ValueError("epochs must be positive")
    set_reproducible_seed(training_config.seed)
    model = FamilyDeepSets(model_config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=training_config.learning_rate,
        weight_decay=training_config.weight_decay,
    )
    train_groups = family_indices(rows, "train")
    rng = np.random.default_rng(training_config.seed)
    history = []
    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        order = list(train_groups)
        rng.shuffle(order)
        component_totals: dict[str, list[float]] = {}
        pending_losses = []
        optimizer.zero_grad(set_to_none=True)
        for position, family_id in enumerate(order, start=1):
            index = train_groups[family_id]
            features = torch.from_numpy(
                standardized_features[index]
            ).to(device=device, dtype=torch.float32)
            target = torch.from_numpy(
                rows.loc[index, "phylo_weight"].to_numpy(dtype=np.float32)
            ).to(device)
            output = model(features)
            loss, components = family_loss(
                output,
                target,
                training_config,
            )
            pending_losses.append(loss)
            for name, value in components.items():
                component_totals.setdefault(name, []).append(value)
            if (
                len(pending_losses) == training_config.family_batch_size
                or position == len(order)
            ):
                torch.stack(pending_losses).mean().backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                pending_losses = []
        record = {"epoch": epoch}
        for name, values in component_totals.items():
            record[f"train_{name}"] = float(np.mean(values))
        history.append(record)
    elapsed = time.perf_counter() - started
    print(f"{method_name}: refit {epochs} epochs in {elapsed:.1f}s")
    return {
        "model": model,
        "history": pd.DataFrame(history),
        "training_seconds": elapsed,
    }


def _inner_rows(
    rows: pd.DataFrame,
    assignments: pd.DataFrame,
    fold: int,
) -> pd.DataFrame:
    role = assignments[
        assignments["outer_fold"].eq(fold)
    ].set_index("FAM")["role"]
    result = rows.copy()
    result["split"] = result["FAM"].map(
        {
            family_id: (
                "train"
                if family_role == "inner_train"
                else "validation"
                if family_role == "inner_validation"
                else "outer_test"
            )
            for family_id, family_role in role.items()
        }
    )
    return result


def _outer_rows(
    rows: pd.DataFrame,
    assignments: pd.DataFrame,
    fold: int,
) -> pd.DataFrame:
    outer_test = set(
        assignments[
            assignments["outer_fold"].eq(fold)
            & assignments["role"].eq("outer_test")
        ]["FAM"]
    )
    result = rows.copy()
    result["split"] = np.where(
        result["FAM"].isin(outer_test),
        "outer_test",
        "train",
    )
    return result


def _save_outer_checkpoint(
    path: Path,
    result: dict,
    model_config: DeepSetsConfig,
    training_config: TrainingConfig,
    mean: np.ndarray,
    scale: np.ndarray,
    selected_epochs: int,
    method_name: str,
    fold: int,
) -> None:
    torch.save(
        {
            "state_dict": result["model"].cpu().state_dict(),
            "model_config": asdict(model_config),
            "training_config": asdict(training_config),
            "feature_mean": mean,
            "feature_scale": scale,
            "best_epoch": selected_epochs,
            "feature_variant": method_name,
            "outer_fold": fold,
            "nested_cv_checkpoint": True,
        },
        path,
    )


def save_nested_cv_plot(
    evaluation: pd.DataFrame,
    fold_summary: pd.DataFrame,
    selected_epochs: pd.DataFrame,
    output_dir: Path,
) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(17, 5))
    for method_name, part in fold_summary.groupby("method_name"):
        axes[0].plot(
            part["outer_fold"],
            part["spearman_mean"],
            marker="o",
            label=method_name,
        )
    axes[0].set_xlabel("Outer fold")
    axes[0].set_ylabel("Macro mean Spearman")
    axes[0].set_title("Strict outer-fold quality")
    axes[0].set_xticks(sorted(fold_summary["outer_fold"].unique()))
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    wide = evaluation.pivot(
        index="FAM",
        columns="method_name",
        values="spearman",
    )
    difference = (
        wide["nested_full_geometry"] - wide["nested_pca_density"]
    ).dropna()
    axes[1].hist(difference, bins=24, alpha=0.85)
    axes[1].axvline(0, color="black", linewidth=1)
    axes[1].axvline(difference.mean(), color="tab:red", linewidth=1.5)
    axes[1].set_xlabel("Full geometry minus PCA-density")
    axes[1].set_ylabel("Families")
    axes[1].set_title("Paired outer-test differences")
    axes[1].grid(alpha=0.25)

    pivot = selected_epochs.pivot(
        index="outer_fold",
        columns="method_name",
        values="selected_epochs",
    )
    pivot.plot(kind="bar", ax=axes[2])
    axes[2].set_xlabel("Outer fold")
    axes[2].set_ylabel("Inner-selected epochs")
    axes[2].set_title("Nested early stopping")
    axes[2].legend()
    axes[2].grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_dir / "nested_grouped_cv.png", dpi=180)
    plt.close(figure)


def run_nested_grouped_cv(
    all_rows: pd.DataFrame,
    all_density: np.ndarray,
    embedding_dir: str | Path,
    pandit_path: str | Path,
    geometry_cache_path: str | Path,
    output_dir: str | Path,
    cv_config: NestedCVConfig | None = None,
    feature_config: FeatureStudyConfig | None = None,
    training_config: TrainingConfig | None = None,
    device_name: str = "cpu",
    reuse_artifacts: bool = True,
) -> dict:
    """Nested grouped CV on original train families only."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cv_config = cv_config or NestedCVConfig()
    feature_config = feature_config or FeatureStudyConfig()
    training_config = training_config or TrainingConfig()
    if len(all_rows) != len(all_density):
        raise ValueError("Rows and density features must align")
    if all_rows["split"].eq("test").any():
        raise AssertionError("Input must not contain test rows")

    original_train_mask = all_rows["split"].eq("train").to_numpy()
    rows = all_rows.loc[original_train_mask].reset_index(drop=True)
    density = np.asarray(all_density[original_train_mask], dtype=np.float32)
    if rows["FAM"].nunique() != cv_config.expected_families:
        raise AssertionError(
            "Unexpected nested-CV population: "
            f"expected {cv_config.expected_families} families, "
            f"got {rows['FAM'].nunique()}"
        )
    print("Loading original-train embeddings")
    embeddings = load_ordered_embeddings(rows, embedding_dir)
    geometry_cache = np.load(geometry_cache_path)
    fixed_geometry = geometry_cache["geometry"][
        original_train_mask,
        : 2 * len(GEOMETRY_BASE_NAMES),
    ].astype(np.float32)
    families = parse_pandit_families(pandit_path, rows["FAM"].unique())
    assignments = make_nested_family_folds(rows, cv_config)
    assignments.to_csv(output_dir / "nested_cv_family_folds.csv", index=False)

    all_predictions = []
    all_evaluations = []
    all_histories = []
    all_selected_epochs = []
    all_geometry_runtime = []
    device = torch.device(device_name)

    for fold in range(cv_config.outer_folds):
        print(f"\n========== Outer fold {fold + 1}/{cv_config.outer_folds} ==========")
        fold_dir = output_dir / f"fold_{fold}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        inner_rows = _inner_rows(rows, assignments, fold)
        inner_train_mask = inner_rows["split"].eq("train").to_numpy()
        probe_development_mask = inner_rows["split"].isin(
            ["train", "validation"]
        ).to_numpy()
        fold_feature_config = replace(
            feature_config,
            seed=feature_config.seed + fold,
        )
        fold_training_config = replace(
            training_config,
            seed=training_config.seed + fold,
        )

        print("Inner stage: train-only probe and fold-specific features")
        inner_probe = fit_evolutionary_distance_probe(
            inner_rows.loc[probe_development_mask].reset_index(drop=True),
            embeddings[probe_development_mask],
            pandit_path,
            fold_dir / "inner_probe",
            fold_feature_config,
            families=families,
        )
        inner_geometry, inner_runtime = prepare_fold_geometry(
            rows,
            embeddings,
            fixed_geometry,
            inner_probe["top_indices"],
            inner_probe["raw_coefficient"],
            fold_dir / "inner_geometry.npz",
            cv_config,
        )
        inner_runtime["outer_fold"] = fold
        inner_runtime["stage"] = "inner"
        all_geometry_runtime.append(inner_runtime)
        inner_feature_sets = {
            "nested_pca_density": pca_density_features_for_fold(
                embeddings,
                density,
                inner_train_mask,
                cv_config.pca_components,
                cv_config.seed + fold,
            ),
            "nested_full_geometry": np.hstack(
                [embeddings, inner_geometry]
            ).astype(np.float32),
        }
        selected_epochs = {}
        for method_name, features in inner_feature_sets.items():
            standardized, _, _ = standardize_for_mask(
                features,
                inner_train_mask,
            )
            model_config = DeepSetsConfig(
                input_dim=features.shape[1],
                contextual=False,
            )
            inner_result = train_family_model(
                inner_rows,
                standardized,
                model_config,
                fold_training_config,
                device,
                f"{method_name}__inner_fold_{fold}",
            )
            selected_epochs[method_name] = int(inner_result["best_epoch"])
            all_selected_epochs.append(
                {
                    "outer_fold": fold,
                    "method_name": method_name,
                    "selected_epochs": int(inner_result["best_epoch"]),
                    "inner_validation_spearman": float(
                        inner_result["best_validation_spearman"]
                    ),
                }
            )
            inner_history = inner_result["history"].copy()
            inner_history["outer_fold"] = fold
            inner_history["method_name"] = method_name
            inner_history["stage"] = "inner"
            all_histories.append(inner_history)
            del standardized, inner_result
            gc.collect()
        del inner_feature_sets, inner_geometry
        gc.collect()

        print("Outer stage: refit every learned transform on all outer-train families")
        outer_rows = _outer_rows(rows, assignments, fold)
        outer_train_mask = outer_rows["split"].eq("train").to_numpy()
        outer_probe_rows = outer_rows.loc[outer_train_mask].copy()
        outer_probe_rows["split"] = "train"
        outer_probe = fit_evolutionary_distance_probe(
            outer_probe_rows.reset_index(drop=True),
            embeddings[outer_train_mask],
            pandit_path,
            fold_dir / "outer_probe",
            fold_feature_config,
            families=families,
        )
        outer_geometry, outer_runtime = prepare_fold_geometry(
            rows,
            embeddings,
            fixed_geometry,
            outer_probe["top_indices"],
            outer_probe["raw_coefficient"],
            fold_dir / "outer_geometry.npz",
            cv_config,
        )
        outer_runtime["outer_fold"] = fold
        outer_runtime["stage"] = "outer"
        all_geometry_runtime.append(outer_runtime)
        outer_feature_sets = {
            "nested_pca_density": pca_density_features_for_fold(
                embeddings,
                density,
                outer_train_mask,
                cv_config.pca_components,
                cv_config.seed + 100 + fold,
            ),
            "nested_full_geometry": np.hstack(
                [embeddings, outer_geometry]
            ).astype(np.float32),
        }
        for method_name, features in outer_feature_sets.items():
            standardized, mean, scale = standardize_for_mask(
                features,
                outer_train_mask,
            )
            model_config = DeepSetsConfig(
                input_dim=features.shape[1],
                contextual=False,
            )
            result = train_fixed_epoch_model(
                outer_rows,
                standardized,
                model_config,
                fold_training_config,
                selected_epochs[method_name],
                device,
                f"{method_name}__outer_fold_{fold}",
            )
            predictions, evaluation = predict_families(
                result["model"],
                standardized,
                outer_rows,
                "outer_test",
                device,
                method_name,
            )
            predictions["outer_fold"] = fold
            evaluation["outer_fold"] = fold
            evaluation["selected_epochs"] = selected_epochs[method_name]
            all_predictions.append(predictions)
            all_evaluations.append(evaluation)
            history = result["history"].copy()
            history["outer_fold"] = fold
            history["method_name"] = method_name
            history["stage"] = "outer_refit"
            all_histories.append(history)
            _save_outer_checkpoint(
                fold_dir / f"{method_name}.pt",
                result,
                model_config,
                fold_training_config,
                mean,
                scale,
                selected_epochs[method_name],
                method_name,
                fold,
            )
            del standardized, result
            gc.collect()
        del outer_feature_sets, outer_geometry
        gc.collect()

    predictions = pd.concat(all_predictions, ignore_index=True)
    evaluation = pd.concat(all_evaluations, ignore_index=True)
    history = pd.concat(all_histories, ignore_index=True, sort=False)
    selected_epoch_frame = pd.DataFrame(all_selected_epochs)
    geometry_runtime = pd.concat(all_geometry_runtime, ignore_index=True)
    if evaluation.groupby(["method_name", "FAM"]).size().ne(1).any():
        raise AssertionError("Every method must evaluate every family exactly once")
    overall_summary = aggregate_evaluation(evaluation)
    fold_rows = []
    for (method_name, fold), part in evaluation.groupby(
        ["method_name", "outer_fold"]
    ):
        record = {
            "method_name": method_name,
            "outer_fold": fold,
            "n_families": part["FAM"].nunique(),
        }
        for metric in METRIC_NAMES:
            record[f"{metric}_mean"] = part[metric].mean()
        fold_rows.append(record)
    fold_summary = pd.DataFrame(fold_rows)
    comparisons = {
        metric: paired_bootstrap(
            evaluation,
            "nested_full_geometry",
            "nested_pca_density",
            metric=metric,
        )
        for metric in METRIC_NAMES
    }
    comparison = comparisons["spearman"]
    interpretation = {
        "population": (
            f"{cv_config.expected_families} selected original-train "
            "families only"
        ),
        "outer_folds": cv_config.outer_folds,
        "inner_role": "select epoch count only",
        "learned_again_per_outer_fold": [
            "embedding scaler",
            "PCA",
            "evolutionary-distance ElasticNet probe",
            "saliency coordinates",
            "feature standardizer",
            "MLP weights",
        ],
        "comparison": comparison,
        "comparisons_by_metric": comparisons,
        "test_was_used": False,
        "old_validation_was_used": False,
        "warning": (
            "This is a post-development robustness audit, not an external "
            "confirmation set; the feature family was designed before this CV."
        ),
    }
    predictions.to_csv(
        output_dir / "nested_cv_outer_predictions.csv.gz",
        index=False,
        compression="gzip",
    )
    evaluation.to_csv(
        output_dir / "nested_cv_outer_per_family.csv",
        index=False,
    )
    overall_summary.to_csv(
        output_dir / "nested_cv_overall_summary.csv",
        index=False,
    )
    fold_summary.to_csv(
        output_dir / "nested_cv_fold_summary.csv",
        index=False,
    )
    selected_epoch_frame.to_csv(
        output_dir / "nested_cv_selected_epochs.csv",
        index=False,
    )
    history.to_csv(
        output_dir / "nested_cv_training_history.csv",
        index=False,
    )
    geometry_runtime.to_csv(
        output_dir / "nested_cv_geometry_runtime.csv",
        index=False,
    )
    (
        output_dir / "nested_cv_interpretation.json"
    ).write_text(json.dumps(interpretation, indent=2, default=json_default))
    save_nested_cv_plot(
        evaluation,
        fold_summary,
        selected_epoch_frame,
        output_dir,
    )
    return {
        "predictions": predictions,
        "evaluation": evaluation,
        "overall_summary": overall_summary,
        "fold_summary": fold_summary,
        "selected_epochs": selected_epoch_frame,
        "history": history,
        "geometry_runtime": geometry_runtime,
        "assignments": assignments,
        "interpretation": interpretation,
    }
