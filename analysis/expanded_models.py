from __future__ import annotations

import json
import time
from collections.abc import Callable
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
)
from sklearn.kernel_approximation import RBFSampler
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, SplineTransformer, StandardScaler

from analysis.phylo_local import (
    METRIC_NAMES,
    _fit_with_sample_weight,
    evaluate_prediction_frame,
    family_balanced_sample_weight,
    json_default,
    normalize_prediction_by_family,
    paired_bootstrap,
)


def expanded_model_registry(
    seed: int = 42,
) -> dict[str, tuple[str, str, Callable[[], object]]]:
    """Models chosen to test distinct forms of nonlinearity."""
    return {
        "spline_ridge": (
            "density",
            "smooth_additive",
            lambda: make_pipeline(
                SplineTransformer(
                    n_knots=6,
                    degree=3,
                    knots="quantile",
                    include_bias=False,
                ),
                StandardScaler(),
                Ridge(alpha=100.0),
            ),
        ),
        "polynomial2_ridge": (
            "density",
            "pairwise_interactions",
            lambda: make_pipeline(
                StandardScaler(),
                PolynomialFeatures(degree=2, include_bias=False),
                Ridge(alpha=100.0),
            ),
        ),
        "rbf_ridge_g005": (
            "pca_density",
            "smooth_kernel",
            lambda: make_pipeline(
                StandardScaler(),
                RBFSampler(
                    gamma=0.005,
                    n_components=384,
                    random_state=seed,
                ),
                Ridge(alpha=10.0),
            ),
        ),
        "rbf_ridge_g020": (
            "pca_density",
            "smooth_kernel",
            lambda: make_pipeline(
                StandardScaler(),
                RBFSampler(
                    gamma=0.020,
                    n_components=384,
                    random_state=seed,
                ),
                Ridge(alpha=10.0),
            ),
        ),
        "hist_gb_63_leaves": (
            "pca_density",
            "boosted_trees",
            lambda: HistGradientBoostingRegressor(
                learning_rate=0.04,
                max_iter=350,
                max_leaf_nodes=63,
                min_samples_leaf=20,
                l2_regularization=2.0,
                random_state=seed,
            ),
        ),
        "hist_gb_leaf50": (
            "pca_density",
            "boosted_trees",
            lambda: HistGradientBoostingRegressor(
                learning_rate=0.04,
                max_iter=350,
                max_leaf_nodes=31,
                min_samples_leaf=50,
                l2_regularization=5.0,
                random_state=seed,
            ),
        ),
        "gradient_boosting_depth2": (
            "pca_density",
            "boosted_trees",
            lambda: GradientBoostingRegressor(
                loss="huber",
                n_estimators=250,
                learning_rate=0.04,
                max_depth=2,
                min_samples_leaf=20,
                subsample=0.8,
                max_features=0.8,
                random_state=seed,
            ),
        ),
        "gradient_boosting_depth3": (
            "pca_density",
            "boosted_trees",
            lambda: GradientBoostingRegressor(
                loss="huber",
                n_estimators=250,
                learning_rate=0.04,
                max_depth=3,
                min_samples_leaf=20,
                subsample=0.8,
                max_features=0.8,
                random_state=seed,
            ),
        ),
        "extra_trees_leaf2": (
            "pca_density",
            "bagged_trees",
            lambda: ExtraTreesRegressor(
                n_estimators=240,
                min_samples_leaf=2,
                max_features=0.8,
                n_jobs=-1,
                random_state=seed,
            ),
        ),
        "extra_trees_leaf10": (
            "pca_density",
            "bagged_trees",
            lambda: ExtraTreesRegressor(
                n_estimators=240,
                min_samples_leaf=10,
                max_features=0.8,
                n_jobs=-1,
                random_state=seed,
            ),
        ),
    }


def run_expanded_model_sweep(
    rows: pd.DataFrame,
    feature_sets: dict[str, np.ndarray],
    existing_evaluation: pd.DataFrame,
    existing_summary: pd.DataFrame,
    output_dir: str | Path,
    seed: int = 42,
) -> dict[str, pd.DataFrame | dict]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    train_mask = rows["split"].eq("train").to_numpy()
    validation_mask = rows["split"].eq("validation").to_numpy()
    if rows.loc[train_mask, "FAM"].nunique() != 180:
        raise AssertionError("Expanded sweep requires 180 train families")
    if rows.loc[validation_mask, "FAM"].nunique() != 60:
        raise AssertionError("Expanded sweep requires 60 validation families")
    if rows["split"].eq("test").any():
        raise AssertionError("Test rows must not enter expanded model sweep")

    y_train = np.log(
        np.clip(
            rows.loc[train_mask, "phylo_weight"].to_numpy(dtype=float),
            1e-8,
            None,
        )
    )
    sample_weight = family_balanced_sample_weight(rows.loc[train_mask])
    validation_rows = rows.loc[validation_mask].reset_index(drop=True)
    summaries = []
    evaluation_parts = []
    prediction_parts = []
    for model_name, (feature_set, hypothesis, factory) in (
        expanded_model_registry(seed).items()
    ):
        started = time.perf_counter()
        model = _fit_with_sample_weight(
            factory(),
            feature_sets[feature_set][train_mask],
            y_train,
            sample_weight,
        )
        raw = np.exp(
            np.clip(
                model.predict(feature_sets[feature_set][validation_mask]),
                -20,
                20,
            )
        )
        prediction = normalize_prediction_by_family(validation_rows, raw)
        method_name = f"{model_name}__{feature_set}"
        evaluation = evaluate_prediction_frame(
            validation_rows,
            prediction,
            method_name,
        )
        evaluation["model_name"] = model_name
        evaluation["feature_set"] = feature_set
        evaluation["hypothesis"] = hypothesis
        evaluation_parts.append(evaluation)

        prediction_part = validation_rows[
            ["FAM", "ANO", "sequence", "phylo_weight"]
        ].copy()
        prediction_part["prediction_weight"] = prediction
        prediction_part["method_name"] = method_name
        prediction_parts.append(prediction_part)

        row = {
            "method_name": method_name,
            "model_name": model_name,
            "feature_set": feature_set,
            "hypothesis": hypothesis,
            "n_families": evaluation["FAM"].nunique(),
            "fit_seconds": time.perf_counter() - started,
        }
        for metric in METRIC_NAMES:
            row[f"{metric}_mean"] = evaluation[metric].mean()
            row[f"{metric}_median"] = evaluation[metric].median()
        summaries.append(row)
        print(
            f"{method_name}: Spearman={row['spearman_mean']:.4f}, "
            f"MAE={row['mae_mean']:.4f}, {row['fit_seconds']:.1f}s"
        )

    summary = pd.DataFrame(summaries).sort_values(
        ["spearman_mean", "mae_mean"],
        ascending=[False, True],
    ).reset_index(drop=True)
    evaluation = pd.concat(evaluation_parts, ignore_index=True)
    predictions = pd.concat(prediction_parts, ignore_index=True)

    best_new = summary.iloc[0]
    baseline_name = "extra_trees__pca_density"
    combined_evaluation = pd.concat(
        [
            existing_evaluation[
                existing_evaluation["method_name"].eq(baseline_name)
            ],
            evaluation,
        ],
        ignore_index=True,
        sort=False,
    )
    comparison = paired_bootstrap(
        combined_evaluation,
        best_new["method_name"],
        baseline_name,
        n_boot=4000,
        seed=seed,
    )

    old = existing_summary.copy()
    old["source"] = "initial_sweep"
    expanded = summary.copy()
    expanded["source"] = "expanded_sweep"
    combined_summary = pd.concat([old, expanded], ignore_index=True, sort=False)
    combined_summary = combined_summary.sort_values(
        ["spearman_mean", "mae_mean"],
        ascending=[False, True],
    ).reset_index(drop=True)

    summary.to_csv(
        output_dir / "expanded_model_validation_summary.csv",
        index=False,
    )
    evaluation.to_csv(
        output_dir / "expanded_model_validation_per_family.csv",
        index=False,
    )
    predictions.to_csv(
        output_dir / "expanded_model_validation_predictions.csv.gz",
        index=False,
        compression="gzip",
    )
    combined_summary.to_csv(
        output_dir / "all_model_validation_summary.csv",
        index=False,
    )
    interpretation = {
        "best_new": best_new.to_dict(),
        "best_initial": existing_summary.iloc[0].to_dict(),
        "best_new_minus_initial_extra_trees": comparison,
        "test_was_used": False,
        "selection_warning": (
            "Exploratory comparison: all candidates were inspected on the "
            "same validation families, so post-selection uncertainty is optimistic."
        ),
    }
    (output_dir / "expanded_model_interpretation.json").write_text(
        json.dumps(interpretation, indent=2, default=json_default)
    )
    save_expanded_model_plot(combined_summary, output_dir)
    return {
        "summary": summary,
        "evaluation": evaluation,
        "predictions": predictions,
        "combined_summary": combined_summary,
        "interpretation": interpretation,
    }


def save_expanded_model_plot(
    combined_summary: pd.DataFrame,
    output_dir: Path,
) -> None:
    plot = combined_summary.head(18).sort_values("spearman_mean")
    colors = np.where(
        plot["source"].eq("expanded_sweep"),
        "#d95f02",
        "#1b9e77",
    )
    figure, axis = plt.subplots(figsize=(11, 8))
    axis.barh(plot["method_name"], plot["spearman_mean"], color=colors)
    axis.set_xlabel("Validation macro mean Spearman")
    axis.set_title("Expanded nonlinear model comparison (test untouched)")
    axis.grid(axis="x", alpha=0.25)
    figure.tight_layout()
    figure.savefig(
        output_dir / "expanded_model_validation.png",
        dpi=180,
    )
    plt.close(figure)
