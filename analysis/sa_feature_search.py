from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from analysis.distillation import StudentPCAControl, latent_geometry_features
from analysis.embedding_feature_study import GEOMETRY_BASE_NAMES


FEATURE_METHOD_PREFIX = "sa_feature__"
FEATURE_SELECTED_METHOD = "sa_inner_selected_feature"
JOINT_SELECTED_METHOD = "sa_inner_selected_feature_architecture"
PCA_COMPONENTS = (32, 64, 128, 256)

BASE_FEATURE_VARIANTS = (
    "full_embedding",
    "centered_embedding",
    "full_embedding_density",
    "centered_embedding_density",
    "geometry_only",
    "saliency_geometry",
    "full_cosine_geometry",
    "full_euclidean_geometry",
    "full_saliency_l1_geometry",
    "full_geometry",
    "centered_geometry",
    "full_centered_density",
    "full_centered_geometry",
)
PCA_FEATURE_VARIANTS = tuple(
    f"centered_pca_{components}_augmented"
    for components in PCA_COMPONENTS
) + ("centered_pca_128_geometry_only",)
FEATURE_VARIANTS = BASE_FEATURE_VARIANTS + PCA_FEATURE_VARIANTS


@dataclass(frozen=True)
class FeatureSearchConfig:
    seed: int = 42
    pca_components: tuple[int, ...] = PCA_COMPONENTS
    expected_families: int = 80


def feature_method_name(variant: str) -> str:
    if variant not in FEATURE_VARIANTS:
        raise KeyError(f"Unknown SaAMPLIFY feature variant: {variant}")
    return f"{FEATURE_METHOD_PREFIX}{variant}"


def pca_components_for_variant(variant: str) -> int | None:
    if variant == "centered_pca_128_geometry_only":
        return 128
    prefix = "centered_pca_"
    suffix = "_augmented"
    if variant.startswith(prefix) and variant.endswith(suffix):
        return int(variant[len(prefix) : -len(suffix)])
    return None


def validate_feature_inputs(
    embeddings: np.ndarray,
    centered: np.ndarray,
    density: np.ndarray,
    native_geometry: np.ndarray,
    top_indices: np.ndarray,
) -> None:
    n_rows = len(embeddings)
    if embeddings.ndim != 2 or centered.shape != embeddings.shape:
        raise ValueError("Embeddings and centered embeddings must align")
    if density.shape != (n_rows, 16):
        raise ValueError("Expected 16 legacy density features")
    if native_geometry.shape != (
        n_rows,
        3 * len(GEOMETRY_BASE_NAMES),
    ):
        raise ValueError("Expected cosine, Euclidean, and saliency geometry")
    top_indices = np.asarray(top_indices)
    if top_indices.ndim != 1 or len(top_indices) < 1:
        raise ValueError("At least one fold-local saliency coordinate is required")
    if top_indices.min() < 0 or top_indices.max() >= embeddings.shape[1]:
        raise ValueError("Saliency coordinates exceed the embedding dimension")


def prepare_pca_representations(
    rows: pd.DataFrame,
    projector: StudentPCAControl,
    centered: np.ndarray,
    components: tuple[int, ...] = PCA_COMPONENTS,
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray], pd.DataFrame]:
    if max(components) > projector.output_dim:
        raise ValueError("Projector does not contain every requested component")
    full_latent = projector.transform(centered)
    latents: dict[int, np.ndarray] = {}
    geometries: dict[int, np.ndarray] = {}
    runtimes = []
    for component_count in components:
        latent = full_latent[:, :component_count].astype(
            np.float32,
            copy=True,
        )
        geometry, runtime = latent_geometry_features(rows, latent)
        latents[component_count] = latent
        geometries[component_count] = geometry
        runtime = runtime.copy()
        runtime["pca_components"] = component_count
        runtimes.append(runtime)
    return latents, geometries, pd.concat(runtimes, ignore_index=True)


def build_sa_feature_variant(
    variant: str,
    embeddings: np.ndarray,
    centered: np.ndarray,
    density: np.ndarray,
    native_geometry: np.ndarray,
    top_indices: np.ndarray,
    pca_latents: dict[int, np.ndarray] | None = None,
    pca_geometries: dict[int, np.ndarray] | None = None,
) -> np.ndarray:
    validate_feature_inputs(
        embeddings,
        centered,
        density,
        native_geometry,
        top_indices,
    )
    base_count = len(GEOMETRY_BASE_NAMES)
    if variant == "full_embedding":
        parts = [embeddings]
    elif variant == "centered_embedding":
        parts = [centered]
    elif variant == "full_embedding_density":
        parts = [embeddings, density]
    elif variant == "centered_embedding_density":
        parts = [centered, density]
    elif variant == "geometry_only":
        parts = [native_geometry]
    elif variant == "saliency_geometry":
        parts = [
            embeddings[:, top_indices],
            centered[:, top_indices],
            native_geometry,
        ]
    elif variant == "full_cosine_geometry":
        parts = [embeddings, native_geometry[:, :base_count]]
    elif variant == "full_euclidean_geometry":
        parts = [
            embeddings,
            native_geometry[:, base_count : 2 * base_count],
        ]
    elif variant == "full_saliency_l1_geometry":
        parts = [embeddings, native_geometry[:, 2 * base_count :]]
    elif variant == "full_geometry":
        parts = [embeddings, native_geometry]
    elif variant == "centered_geometry":
        parts = [centered, native_geometry]
    elif variant == "full_centered_density":
        parts = [embeddings, centered, density]
    elif variant == "full_centered_geometry":
        parts = [embeddings, centered, native_geometry]
    else:
        component_count = pca_components_for_variant(variant)
        if component_count is None:
            raise KeyError(f"Unknown SaAMPLIFY feature variant: {variant}")
        if pca_latents is None or pca_geometries is None:
            raise ValueError("PCA variants require fold-local PCA representations")
        if (
            component_count not in pca_latents
            or component_count not in pca_geometries
        ):
            raise KeyError(
                f"Missing PCA representation with {component_count} components"
            )
        latent = pca_latents[component_count]
        latent_geometry = pca_geometries[component_count]
        if variant.endswith("_geometry_only"):
            parts = [latent, latent_geometry]
        else:
            parts = [
                embeddings,
                native_geometry,
                latent,
                latent_geometry,
            ]
    result = np.hstack(parts).astype(np.float32, copy=False)
    if not np.isfinite(result).all():
        raise ValueError(f"Non-finite values in feature variant {variant}")
    return result


def select_inner_candidate(
    candidates: pd.DataFrame,
    score_column: str = "inner_validation_spearman",
) -> pd.Series:
    required = {"outer_fold", score_column}
    missing = required - set(candidates)
    if missing:
        raise ValueError(f"Candidate table is missing: {sorted(missing)}")
    if candidates["outer_fold"].nunique() != 1:
        raise ValueError("Select candidates for one outer fold at a time")
    valid = candidates[np.isfinite(candidates[score_column])].copy()
    if valid.empty:
        raise ValueError("No finite inner-validation score")
    tie_columns = [
        column
        for column in ("feature_variant", "architecture_kind", "method_name")
        if column in valid
    ]
    return valid.sort_values(
        [score_column, *tie_columns],
        ascending=[False, *([True] * len(tie_columns))],
        kind="mergesort",
    ).iloc[0]


def copy_selected_outer_rows(
    frame: pd.DataFrame,
    selections: pd.DataFrame,
    selected_method_name: str,
) -> pd.DataFrame:
    required = {"outer_fold", "method_name"}
    if required - set(frame) or {
        "outer_fold",
        "selected_source_method",
    } - set(selections):
        raise ValueError("Selection and result tables are incomplete")
    parts = []
    for selection in selections.itertuples(index=False):
        part = frame[
            frame["outer_fold"].eq(selection.outer_fold)
            & frame["method_name"].eq(selection.selected_source_method)
        ].copy()
        if part.empty:
            raise KeyError(
                f"Missing selected result for fold {selection.outer_fold}"
            )
        part["source_method_name"] = part["method_name"]
        part["method_name"] = selected_method_name
        parts.append(part)
    return pd.concat(parts, ignore_index=True)
