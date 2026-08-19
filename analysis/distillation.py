from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from analysis.embedding_feature_study import (
    GEOMETRY_BASE_NAMES,
    distance_geometry_features,
)


DISTILLED_METHOD = "sa_amplify_120m_esmc_distilled_geometry"
PCA_CONTROL_METHOD = "sa_amplify_120m_student_pca_control"


@dataclass(frozen=True)
class DistillationConfig:
    seed: int = 42
    component_candidates: tuple[int, ...] = (64, 128)
    ridge_alpha_candidates: tuple[float, ...] = (
        100.0,
        1_000.0,
        10_000.0,
        100_000.0,
    )
    fidelity_pairs_per_family: int = 8_192


@dataclass(frozen=True)
class LinearDistillationAdapter:
    student_mean: np.ndarray
    student_scale: np.ndarray
    teacher_mean: np.ndarray
    teacher_scale: np.ndarray
    pca_mean: np.ndarray
    pca_components: np.ndarray
    ridge_coefficient: np.ndarray
    ridge_intercept: np.ndarray
    ridge_alpha: float
    teacher_explained_variance: float

    @property
    def output_dim(self) -> int:
        return int(self.ridge_coefficient.shape[0])

    def transform(self, centered_student: np.ndarray) -> np.ndarray:
        standardized = (
            np.asarray(centered_student, dtype=np.float32)
            - self.student_mean
        ) / self.student_scale
        return (
            standardized @ self.ridge_coefficient.T
            + self.ridge_intercept
        ).astype(np.float32)

    def transform_teacher(self, centered_teacher: np.ndarray) -> np.ndarray:
        standardized = (
            np.asarray(centered_teacher, dtype=np.float32)
            - self.teacher_mean
        ) / self.teacher_scale
        return (
            (standardized - self.pca_mean) @ self.pca_components.T
        ).astype(np.float32)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            student_mean=self.student_mean,
            student_scale=self.student_scale,
            teacher_mean=self.teacher_mean,
            teacher_scale=self.teacher_scale,
            pca_mean=self.pca_mean,
            pca_components=self.pca_components,
            ridge_coefficient=self.ridge_coefficient,
            ridge_intercept=self.ridge_intercept,
            ridge_alpha=np.asarray([self.ridge_alpha], dtype=np.float64),
            teacher_explained_variance=np.asarray(
                [self.teacher_explained_variance],
                dtype=np.float64,
            ),
        )

    @classmethod
    def load(cls, path: str | Path) -> LinearDistillationAdapter:
        state = np.load(Path(path))
        return cls(
            student_mean=state["student_mean"].astype(np.float32),
            student_scale=state["student_scale"].astype(np.float32),
            teacher_mean=state["teacher_mean"].astype(np.float32),
            teacher_scale=state["teacher_scale"].astype(np.float32),
            pca_mean=state["pca_mean"].astype(np.float32),
            pca_components=state["pca_components"].astype(np.float32),
            ridge_coefficient=state["ridge_coefficient"].astype(np.float32),
            ridge_intercept=state["ridge_intercept"].astype(np.float32),
            ridge_alpha=float(state["ridge_alpha"][0]),
            teacher_explained_variance=float(
                state["teacher_explained_variance"][0]
            ),
        )


@dataclass(frozen=True)
class StudentPCAControl:
    mean: np.ndarray
    scale: np.ndarray
    pca_mean: np.ndarray
    pca_components: np.ndarray
    explained_variance: float

    @property
    def output_dim(self) -> int:
        return int(self.pca_components.shape[0])

    def transform(self, centered_student: np.ndarray) -> np.ndarray:
        standardized = (
            np.asarray(centered_student, dtype=np.float32) - self.mean
        ) / self.scale
        return (
            (standardized - self.pca_mean) @ self.pca_components.T
        ).astype(np.float32)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            mean=self.mean,
            scale=self.scale,
            pca_mean=self.pca_mean,
            pca_components=self.pca_components,
            explained_variance=np.asarray(
                [self.explained_variance],
                dtype=np.float64,
            ),
        )

    @classmethod
    def load(cls, path: str | Path) -> StudentPCAControl:
        state = np.load(Path(path))
        return cls(
            mean=state["mean"].astype(np.float32),
            scale=state["scale"].astype(np.float32),
            pca_mean=state["pca_mean"].astype(np.float32),
            pca_components=state["pca_components"].astype(np.float32),
            explained_variance=float(state["explained_variance"][0]),
        )


def _validate_fit_mask(mask: np.ndarray, n_rows: int) -> np.ndarray:
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != (n_rows,):
        raise ValueError("fit mask must have one value per row")
    if mask.sum() < 2:
        raise ValueError("fit mask must contain at least two rows")
    return mask


def center_embeddings_within_families(
    rows: pd.DataFrame,
    embeddings: np.ndarray,
) -> np.ndarray:
    embeddings = np.asarray(embeddings, dtype=np.float32)
    if len(rows) != len(embeddings):
        raise ValueError("rows and embeddings must have equal length")
    centered = np.empty_like(embeddings, dtype=np.float32)
    for _, group in rows.groupby("FAM", sort=False):
        index = group.index.to_numpy()
        centered[index] = (
            embeddings[index]
            - embeddings[index].mean(axis=0, dtype=np.float64)
        )
    return centered


def _fit_preprocessing(
    centered_student: np.ndarray,
    centered_teacher: np.ndarray,
    fit_mask: np.ndarray,
    components: int,
    seed: int,
) -> tuple[StandardScaler, StandardScaler, PCA, np.ndarray, np.ndarray]:
    if len(centered_student) != len(centered_teacher):
        raise ValueError("student and teacher rows must align")
    fit_mask = _validate_fit_mask(fit_mask, len(centered_student))
    if components < 1:
        raise ValueError("components must be positive")
    max_components = min(
        int(fit_mask.sum()),
        centered_teacher.shape[1],
    )
    if components > max_components:
        raise ValueError(
            f"components={components} exceeds the fit rank {max_components}"
        )
    student_scaler = StandardScaler()
    teacher_scaler = StandardScaler()
    student_fit = student_scaler.fit_transform(
        centered_student[fit_mask]
    ).astype(np.float32)
    teacher_fit = teacher_scaler.fit_transform(
        centered_teacher[fit_mask]
    ).astype(np.float32)
    pca = PCA(
        n_components=components,
        svd_solver="randomized",
        random_state=seed,
    )
    teacher_target = pca.fit_transform(teacher_fit).astype(np.float32)
    return (
        student_scaler,
        teacher_scaler,
        pca,
        student_fit,
        teacher_target,
    )


def _adapter_from_fitted(
    student_scaler: StandardScaler,
    teacher_scaler: StandardScaler,
    pca: PCA,
    ridge: Ridge,
    components: int,
    alpha: float,
) -> LinearDistillationAdapter:
    return LinearDistillationAdapter(
        student_mean=np.asarray(student_scaler.mean_, dtype=np.float32),
        student_scale=np.maximum(
            np.asarray(student_scaler.scale_, dtype=np.float32),
            1e-6,
        ),
        teacher_mean=np.asarray(teacher_scaler.mean_, dtype=np.float32),
        teacher_scale=np.maximum(
            np.asarray(teacher_scaler.scale_, dtype=np.float32),
            1e-6,
        ),
        pca_mean=np.asarray(pca.mean_, dtype=np.float32),
        pca_components=np.asarray(
            pca.components_[:components],
            dtype=np.float32,
        ),
        ridge_coefficient=np.asarray(
            ridge.coef_[:components],
            dtype=np.float32,
        ),
        ridge_intercept=np.asarray(
            ridge.intercept_[:components],
            dtype=np.float32,
        ),
        ridge_alpha=float(alpha),
        teacher_explained_variance=float(
            pca.explained_variance_ratio_[:components].sum()
        ),
    )


def fit_distillation_adapter(
    centered_student: np.ndarray,
    centered_teacher: np.ndarray,
    fit_mask: np.ndarray,
    components: int,
    alpha: float,
    seed: int,
) -> LinearDistillationAdapter:
    (
        student_scaler,
        teacher_scaler,
        pca,
        student_fit,
        teacher_target,
    ) = _fit_preprocessing(
        centered_student,
        centered_teacher,
        fit_mask,
        components,
        seed,
    )
    ridge = Ridge(
        alpha=alpha,
        solver="lsqr",
        tol=1e-4,
    )
    ridge.fit(student_fit, teacher_target)
    return _adapter_from_fitted(
        student_scaler,
        teacher_scaler,
        pca,
        ridge,
        components,
        alpha,
    )


def fit_student_pca_control(
    centered_student: np.ndarray,
    fit_mask: np.ndarray,
    components: int,
    seed: int,
) -> StudentPCAControl:
    fit_mask = _validate_fit_mask(fit_mask, len(centered_student))
    scaler = StandardScaler()
    fit = scaler.fit_transform(centered_student[fit_mask]).astype(np.float32)
    pca = PCA(
        n_components=components,
        svd_solver="randomized",
        random_state=seed,
    )
    pca.fit(fit)
    return StudentPCAControl(
        mean=np.asarray(scaler.mean_, dtype=np.float32),
        scale=np.maximum(
            np.asarray(scaler.scale_, dtype=np.float32),
            1e-6,
        ),
        pca_mean=np.asarray(pca.mean_, dtype=np.float32),
        pca_components=np.asarray(pca.components_, dtype=np.float32),
        explained_variance=float(pca.explained_variance_ratio_.sum()),
    )


def _sample_pairs(
    size: int,
    limit: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    total = size * (size - 1) // 2
    if total <= limit:
        return np.triu_indices(size, k=1)
    first = rng.integers(0, size, size=limit)
    second = rng.integers(0, size - 1, size=limit)
    second += second >= first
    return first, second


def _paired_distances(
    embeddings: np.ndarray,
    first: np.ndarray,
    second: np.ndarray,
    metric: str,
) -> np.ndarray:
    first_embedding = embeddings[first]
    second_embedding = embeddings[second]
    if metric == "euclidean":
        return np.linalg.norm(
            first_embedding - second_embedding,
            axis=1,
        )
    if metric != "cosine":
        raise KeyError(metric)
    first_norm = np.linalg.norm(first_embedding, axis=1)
    second_norm = np.linalg.norm(second_embedding, axis=1)
    denominator = np.maximum(first_norm * second_norm, 1e-8)
    similarity = (
        first_embedding * second_embedding
    ).sum(axis=1) / denominator
    return 1.0 - np.clip(similarity, -1.0, 1.0)


def geometry_fidelity(
    rows: pd.DataFrame,
    predicted: np.ndarray,
    teacher: np.ndarray,
    evaluation_mask: np.ndarray,
    pairs_per_family: int,
    seed: int,
) -> tuple[dict[str, float], pd.DataFrame]:
    if len(rows) != len(predicted) or len(rows) != len(teacher):
        raise ValueError("rows and embedding arrays must align")
    evaluation_mask = np.asarray(evaluation_mask, dtype=bool)
    if evaluation_mask.shape != (len(rows),):
        raise ValueError("evaluation mask must have one value per row")
    records = []
    selected = rows.loc[evaluation_mask]
    for position, (family_id, group) in enumerate(
        selected.groupby("FAM", sort=False)
    ):
        index = group.index.to_numpy()
        if len(index) < 3:
            continue
        rng = np.random.default_rng(seed + position)
        first, second = _sample_pairs(
            len(index),
            pairs_per_family,
            rng,
        )
        record: dict[str, float | str | int] = {
            "FAM": family_id,
            "ANO": len(index),
            "n_pairs": len(first),
        }
        for metric in ("cosine", "euclidean"):
            predicted_distance = _paired_distances(
                predicted[index],
                first,
                second,
                metric,
            )
            teacher_distance = _paired_distances(
                teacher[index],
                first,
                second,
                metric,
            )
            record[f"{metric}_spearman"] = float(
                spearmanr(
                    predicted_distance,
                    teacher_distance,
                ).statistic
            )
        records.append(record)
    per_family = pd.DataFrame(records)
    summary = {
        "cosine_spearman": float(per_family["cosine_spearman"].mean()),
        "euclidean_spearman": float(
            per_family["euclidean_spearman"].mean()
        ),
    }
    summary["selection_score"] = 0.5 * (
        summary["cosine_spearman"]
        + summary["euclidean_spearman"]
    )
    return summary, per_family


def select_distillation_adapter(
    rows: pd.DataFrame,
    centered_student: np.ndarray,
    centered_teacher: np.ndarray,
    fit_mask: np.ndarray,
    validation_mask: np.ndarray,
    config: DistillationConfig,
) -> tuple[LinearDistillationAdapter, pd.DataFrame]:
    max_components = max(config.component_candidates)
    (
        student_scaler,
        teacher_scaler,
        pca,
        student_fit,
        teacher_target,
    ) = _fit_preprocessing(
        centered_student,
        centered_teacher,
        fit_mask,
        max_components,
        config.seed,
    )
    standardized_student = student_scaler.transform(
        centered_student
    ).astype(np.float32)
    candidates = []
    adapters = {}
    for alpha in config.ridge_alpha_candidates:
        started = time.perf_counter()
        ridge = Ridge(
            alpha=alpha,
            solver="lsqr",
            tol=1e-4,
        )
        ridge.fit(student_fit, teacher_target)
        fit_seconds = time.perf_counter() - started
        full_prediction = ridge.predict(
            standardized_student
        ).astype(np.float32)
        for components in config.component_candidates:
            adapter = _adapter_from_fitted(
                student_scaler,
                teacher_scaler,
                pca,
                ridge,
                components,
                alpha,
            )
            summary, _ = geometry_fidelity(
                rows,
                full_prediction[:, :components],
                centered_teacher,
                validation_mask,
                config.fidelity_pairs_per_family,
                config.seed,
            )
            record = {
                "components": components,
                "ridge_alpha": alpha,
                "ridge_fit_seconds": fit_seconds,
                "teacher_explained_variance": (
                    adapter.teacher_explained_variance
                ),
                **summary,
            }
            candidates.append(record)
            adapters[(components, alpha)] = adapter
    scores = pd.DataFrame(candidates).sort_values(
        [
            "selection_score",
            "components",
            "ridge_alpha",
        ],
        ascending=[False, True, True],
    )
    selected = scores.iloc[0]
    key = (
        int(selected["components"]),
        float(selected["ridge_alpha"]),
    )
    return adapters[key], scores.reset_index(drop=True)


def latent_geometry_features(
    rows: pd.DataFrame,
    latent: np.ndarray,
) -> tuple[np.ndarray, pd.DataFrame]:
    if len(rows) != len(latent):
        raise ValueError("rows and latent embeddings must align")
    dimension = 2 * len(GEOMETRY_BASE_NAMES)
    geometry = np.empty((len(rows), dimension), dtype=np.float32)
    runtimes = []
    for family_id, group in rows.groupby("FAM", sort=False):
        index = group.index.to_numpy()
        started = time.perf_counter()
        cosine = squareform(
            pdist(latent[index], metric="cosine")
        ).astype(np.float32)
        cosine = np.nan_to_num(
            cosine,
            nan=0.0,
            posinf=2.0,
            neginf=0.0,
        )
        euclidean = squareform(
            pdist(latent[index], metric="euclidean")
        ).astype(np.float32)
        geometry[index] = np.hstack(
            [
                distance_geometry_features(cosine),
                distance_geometry_features(euclidean),
            ]
        )
        runtimes.append(
            {
                "FAM": family_id,
                "ANO": len(index),
                "latent_geometry_seconds": time.perf_counter() - started,
            }
        )
    return geometry, pd.DataFrame(runtimes)


def build_augmented_features(
    student_embeddings: np.ndarray,
    native_geometry: np.ndarray,
    latent: np.ndarray,
    latent_geometry: np.ndarray,
) -> np.ndarray:
    row_counts = {
        len(student_embeddings),
        len(native_geometry),
        len(latent),
        len(latent_geometry),
    }
    if len(row_counts) != 1:
        raise ValueError("all feature blocks must align by row")
    return np.hstack(
        [
            student_embeddings,
            native_geometry,
            latent,
            latent_geometry,
        ]
    ).astype(np.float32, copy=False)


def benchmark_augmented_inference(
    rows: pd.DataFrame,
    embedding_dir: str | Path,
    checkpoint_path: str | Path,
    native_probe_path: str | Path,
    representation_path: str | Path,
    method_name: str,
) -> pd.DataFrame:
    """Benchmark a deployed adapter/control from cached SaAMPLIFY embeddings."""
    import torch

    from analysis.deepsets_model import load_deepsets_checkpoint
    from analysis.embedding_feature_study import family_geometry_features

    embedding_dir = Path(embedding_dir)
    model, mean, scale, checkpoint = load_deepsets_checkpoint(
        checkpoint_path
    )
    if checkpoint.get("feature_variant") != method_name:
        raise ValueError("Checkpoint method does not match benchmark method")
    if method_name == DISTILLED_METHOD:
        representation = LinearDistillationAdapter.load(
            representation_path
        )
    elif method_name == PCA_CONTROL_METHOD:
        representation = StudentPCAControl.load(representation_path)
    else:
        raise KeyError(method_name)
    probe = np.load(native_probe_path)
    top_indices = probe["top_indices"].astype(np.int64)
    raw_coefficient = probe["raw_coefficient"].astype(np.float32)

    model.eval()
    with torch.inference_mode():
        model(torch.zeros((8, len(mean)), dtype=torch.float32))

    records = []
    for family_id, group in rows.groupby("FAM", sort=False):
        started = time.perf_counter()
        stored_names = pd.read_csv(
            embedding_dir / f"{family_id}_names.csv"
        )["sequence"].astype(str)
        embedding = np.load(
            embedding_dir / f"{family_id}_embeddings.npy"
        ).astype(np.float32)
        name_to_index = {
            name: index for index, name in enumerate(stored_names)
        }
        order = [
            name_to_index[name]
            for name in group["sequence"].astype(str)
        ]
        embedding = embedding[order]
        embedding_cache_load_seconds = time.perf_counter() - started

        started = time.perf_counter()
        native_geometry = family_geometry_features(
            embedding,
            top_indices,
            raw_coefficient,
        )
        native_geometry_seconds = time.perf_counter() - started

        started = time.perf_counter()
        centered = (
            embedding - embedding.mean(axis=0, dtype=np.float64)
        ).astype(np.float32)
        latent = representation.transform(centered)
        representation_seconds = time.perf_counter() - started

        latent_rows = pd.DataFrame(
            {
                "FAM": [family_id] * len(group),
                "sequence": group["sequence"].astype(str).tolist(),
            }
        )
        latent_geometry, latent_runtime = latent_geometry_features(
            latent_rows,
            latent,
        )
        latent_geometry_seconds = float(
            latent_runtime["latent_geometry_seconds"].iloc[0]
        )

        started = time.perf_counter()
        features = build_augmented_features(
            embedding,
            native_geometry,
            latent,
            latent_geometry,
        )
        standardized = ((features - mean) / scale).astype(np.float32)
        feature_assembly_seconds = time.perf_counter() - started

        tensor = torch.from_numpy(standardized)
        started = time.perf_counter()
        with torch.inference_mode():
            output = model(tensor)
            _ = float(output["weight"].sum())
        model_seconds = time.perf_counter() - started
        downstream_seconds = (
            native_geometry_seconds
            + representation_seconds
            + latent_geometry_seconds
            + feature_assembly_seconds
            + model_seconds
        )
        records.append(
            {
                "FAM": family_id,
                "ANO": len(group),
                "embedding_cache_load_seconds": embedding_cache_load_seconds,
                "native_geometry_seconds": native_geometry_seconds,
                "representation_seconds": representation_seconds,
                "latent_geometry_seconds": latent_geometry_seconds,
                "feature_assembly_seconds": feature_assembly_seconds,
                "model_seconds": model_seconds,
                "downstream_seconds": downstream_seconds,
                "cached_input_total_seconds": (
                    embedding_cache_load_seconds + downstream_seconds
                ),
                "method_name": method_name,
            }
        )
    return pd.DataFrame(records)
