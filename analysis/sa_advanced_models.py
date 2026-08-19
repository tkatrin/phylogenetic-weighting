from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from scipy.spatial.distance import pdist, squareform
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
)
from torch import nn
from torch.nn import functional as F

from analysis.deepsets_model import (
    DeepSetsConfig,
    FamilyDeepSets,
    TrainingConfig,
    family_indices,
    predict_families,
    set_reproducible_seed,
)
from analysis.phylo_local import evaluate_prediction_frame
from analysis.set_architectures import _calibrated_output


@dataclass(frozen=True)
class LibraryModelSpec:
    name: str
    kind: str
    target_transform: str
    parameters: tuple[tuple[str, object], ...]

    def parameter_dict(self) -> dict[str, object]:
        return dict(self.parameters)


LIBRARY_MODEL_SPECS = (
    LibraryModelSpec(
        "hist_leaf20",
        "hist_gradient_boosting",
        "raw",
        (
            ("learning_rate", 0.06),
            ("max_iter", 320),
            ("max_leaf_nodes", 31),
            ("min_samples_leaf", 20),
            ("l2_regularization", 1.0),
        ),
    ),
    LibraryModelSpec(
        "hist_leaf50_log",
        "hist_gradient_boosting",
        "log1p",
        (
            ("learning_rate", 0.06),
            ("max_iter", 320),
            ("max_leaf_nodes", 31),
            ("min_samples_leaf", 50),
            ("l2_regularization", 2.0),
        ),
    ),
    LibraryModelSpec(
        "gradient_depth2",
        "gradient_boosting",
        "raw",
        (
            ("n_estimators", 220),
            ("learning_rate", 0.04),
            ("max_depth", 2),
            ("min_samples_leaf", 10),
            ("max_features", "sqrt"),
            ("loss", "huber"),
        ),
    ),
    LibraryModelSpec(
        "gradient_depth3_log",
        "gradient_boosting",
        "log1p",
        (
            ("n_estimators", 220),
            ("learning_rate", 0.04),
            ("max_depth", 3),
            ("min_samples_leaf", 10),
            ("max_features", "sqrt"),
            ("loss", "huber"),
        ),
    ),
    LibraryModelSpec(
        "extra_trees_sqrt",
        "extra_trees",
        "raw",
        (
            ("n_estimators", 512),
            ("max_features", "sqrt"),
            ("min_samples_leaf", 2),
            ("max_depth", None),
        ),
    ),
    LibraryModelSpec(
        "extra_trees_half_log",
        "extra_trees",
        "log1p",
        (
            ("n_estimators", 512),
            ("max_features", 0.5),
            ("min_samples_leaf", 2),
            ("max_depth", None),
        ),
    ),
)


def build_library_model(
    spec: LibraryModelSpec,
    seed: int,
):
    parameters = spec.parameter_dict()
    if spec.kind == "hist_gradient_boosting":
        return HistGradientBoostingRegressor(
            random_state=seed,
            early_stopping=False,
            **parameters,
        )
    if spec.kind == "gradient_boosting":
        return GradientBoostingRegressor(
            random_state=seed,
            **parameters,
        )
    if spec.kind == "extra_trees":
        return ExtraTreesRegressor(
            random_state=seed,
            n_jobs=-1,
            **parameters,
        )
    raise KeyError(spec.kind)


def _family_balanced_sample_weight(
    rows: pd.DataFrame,
    mask: np.ndarray,
) -> np.ndarray:
    selected = rows.loc[mask]
    counts = selected.groupby("FAM")["sequence"].transform("size")
    weights = 1.0 / counts.to_numpy(dtype=np.float64)
    return weights / weights.mean()


def fit_library_model(
    rows: pd.DataFrame,
    features: np.ndarray,
    train_mask: np.ndarray,
    spec: LibraryModelSpec,
    seed: int,
) -> dict:
    model = build_library_model(spec, seed)
    target = rows.loc[train_mask, "phylo_weight"].to_numpy(dtype=np.float64)
    if spec.target_transform == "log1p":
        target = np.log1p(target)
    elif spec.target_transform != "raw":
        raise KeyError(spec.target_transform)
    sample_weight = _family_balanced_sample_weight(rows, train_mask)
    started = time.perf_counter()
    model.fit(
        np.asarray(features[train_mask], dtype=np.float32),
        target,
        sample_weight=sample_weight,
    )
    return {
        "model": model,
        "fit_seconds": time.perf_counter() - started,
    }


def _positive_family_weights(
    prediction: np.ndarray,
    family_size: int,
) -> np.ndarray:
    prediction = np.maximum(
        np.asarray(prediction, dtype=np.float64),
        0.0,
    )
    total = prediction.sum()
    if not np.isfinite(total) or total <= 1e-12:
        return np.ones(family_size, dtype=np.float64)
    return prediction * (family_size / total)


def predict_library_model(
    model,
    rows: pd.DataFrame,
    features: np.ndarray,
    split: str,
    spec: LibraryModelSpec,
    method_name: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    parts = []
    runtime_rows = []
    for family_id, index in family_indices(rows, split).items():
        started = time.perf_counter()
        raw = model.predict(features[index])
        if spec.target_transform == "log1p":
            raw = np.expm1(raw)
        weights = _positive_family_weights(raw, len(index))
        elapsed = time.perf_counter() - started
        part = rows.loc[
            index,
            ["FAM", "ANO", "sequence", "phylo_weight"],
        ].copy()
        part["prediction_weight"] = weights
        part["zero_probability"] = np.nan
        part["method_name"] = method_name
        parts.append(part)
        runtime_rows.append(
            {
                "FAM": family_id,
                "ANO": len(index),
                "forward_seconds_single": elapsed,
            }
        )
    predictions = pd.concat(parts, ignore_index=True)
    evaluation = evaluate_prediction_frame(
        predictions,
        predictions["prediction_weight"].to_numpy(),
        method_name,
    )
    evaluation = evaluation.merge(
        pd.DataFrame(runtime_rows),
        on=["FAM", "ANO"],
        how="left",
    )
    return predictions, evaluation


@dataclass(frozen=True)
class RankingObjective:
    name: str
    kind: str = "ranknet"
    kl_weight: float = 1.0
    ranking_weight: float = 0.45
    weight_weight: float = 0.20
    neff_weight: float = 0.15
    zero_weight: float = 0.02
    margin: float = 0.5


RANKING_OBJECTIVES = (
    RankingObjective(name="standard_multitask"),
    RankingObjective(
        name="strong_ranknet",
        kl_weight=0.50,
        ranking_weight=1.50,
        weight_weight=0.10,
        neff_weight=0.10,
    ),
    RankingObjective(
        name="weighted_ranknet",
        kind="weighted_ranknet",
        kl_weight=0.50,
        ranking_weight=1.50,
        weight_weight=0.10,
        neff_weight=0.10,
    ),
    RankingObjective(
        name="margin_ranking",
        kind="margin",
        kl_weight=0.50,
        ranking_weight=1.00,
        weight_weight=0.10,
        neff_weight=0.10,
        margin=0.35,
    ),
)


def sampled_ranking_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    pairs_per_family: int,
    objective: RankingObjective,
) -> torch.Tensor:
    n = len(target)
    if n < 2:
        return logits.sum() * 0.0
    first = torch.randint(n, (pairs_per_family,), device=target.device)
    second = torch.randint(n, (pairs_per_family,), device=target.device)
    target_difference = target[first] - target[second]
    keep = target_difference.abs() > 1e-8
    if not keep.any():
        return logits.sum() * 0.0
    direction = target_difference[keep].sign()
    predicted_difference = logits[first[keep]] - logits[second[keep]]
    signed = direction * predicted_difference
    if objective.kind == "margin":
        loss = F.relu(objective.margin - signed)
    elif objective.kind in {"ranknet", "weighted_ranknet"}:
        loss = F.softplus(-signed)
    else:
        raise KeyError(objective.kind)
    if objective.kind == "weighted_ranknet":
        importance = target_difference[keep].abs()
        importance = importance / importance.mean().clamp_min(1e-8)
        loss = loss * importance.clamp(0.25, 4.0)
    return loss.mean()


def ranking_family_loss(
    output: dict[str, torch.Tensor],
    target: torch.Tensor,
    training_config: TrainingConfig,
    objective: RankingObjective,
) -> tuple[torch.Tensor, dict[str, float]]:
    target = target.clamp_min(0.0)
    target_probability = target / target.sum().clamp_min(1e-12)
    kl = F.kl_div(
        output["log_probability"],
        target_probability,
        reduction="sum",
    )
    weight_loss = F.smooth_l1_loss(
        output["weight"],
        target,
        reduction="mean",
        beta=0.5,
    )
    true_neff = 1.0 / target_probability.square().sum().clamp_min(1e-12)
    neff_loss = (
        torch.log(output["neff"].clamp_min(1.0))
        - torch.log(true_neff.clamp_min(1.0))
    ).square()
    ranking = sampled_ranking_loss(
        output["log_probability"],
        target,
        training_config.pairs_per_family,
        objective,
    )
    zero_target = target.eq(0).to(target.dtype)
    zero_count = float(zero_target.sum().detach().cpu())
    positive_weight = (
        min(
            float((len(target) - zero_count) / max(zero_count, 1.0)),
            20.0,
        )
        if zero_count
        else 1.0
    )
    zero_loss = F.binary_cross_entropy_with_logits(
        output["zero_logit"],
        zero_target,
        pos_weight=torch.as_tensor(
            positive_weight,
            dtype=target.dtype,
            device=target.device,
        ),
    )
    total = (
        objective.kl_weight * kl
        + objective.ranking_weight * ranking
        + objective.weight_weight * weight_loss
        + objective.neff_weight * neff_loss
        + objective.zero_weight * zero_loss
    )
    components = {
        "total": float(total.detach().cpu()),
        "kl": float(kl.detach().cpu()),
        "ranking": float(ranking.detach().cpu()),
        "weight": float(weight_loss.detach().cpu()),
        "neff": float(neff_loss.detach().cpu()),
        "zero": float(zero_loss.detach().cpu()),
    }
    return total, components


def train_ranking_model(
    rows: pd.DataFrame,
    standardized_features: np.ndarray,
    model_config: DeepSetsConfig,
    training_config: TrainingConfig,
    objective: RankingObjective,
    device: torch.device,
    method_name: str,
) -> dict:
    set_reproducible_seed(training_config.seed)
    model = FamilyDeepSets(model_config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=training_config.learning_rate,
        weight_decay=training_config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=8,
        min_lr=1e-5,
    )
    groups = family_indices(rows, "train")
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    best_score = -math.inf
    stale = 0
    history = []
    rng = np.random.default_rng(training_config.seed)
    started = time.perf_counter()
    for epoch in range(1, training_config.max_epochs + 1):
        model.train()
        order = list(groups)
        rng.shuffle(order)
        pending = []
        totals: dict[str, list[float]] = {}
        optimizer.zero_grad(set_to_none=True)
        for position, family_id in enumerate(order, start=1):
            index = groups[family_id]
            features = torch.from_numpy(
                standardized_features[index]
            ).to(device=device, dtype=torch.float32)
            target = torch.from_numpy(
                rows.loc[index, "phylo_weight"].to_numpy(dtype=np.float32)
            ).to(device)
            output = model(features)
            loss, components = ranking_family_loss(
                output,
                target,
                training_config,
                objective,
            )
            pending.append(loss)
            for name, value in components.items():
                totals.setdefault(name, []).append(value)
            if (
                len(pending) == training_config.family_batch_size
                or position == len(order)
            ):
                torch.stack(pending).mean().backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                pending = []
        _, validation = predict_families(
            model,
            standardized_features,
            rows,
            "validation",
            device,
            method_name,
        )
        score = float(validation["spearman"].mean())
        scheduler.step(score)
        record = {
            "epoch": epoch,
            "validation_spearman": score,
            "learning_rate": optimizer.param_groups[0]["lr"],
        }
        for name, values in totals.items():
            record[f"train_{name}"] = float(np.mean(values))
        history.append(record)
        if score > best_score + training_config.min_delta:
            best_score = score
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
        if epoch == 1 or epoch % 5 == 0:
            print(
                f"{method_name} epoch {epoch}: "
                f"validation Spearman={score:.4f}, best={best_score:.4f}"
            )
        if stale >= training_config.patience:
            break
    model.load_state_dict(best_state)
    return {
        "model": model,
        "history": pd.DataFrame(history),
        "best_epoch": best_epoch,
        "best_validation_spearman": best_score,
        "training_seconds": time.perf_counter() - started,
    }


def refit_ranking_model(
    rows: pd.DataFrame,
    standardized_features: np.ndarray,
    model_config: DeepSetsConfig,
    training_config: TrainingConfig,
    objective: RankingObjective,
    epochs: int,
    device: torch.device,
) -> dict:
    set_reproducible_seed(training_config.seed)
    model = FamilyDeepSets(model_config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=training_config.learning_rate,
        weight_decay=training_config.weight_decay,
    )
    groups = family_indices(rows, "train")
    rng = np.random.default_rng(training_config.seed)
    history = []
    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        order = list(groups)
        rng.shuffle(order)
        pending = []
        totals: dict[str, list[float]] = {}
        optimizer.zero_grad(set_to_none=True)
        for position, family_id in enumerate(order, start=1):
            index = groups[family_id]
            features = torch.from_numpy(
                standardized_features[index]
            ).to(device=device, dtype=torch.float32)
            target = torch.from_numpy(
                rows.loc[index, "phylo_weight"].to_numpy(dtype=np.float32)
            ).to(device)
            output = model(features)
            loss, components = ranking_family_loss(
                output,
                target,
                training_config,
                objective,
            )
            pending.append(loss)
            for name, value in components.items():
                totals.setdefault(name, []).append(value)
            if (
                len(pending) == training_config.family_batch_size
                or position == len(order)
            ):
                torch.stack(pending).mean().backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                pending = []
        record = {"epoch": epoch}
        for name, values in totals.items():
            record[f"train_{name}"] = float(np.mean(values))
        history.append(record)
    return {
        "model": model,
        "history": pd.DataFrame(history),
        "training_seconds": time.perf_counter() - started,
    }


@dataclass(frozen=True)
class GraphSpec:
    name: str
    k: int
    message_layers: int
    hidden_dim: int = 160
    dropout: float = 0.10


GRAPH_SPECS = tuple(
    GraphSpec(
        name=f"knn{k}_layers{layers}",
        k=k,
        message_layers=layers,
    )
    for k in (5, 10, 20)
    for layers in (1, 2)
)


@dataclass(frozen=True)
class FamilyGraph:
    neighbors: np.ndarray
    edge_features: np.ndarray


def _one_family_knn_graph(
    latent: np.ndarray,
    k: int,
) -> FamilyGraph:
    latent = np.asarray(latent, dtype=np.float32)
    n = len(latent)
    selected_k = min(k, n - 1)
    if selected_k < 1:
        raise ValueError("A graph family needs at least two sequences")
    euclidean = squareform(pdist(latent, metric="euclidean")).astype(
        np.float32
    )
    cosine = squareform(pdist(latent, metric="cosine")).astype(np.float32)
    cosine = np.nan_to_num(cosine, nan=0.0, posinf=2.0, neginf=0.0)
    work = euclidean.copy()
    np.fill_diagonal(work, np.inf)
    neighbors = np.argpartition(
        work,
        kth=selected_k - 1,
        axis=1,
    )[:, :selected_k]
    distances = np.take_along_axis(euclidean, neighbors, axis=1)
    order = np.argsort(distances, axis=1)
    neighbors = np.take_along_axis(neighbors, order, axis=1)
    distances = np.take_along_axis(distances, order, axis=1)
    cosine_edges = np.take_along_axis(cosine, neighbors, axis=1)
    adjacency = np.zeros((n, n), dtype=bool)
    adjacency[np.arange(n)[:, None], neighbors] = True
    reciprocal = adjacency[
        neighbors,
        np.broadcast_to(np.arange(n)[:, None], neighbors.shape),
    ].astype(np.float32)
    positive = distances[distances > 0]
    scale = float(np.median(positive)) if len(positive) else 1.0
    rank = np.broadcast_to(
        np.arange(selected_k, dtype=np.float32)[None, :]
        / max(selected_k - 1, 1),
        neighbors.shape,
    )
    edge_features = np.stack(
        [
            distances / max(scale, 1e-6),
            cosine_edges,
            reciprocal + 0.1 * rank,
        ],
        axis=-1,
    ).astype(np.float32)
    return FamilyGraph(
        neighbors=neighbors.astype(np.int64),
        edge_features=edge_features,
    )


def build_family_graphs(
    rows: pd.DataFrame,
    latent: np.ndarray,
    k_values: tuple[int, ...] = (5, 10, 20),
) -> dict[int, dict[str, FamilyGraph]]:
    result = {k: {} for k in k_values}
    for family_id, group in rows.groupby("FAM", sort=False):
        index = group.index.to_numpy()
        for k in k_values:
            result[k][family_id] = _one_family_knn_graph(
                latent[index],
                k,
            )
    return result


class LocalKNNGraphNetwork(nn.Module):
    def __init__(self, input_dim: int, spec: GraphSpec):
        super().__init__()
        self.input_dim = input_dim
        self.spec = spec
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, spec.hidden_dim),
            nn.LayerNorm(spec.hidden_dim),
            nn.GELU(),
            nn.Dropout(spec.dropout),
        )
        self.message_mlps = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(spec.hidden_dim + 3, spec.hidden_dim),
                    nn.GELU(),
                    nn.Linear(spec.hidden_dim, spec.hidden_dim),
                    nn.GELU(),
                )
                for _ in range(spec.message_layers)
            ]
        )
        self.update_mlps = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(3 * spec.hidden_dim, spec.hidden_dim),
                    nn.LayerNorm(spec.hidden_dim),
                    nn.GELU(),
                    nn.Dropout(spec.dropout),
                )
                for _ in range(spec.message_layers)
            ]
        )
        self.norms = nn.ModuleList(
            [nn.LayerNorm(spec.hidden_dim) for _ in range(spec.message_layers)]
        )
        self.score_head = nn.Sequential(
            nn.Linear(spec.hidden_dim, spec.hidden_dim),
            nn.GELU(),
            nn.Linear(spec.hidden_dim, 1),
        )
        self.zero_head = nn.Sequential(
            nn.Linear(spec.hidden_dim, 96),
            nn.GELU(),
            nn.Linear(96, 1),
        )
        self.temperature_head = nn.Sequential(
            nn.Linear(2 * spec.hidden_dim + 1, 96),
            nn.GELU(),
            nn.Linear(96, 1),
        )

    def forward(
        self,
        features: torch.Tensor,
        neighbors: torch.Tensor,
        edge_features: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        if features.ndim != 2:
            raise ValueError("features must be [nodes, features]")
        if neighbors.shape != edge_features.shape[:2]:
            raise ValueError("Neighbor and edge shapes must align")
        hidden = self.encoder(features)
        for message_mlp, update_mlp, norm in zip(
            self.message_mlps,
            self.update_mlps,
            self.norms,
            strict=True,
        ):
            neighbor_hidden = hidden[neighbors]
            center = hidden.unsqueeze(1).expand_as(neighbor_hidden)
            message = message_mlp(
                torch.cat(
                    [neighbor_hidden - center, edge_features],
                    dim=-1,
                )
            )
            mean = message.mean(dim=1)
            maximum = message.amax(dim=1)
            update = update_mlp(torch.cat([hidden, mean, maximum], dim=-1))
            hidden = norm(hidden + update)
        score = self.score_head(hidden).squeeze(-1)
        zero_logit = self.zero_head(hidden).squeeze(-1)
        log_size = torch.log1p(
            torch.as_tensor(
                len(features),
                dtype=features.dtype,
                device=features.device,
            )
        ).reshape(1)
        context = torch.cat(
            [hidden.mean(dim=0), hidden.amax(dim=0), log_size]
        )
        return _calibrated_output(
            score,
            zero_logit,
            self.temperature_head(context),
        )


@torch.inference_mode()
def predict_graph_model(
    model: LocalKNNGraphNetwork,
    standardized_features: np.ndarray,
    rows: pd.DataFrame,
    graphs: dict[str, FamilyGraph],
    split: str,
    device: torch.device,
    method_name: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    model.eval()
    parts = []
    runtime_rows = []
    for family_id, index in family_indices(rows, split).items():
        graph = graphs[family_id]
        features = torch.from_numpy(
            standardized_features[index]
        ).to(device=device, dtype=torch.float32)
        neighbors = torch.from_numpy(graph.neighbors).to(
            device=device,
            dtype=torch.long,
        )
        edge_features = torch.from_numpy(graph.edge_features).to(
            device=device,
            dtype=torch.float32,
        )
        started = time.perf_counter()
        output = model(features, neighbors, edge_features)
        if device.type == "mps":
            torch.mps.synchronize()
        elapsed = time.perf_counter() - started
        part = rows.loc[
            index,
            ["FAM", "ANO", "sequence", "phylo_weight"],
        ].copy()
        part["prediction_weight"] = output["weight"].cpu().numpy()
        part["zero_probability"] = (
            torch.sigmoid(output["zero_logit"]).cpu().numpy()
        )
        part["method_name"] = method_name
        parts.append(part)
        runtime_rows.append(
            {
                "FAM": family_id,
                "ANO": len(index),
                "temperature": float(output["temperature"].cpu()),
                "predicted_neff": float(output["neff"].cpu()),
                "forward_seconds_single": elapsed,
            }
        )
    predictions = pd.concat(parts, ignore_index=True)
    evaluation = evaluate_prediction_frame(
        predictions,
        predictions["prediction_weight"].to_numpy(),
        method_name,
    )
    evaluation = evaluation.merge(
        pd.DataFrame(runtime_rows),
        on=["FAM", "ANO"],
        how="left",
    )
    return predictions, evaluation


def train_graph_model(
    rows: pd.DataFrame,
    standardized_features: np.ndarray,
    graphs: dict[str, FamilyGraph],
    spec: GraphSpec,
    training_config: TrainingConfig,
    objective: RankingObjective,
    device: torch.device,
    method_name: str,
) -> dict:
    set_reproducible_seed(training_config.seed)
    model = LocalKNNGraphNetwork(
        standardized_features.shape[1],
        spec,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=training_config.learning_rate,
        weight_decay=training_config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=8,
        min_lr=1e-5,
    )
    groups = family_indices(rows, "train")
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    best_score = -math.inf
    stale = 0
    history = []
    rng = np.random.default_rng(training_config.seed)
    started = time.perf_counter()
    for epoch in range(1, training_config.max_epochs + 1):
        model.train()
        order = list(groups)
        rng.shuffle(order)
        pending = []
        totals: dict[str, list[float]] = {}
        optimizer.zero_grad(set_to_none=True)
        for position, family_id in enumerate(order, start=1):
            index = groups[family_id]
            graph = graphs[family_id]
            features = torch.from_numpy(
                standardized_features[index]
            ).to(device=device, dtype=torch.float32)
            neighbors = torch.from_numpy(graph.neighbors).to(
                device=device,
                dtype=torch.long,
            )
            edge_features = torch.from_numpy(graph.edge_features).to(
                device=device,
                dtype=torch.float32,
            )
            target = torch.from_numpy(
                rows.loc[index, "phylo_weight"].to_numpy(dtype=np.float32)
            ).to(device)
            output = model(features, neighbors, edge_features)
            loss, components = ranking_family_loss(
                output,
                target,
                training_config,
                objective,
            )
            pending.append(loss)
            for name, value in components.items():
                totals.setdefault(name, []).append(value)
            if (
                len(pending) == training_config.family_batch_size
                or position == len(order)
            ):
                torch.stack(pending).mean().backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                pending = []
        _, validation = predict_graph_model(
            model,
            standardized_features,
            rows,
            graphs,
            "validation",
            device,
            method_name,
        )
        score = float(validation["spearman"].mean())
        scheduler.step(score)
        record = {
            "epoch": epoch,
            "validation_spearman": score,
            "learning_rate": optimizer.param_groups[0]["lr"],
        }
        for name, values in totals.items():
            record[f"train_{name}"] = float(np.mean(values))
        history.append(record)
        if score > best_score + training_config.min_delta:
            best_score = score
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
        if epoch == 1 or epoch % 5 == 0:
            print(
                f"{method_name} epoch {epoch}: "
                f"validation Spearman={score:.4f}, best={best_score:.4f}"
            )
        if stale >= training_config.patience:
            break
    model.load_state_dict(best_state)
    return {
        "model": model,
        "history": pd.DataFrame(history),
        "best_epoch": best_epoch,
        "best_validation_spearman": best_score,
        "training_seconds": time.perf_counter() - started,
    }


def refit_graph_model(
    rows: pd.DataFrame,
    standardized_features: np.ndarray,
    graphs: dict[str, FamilyGraph],
    spec: GraphSpec,
    training_config: TrainingConfig,
    objective: RankingObjective,
    epochs: int,
    device: torch.device,
) -> dict:
    set_reproducible_seed(training_config.seed)
    model = LocalKNNGraphNetwork(
        standardized_features.shape[1],
        spec,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=training_config.learning_rate,
        weight_decay=training_config.weight_decay,
    )
    groups = family_indices(rows, "train")
    rng = np.random.default_rng(training_config.seed)
    history = []
    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        order = list(groups)
        rng.shuffle(order)
        pending = []
        totals: dict[str, list[float]] = {}
        optimizer.zero_grad(set_to_none=True)
        for position, family_id in enumerate(order, start=1):
            index = groups[family_id]
            graph = graphs[family_id]
            features = torch.from_numpy(
                standardized_features[index]
            ).to(device=device, dtype=torch.float32)
            neighbors = torch.from_numpy(graph.neighbors).to(
                device=device,
                dtype=torch.long,
            )
            edge_features = torch.from_numpy(graph.edge_features).to(
                device=device,
                dtype=torch.float32,
            )
            target = torch.from_numpy(
                rows.loc[index, "phylo_weight"].to_numpy(dtype=np.float32)
            ).to(device)
            output = model(features, neighbors, edge_features)
            loss, components = ranking_family_loss(
                output,
                target,
                training_config,
                objective,
            )
            pending.append(loss)
            for name, value in components.items():
                totals.setdefault(name, []).append(value)
            if (
                len(pending) == training_config.family_batch_size
                or position == len(order)
            ):
                torch.stack(pending).mean().backward()
                nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                pending = []
        record = {"epoch": epoch}
        for name, values in totals.items():
            record[f"train_{name}"] = float(np.mean(values))
        history.append(record)
    return {
        "model": model,
        "history": pd.DataFrame(history),
        "training_seconds": time.perf_counter() - started,
    }
