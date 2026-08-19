from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from ete3 import Tree
from torch import nn
from torch.nn import functional as F

from analysis.deepsets_model import family_indices, set_reproducible_seed
from analysis.phylo_local import effective_size, prepare_tree
from analysis.phylogenetic_weight_metrics import (
    quantile_balanced_absolute_error,
)


@dataclass(frozen=True)
class AdaptiveKernelConfig:
    input_dim: int
    hidden_dim: int = 128
    local_dim: int = 64
    context_dim: int = 64
    dropout: float = 0.05
    minimum_softness: float = 0.005
    minimum_bandwidth: float = 0.005
    maximum_residual_scale: float = 0.50


@dataclass(frozen=True)
class TreeObjective:
    name: str
    tree_weight: float = 1.0
    mae_weight: float = 0.10
    balanced_mae_weight: float = 0.10
    neff_weight: float = 0.10
    correction_weight: float = 0.01


TREE_OBJECTIVES = (
    TreeObjective(
        name="primary",
        mae_weight=0.05,
        balanced_mae_weight=0.03,
        neff_weight=0.03,
        correction_weight=0.02,
    ),
    TreeObjective(
        name="balanced",
        mae_weight=0.10,
        balanced_mae_weight=0.10,
        neff_weight=0.10,
        correction_weight=0.01,
    ),
    TreeObjective(
        name="guarded",
        mae_weight=0.15,
        balanced_mae_weight=0.25,
        neff_weight=0.25,
        correction_weight=0.01,
    ),
)


@dataclass(frozen=True)
class TreeTrainingConfig:
    seed: int = 42
    max_epochs: int = 20
    patience: int = 4
    learning_rate: float = 7e-4
    weight_decay: float = 2e-4
    min_delta: float = 1e-4
    accumulation_families: int = 4
    gradient_clip: float = 5.0


@dataclass(frozen=True)
class RobustBalancingObjective:
    """Loss aligned with protecting rare/high-weight sequences.

    Z2 remains an explicit geometry guard, while the dominant term is the
    representation-weighted error that squares large mistakes and gives more
    mass to high-target-weight (underrepresented) sequences.
    """

    name: str = "robust_balancing"
    representation_rmse_weight: float = 1.0
    balanced_mae_weight: float = 0.30
    neff_weight: float = 0.20
    z2_weight: float = 2.0
    correction_weight: float = 0.01


@dataclass(frozen=True)
class TreeGeometry:
    descendant_matrix: np.ndarray
    branch_lengths: np.ndarray
    target_edge_mass: np.ndarray
    target_weights: np.ndarray
    stratum_masks: tuple[np.ndarray, ...]
    target_neff: float


def _stratum_masks(target: np.ndarray) -> tuple[np.ndarray, ...]:
    target = np.asarray(target, dtype=np.float32)
    zero = target <= 1e-12
    masks = []
    if zero.any():
        masks.append(zero)
    positive = target[~zero]
    if not len(positive):
        return tuple(masks)
    low_threshold = float(np.quantile(positive, 0.10))
    high_threshold = float(np.quantile(positive, 0.90))
    low = (~zero) & (target <= low_threshold)
    high = (~zero) & (target >= high_threshold)
    middle = (~zero) & ~(low | high)
    masks.extend(mask for mask in (low, middle, high) if mask.any())
    return tuple(masks)


def build_tree_geometry(
    newick: str,
    names: list[str],
    target_weights: np.ndarray,
    rooting: str = "midpoint",
) -> TreeGeometry:
    tree = prepare_tree(newick, rooting)
    target = np.asarray(target_weights, dtype=np.float32).copy()
    if target.shape != (len(names),):
        raise ValueError("target_weights must align with names")
    leaves = [leaf.name for leaf in tree.iter_leaves()]
    if len(set(leaves)) != len(leaves) or set(leaves) != set(names):
        raise ValueError("Tree leaves must match names exactly")
    name_index = {name: index for index, name in enumerate(names)}
    rows = []
    lengths = []
    for node in tree.iter_descendants():
        branch_length = max(float(node.dist), 0.0)
        if branch_length <= 0:
            continue
        row = np.zeros(len(names), dtype=np.float32)
        row[[name_index[leaf.name] for leaf in node.iter_leaves()]] = 1.0
        rows.append(row)
        lengths.append(branch_length)
    matrix = np.asarray(rows, dtype=np.float32)
    branch_lengths = np.asarray(lengths, dtype=np.float32)
    target_probability = target / max(float(target.sum()), 1e-12)
    return TreeGeometry(
        descendant_matrix=matrix,
        branch_lengths=branch_lengths,
        target_edge_mass=matrix @ target_probability,
        target_weights=target,
        stratum_masks=_stratum_masks(target),
        target_neff=effective_size(target),
    )


def build_tree_geometries(
    rows: pd.DataFrame,
    families: dict[str, dict],
    rooting: str = "midpoint",
) -> dict[str, TreeGeometry]:
    geometries = {}
    for family_id, group in rows.groupby("FAM", sort=False):
        geometries[family_id] = build_tree_geometry(
            families[family_id]["APH"],
            group["sequence"].astype(str).tolist(),
            group["phylo_weight"].to_numpy(dtype=np.float32),
            rooting=rooting,
        )
    return geometries


class FamilyKernelStore:
    """Read-only pairwise embedding distances and robust family statistics."""

    def __init__(self, rows: pd.DataFrame, latent: np.ndarray) -> None:
        latent = np.asarray(latent, dtype=np.float32)
        if latent.ndim != 2 or len(latent) != len(rows):
            raise ValueError("latent must have one vector per row")
        self._distances: dict[str, np.ndarray] = {}
        self._statistics: dict[str, np.ndarray] = {}
        for family_id, group in rows.groupby("FAM", sort=False):
            index = group.index.to_numpy()
            values = latent[index]
            norms = np.linalg.norm(values, axis=1, keepdims=True)
            normalized = values / np.maximum(norms, 1e-8)
            distance = np.clip(1.0 - normalized @ normalized.T, 0.0, 2.0)
            np.fill_diagonal(distance, 0.0)
            if len(distance) > 1:
                off_diagonal = distance[np.triu_indices(len(distance), k=1)]
            else:
                off_diagonal = np.zeros(1, dtype=np.float32)
            quantiles = np.quantile(
                off_diagonal,
                [0.10, 0.25, 0.50, 0.75, 0.90],
            ).astype(np.float32)
            statistics = np.concatenate(
                [
                    quantiles,
                    np.asarray(
                        [
                            off_diagonal.mean(),
                            off_diagonal.std(),
                            math.log1p(len(distance)),
                        ],
                        dtype=np.float32,
                    ),
                ]
            )
            self._distances[family_id] = distance.astype(np.float16)
            self._statistics[family_id] = statistics

    def tensors(
        self,
        family_id: str,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        distance = torch.from_numpy(
            self._distances[family_id].astype(np.float32)
        ).to(device)
        statistics = torch.from_numpy(self._statistics[family_id]).to(device)
        return distance, statistics


class AdaptiveKernelWeighting(nn.Module):
    """Differentiable, family-adaptive analogue of sequence clustering."""

    def __init__(self, config: AdaptiveKernelConfig) -> None:
        super().__init__()
        self.config = config
        self.local_encoder = nn.Sequential(
            nn.Linear(config.input_dim, config.hidden_dim),
            nn.LayerNorm(config.hidden_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, config.local_dim),
            nn.LayerNorm(config.local_dim),
            nn.GELU(),
        )
        context_input_dim = 3 * config.local_dim + 8
        self.context_encoder = nn.Sequential(
            nn.Linear(context_input_dim, config.context_dim),
            nn.LayerNorm(config.context_dim),
            nn.GELU(),
            nn.Linear(config.context_dim, config.context_dim),
            nn.GELU(),
        )
        self.kernel_head = nn.Linear(config.context_dim, 6)
        self.correction_head = nn.Sequential(
            nn.Linear(config.local_dim + config.context_dim, config.local_dim),
            nn.GELU(),
            nn.Linear(config.local_dim, 1),
        )
        nn.init.zeros_(self.kernel_head.weight)
        with torch.no_grad():
            self.kernel_head.bias.copy_(
                torch.tensor([0.0, -2.0, -1.4, -0.8, 1.0, -2.0])
            )

    def forward(
        self,
        features: torch.Tensor,
        distances: torch.Tensor,
        family_statistics: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        if features.ndim != 2:
            raise ValueError("features must be [sequences, features]")
        if distances.shape != (len(features), len(features)):
            raise ValueError("distances must be a square family matrix")
        if family_statistics.shape != (8,):
            raise ValueError("family_statistics must contain eight values")
        local = self.local_encoder(features)
        mean = local.mean(dim=0)
        standard_deviation = torch.sqrt(
            (local - mean).square().mean(dim=0) + 1e-6
        )
        maximum = local.amax(dim=0)
        context = self.context_encoder(
            torch.cat([mean, standard_deviation, maximum, family_statistics])
        )
        raw = self.kernel_head(context)
        q10, q25, q50, q75, q90 = family_statistics[:5]
        interquartile = (q75 - q25).clamp_min(0.02)
        central_range = (q90 - q10).clamp_min(0.05)
        threshold = (q50 + torch.tanh(raw[0]) * central_range).clamp(0.0, 2.0)
        softness = (
            self.config.minimum_softness
            + F.softplus(raw[1]) * interquartile
        )
        alpha = 0.05 + 1.50 * torch.sigmoid(raw[2])
        bandwidth = (
            self.config.minimum_bandwidth
            + torch.sigmoid(raw[3]) * q90.clamp_min(0.05)
        )
        mixture = torch.sigmoid(raw[4])
        residual_scale = self.config.maximum_residual_scale * torch.sigmoid(raw[5])

        neighbor_density = torch.sigmoid(
            (threshold - distances) / softness.clamp_min(1e-5)
        ).sum(dim=1)
        radial_density = torch.exp(
            -distances / bandwidth.clamp_min(1e-5)
        ).sum(dim=1)
        density = (
            mixture * neighbor_density + (1.0 - mixture) * radial_density
        ).clamp_min(1e-6)
        base_logit = -alpha * torch.log(density)
        repeated_context = context.unsqueeze(0).expand(len(features), -1)
        correction = self.correction_head(
            torch.cat([local, repeated_context], dim=1)
        ).squeeze(-1)
        correction = correction - correction.mean()
        logits = base_logit + residual_scale * correction
        log_probability = F.log_softmax(logits, dim=0)
        probability = log_probability.exp()
        weight = len(features) * probability
        neff = 1.0 / probability.square().sum().clamp_min(1e-12)
        return {
            "weight": weight,
            "probability": probability,
            "log_probability": log_probability,
            "neff": neff,
            "threshold": threshold,
            "softness": softness,
            "alpha": alpha,
            "bandwidth": bandwidth,
            "mixture": mixture,
            "residual_scale": residual_scale,
            "correction": correction,
            "density": density,
        }


@dataclass(frozen=True)
class MultiScaleKernelConfig:
    input_dim: int
    hidden_dim: int = 128
    local_dim: int = 64
    context_dim: int = 64
    n_scales: int = 5
    dropout: float = 0.05
    minimum_scale: float = 0.005
    minimum_alpha: float = 0.15
    maximum_alpha: float = 3.0
    minimum_temperature: float = 0.50
    maximum_temperature: float = 3.0
    maximum_residual_scale: float = 0.75


class MultiScaleAdaptiveWeighting(nn.Module):
    """Per-sequence mixture of density estimates at several family scales.

    The previous adaptive model selects one family-wide neighbourhood rule.
    This model lets isolated, central and intermediate sequences use different
    distance scales while preserving permutation equivariance and normalization.
    """

    def __init__(self, config: MultiScaleKernelConfig) -> None:
        super().__init__()
        if config.n_scales != 5:
            raise ValueError("n_scales must match the five stored distance quantiles")
        self.config = config
        self.local_encoder = nn.Sequential(
            nn.Linear(config.input_dim, config.hidden_dim),
            nn.LayerNorm(config.hidden_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, config.local_dim),
            nn.LayerNorm(config.local_dim),
            nn.GELU(),
        )
        context_input_dim = 3 * config.local_dim + 8
        self.context_encoder = nn.Sequential(
            nn.Linear(context_input_dim, config.context_dim),
            nn.LayerNorm(config.context_dim),
            nn.GELU(),
            nn.Linear(config.context_dim, config.context_dim),
            nn.GELU(),
        )
        joint_dim = config.local_dim + config.context_dim
        self.scale_gate = nn.Linear(joint_dim, config.n_scales)
        self.local_alpha = nn.Linear(joint_dim, 1)
        self.correction_head = nn.Sequential(
            nn.Linear(joint_dim, config.local_dim),
            nn.GELU(),
            nn.Linear(config.local_dim, 1),
        )
        self.family_head = nn.Linear(config.context_dim, 2)
        nn.init.zeros_(self.scale_gate.weight)
        nn.init.zeros_(self.scale_gate.bias)
        nn.init.zeros_(self.local_alpha.weight)
        nn.init.constant_(self.local_alpha.bias, -0.85)
        nn.init.zeros_(self.family_head.weight)
        with torch.no_grad():
            self.family_head.bias.copy_(torch.tensor([-1.39, -2.0]))

    def forward(
        self,
        features: torch.Tensor,
        distances: torch.Tensor,
        family_statistics: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        if features.ndim != 2:
            raise ValueError("features must be [sequences, features]")
        if distances.shape != (len(features), len(features)):
            raise ValueError("distances must be a square family matrix")
        if family_statistics.shape != (8,):
            raise ValueError("family_statistics must contain eight values")
        local = self.local_encoder(features)
        mean = local.mean(dim=0)
        standard_deviation = torch.sqrt(
            (local - mean).square().mean(dim=0) + 1e-6
        )
        maximum = local.amax(dim=0)
        context = self.context_encoder(
            torch.cat([mean, standard_deviation, maximum, family_statistics])
        )
        repeated_context = context.unsqueeze(0).expand(len(features), -1)
        joint = torch.cat([local, repeated_context], dim=1)

        scales = family_statistics[:5].clamp_min(self.config.minimum_scale)
        densities = torch.exp(
            -distances.unsqueeze(-1) / scales.view(1, 1, -1)
        ).sum(dim=1).clamp_min(1e-6)
        scale_weights = torch.softmax(self.scale_gate(joint), dim=1)
        mixed_log_density = (scale_weights * torch.log(densities)).sum(dim=1)
        alpha = self.config.minimum_alpha + (
            self.config.maximum_alpha - self.config.minimum_alpha
        ) * torch.sigmoid(self.local_alpha(joint).squeeze(-1))
        base_logit = -alpha * mixed_log_density
        base_logit = base_logit - base_logit.mean()

        raw_temperature, raw_residual = self.family_head(context)
        temperature = self.config.minimum_temperature + (
            self.config.maximum_temperature - self.config.minimum_temperature
        ) * torch.sigmoid(raw_temperature)
        residual_scale = self.config.maximum_residual_scale * torch.sigmoid(
            raw_residual
        )
        correction = self.correction_head(joint).squeeze(-1)
        correction = correction - correction.mean()
        logits = temperature * base_logit + residual_scale * correction
        log_probability = F.log_softmax(logits, dim=0)
        probability = log_probability.exp()
        weight = len(features) * probability
        neff = 1.0 / probability.square().sum().clamp_min(1e-12)
        effective_scale = (scale_weights * scales.unsqueeze(0)).sum(dim=1)
        return {
            "weight": weight,
            "probability": probability,
            "log_probability": log_probability,
            "neff": neff,
            "correction": correction,
            "density": torch.exp(mixed_log_density),
            "alpha": alpha.mean(),
            "temperature": temperature,
            "residual_scale": residual_scale,
            "effective_scale": effective_scale.mean(),
            "scale_entropy": (
                -(scale_weights * torch.log(scale_weights.clamp_min(1e-8))).sum(dim=1)
            ).mean(),
        }


def tree_wasserstein_tensor(
    probability: torch.Tensor,
    geometry: TreeGeometry,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    matrix = torch.from_numpy(geometry.descendant_matrix).to(device)
    branch_lengths = torch.from_numpy(geometry.branch_lengths).to(device)
    target_mass = torch.from_numpy(geometry.target_edge_mass).to(device)
    predicted_mass = matrix @ probability
    numerator = (
        branch_lengths * torch.abs(predicted_mass - target_mass)
    ).sum()
    denominator = (
        branch_lengths * (predicted_mass + target_mass)
    ).sum().clamp_min(1e-12)
    return numerator, numerator / denominator


def tree_objective_loss(
    output: dict[str, torch.Tensor],
    geometry: TreeGeometry,
    objective: TreeObjective,
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, float]]:
    target = torch.from_numpy(geometry.target_weights).to(device)
    _, tree = tree_wasserstein_tensor(output["probability"], geometry, device)
    absolute = torch.abs(output["weight"] - target)
    mae = absolute.mean()
    stratum_values = []
    for mask in geometry.stratum_masks:
        tensor_mask = torch.from_numpy(mask).to(device)
        stratum_values.append(absolute[tensor_mask].mean())
    balanced_mae = torch.stack(stratum_values).mean()
    target_neff = torch.as_tensor(
        geometry.target_neff,
        dtype=output["neff"].dtype,
        device=device,
    )
    neff = torch.abs(
        torch.log(output["neff"].clamp_min(1.0) / target_neff.clamp_min(1.0))
    )
    correction = output["correction"].square().mean()
    total = (
        objective.tree_weight * tree
        + objective.mae_weight * mae
        + objective.balanced_mae_weight * balanced_mae
        + objective.neff_weight * neff
        + objective.correction_weight * correction
    )
    return total, {
        "total": float(total.detach().cpu()),
        "tree_wasserstein": float(tree.detach().cpu()),
        "mae": float(mae.detach().cpu()),
        "quantile_balanced_mae": float(balanced_mae.detach().cpu()),
        "log_neff_error": float(neff.detach().cpu()),
        "correction": float(correction.detach().cpu()),
    }


def robust_balancing_loss(
    output: dict[str, torch.Tensor],
    geometry: TreeGeometry,
    objective: RobustBalancingObjective,
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, float]]:
    target = torch.from_numpy(geometry.target_weights).to(device)
    target_probability = target / target.sum().clamp_min(1e-12)
    error = output["weight"] - target
    representation_rmse = torch.sqrt(
        (target_probability * error.square()).sum() + 1e-8
    )
    absolute = error.abs()
    stratum_values = [
        absolute[torch.from_numpy(mask).to(device)].mean()
        for mask in geometry.stratum_masks
    ]
    balanced_mae = torch.stack(stratum_values).mean()
    target_neff = torch.as_tensor(
        geometry.target_neff,
        dtype=output["neff"].dtype,
        device=device,
    )
    neff = torch.abs(
        torch.log(output["neff"].clamp_min(1.0) / target_neff.clamp_min(1.0))
    )
    matrix = torch.from_numpy(geometry.descendant_matrix).to(device)
    branch_lengths = torch.from_numpy(geometry.branch_lengths).to(device)
    target_mass = torch.from_numpy(geometry.target_edge_mass).to(device)
    predicted_mass = matrix @ output["probability"]
    z2 = torch.sqrt(
        (
            branch_lengths * (predicted_mass - target_mass).square()
        ).sum()
        / branch_lengths.sum().clamp_min(1e-12)
        + 1e-12
    )
    correction = output["correction"].square().mean()
    total = (
        objective.representation_rmse_weight * representation_rmse
        + objective.balanced_mae_weight * balanced_mae
        + objective.neff_weight * neff
        + objective.z2_weight * z2
        + objective.correction_weight * correction
    )
    return total, {
        "total": float(total.detach().cpu()),
        "representation_weighted_rmse": float(representation_rmse.detach().cpu()),
        "quantile_balanced_mae": float(balanced_mae.detach().cpu()),
        "log_neff_error": float(neff.detach().cpu()),
        "phylogenetic_z2": float(z2.detach().cpu()),
        "correction": float(correction.detach().cpu()),
    }


def selection_score(metrics: dict[str, float]) -> float:
    return float(
        metrics["normalized_tree_wasserstein"]
        + 0.05 * metrics["quantile_balanced_mae"]
        + 0.05 * metrics["log_neff_error"]
    )


def _forward_family(
    model: AdaptiveKernelWeighting,
    features: np.ndarray,
    index: np.ndarray,
    kernel_store: FamilyKernelStore,
    family_id: str,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    feature_tensor = torch.from_numpy(features[index]).to(
        device=device,
        dtype=torch.float32,
    )
    distances, statistics = kernel_store.tensors(family_id, device)
    return model(feature_tensor, distances, statistics)


@torch.inference_mode()
def evaluate_tree_model(
    model: AdaptiveKernelWeighting,
    rows: pd.DataFrame,
    features: np.ndarray,
    kernel_store: FamilyKernelStore,
    tree_geometries: dict[str, TreeGeometry],
    split: str,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    records = []
    for family_id, index in family_indices(rows, split).items():
        output = _forward_family(
            model,
            features,
            index,
            kernel_store,
            family_id,
            device,
        )
        geometry = tree_geometries[family_id]
        _, tree = tree_wasserstein_tensor(
            output["probability"],
            geometry,
            device,
        )
        prediction = output["weight"].cpu().numpy()
        target = geometry.target_weights
        records.append(
            {
                "normalized_tree_wasserstein": float(tree.cpu()),
                "mae": float(np.mean(np.abs(prediction - target))),
                "quantile_balanced_mae": (
                    quantile_balanced_absolute_error(target, prediction)[
                        "quantile_balanced_mae"
                    ]
                ),
                "log_neff_error": abs(
                    math.log(effective_size(prediction) / geometry.target_neff)
                ),
            }
        )
    frame = pd.DataFrame(records)
    return {column: float(frame[column].mean()) for column in frame}


def _train_epoch(
    model: AdaptiveKernelWeighting,
    rows: pd.DataFrame,
    features: np.ndarray,
    kernel_store: FamilyKernelStore,
    tree_geometries: dict[str, TreeGeometry],
    objective: TreeObjective,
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
        output = _forward_family(
            model,
            features,
            groups[family_id],
            kernel_store,
            family_id,
            device,
        )
        loss, components = tree_objective_loss(
            output,
            tree_geometries[family_id],
            objective,
            device,
        )
        (loss / config.accumulation_families).backward()
        if (
            position % config.accumulation_families == 0
            or position == len(order)
        ):
            nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
        for name, value in components.items():
            totals.setdefault(name, []).append(value)
    return {name: float(np.mean(values)) for name, values in totals.items()}


def train_tree_model(
    rows: pd.DataFrame,
    features: np.ndarray,
    kernel_store: FamilyKernelStore,
    tree_geometries: dict[str, TreeGeometry],
    model: AdaptiveKernelWeighting,
    objective: TreeObjective,
    config: TreeTrainingConfig,
    device: torch.device,
) -> dict:
    set_reproducible_seed(config.seed)
    model = model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=2,
        min_lr=1e-5,
    )
    rng = np.random.default_rng(config.seed)
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    best_score = math.inf
    best_metrics: dict[str, float] = {}
    stale = 0
    history = []
    started = time.perf_counter()
    for epoch in range(1, config.max_epochs + 1):
        train_metrics = _train_epoch(
            model,
            rows,
            features,
            kernel_store,
            tree_geometries,
            objective,
            config,
            optimizer,
            device,
            rng,
        )
        validation = evaluate_tree_model(
            model,
            rows,
            features,
            kernel_store,
            tree_geometries,
            "validation",
            device,
        )
        score = selection_score(validation)
        scheduler.step(score)
        history.append(
            {
                "epoch": epoch,
                "learning_rate": optimizer.param_groups[0]["lr"],
                "validation_selection_score": score,
                **{
                    f"validation_{name}": value
                    for name, value in validation.items()
                },
                **{
                    f"train_{name}": value
                    for name, value in train_metrics.items()
                },
            }
        )
        if score < best_score - config.min_delta:
            best_score = score
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            best_metrics = validation
            stale = 0
        else:
            stale += 1
        if epoch == 1 or epoch % 5 == 0:
            print(
                f"{objective.name} epoch {epoch}: "
                f"validation tree-W={validation['normalized_tree_wasserstein']:.4f}, "
                f"selection={score:.4f}, best={best_score:.4f}"
            )
        if stale >= config.patience:
            break
    model.load_state_dict(best_state)
    return {
        "model": model,
        "history": pd.DataFrame(history),
        "best_epoch": best_epoch,
        "best_score": best_score,
        "best_validation_metrics": best_metrics,
        "training_seconds": time.perf_counter() - started,
    }


def refit_tree_model(
    rows: pd.DataFrame,
    features: np.ndarray,
    kernel_store: FamilyKernelStore,
    tree_geometries: dict[str, TreeGeometry],
    model: AdaptiveKernelWeighting,
    objective: TreeObjective,
    config: TreeTrainingConfig,
    epochs: int,
    device: torch.device,
) -> dict:
    if epochs < 1:
        raise ValueError("epochs must be positive")
    set_reproducible_seed(config.seed)
    model = model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    rng = np.random.default_rng(config.seed)
    history = []
    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        metrics = _train_epoch(
            model,
            rows,
            features,
            kernel_store,
            tree_geometries,
            objective,
            config,
            optimizer,
            device,
            rng,
        )
        history.append(
            {"epoch": epoch, **{f"train_{k}": v for k, v in metrics.items()}}
        )
    return {
        "model": model,
        "history": pd.DataFrame(history),
        "training_seconds": time.perf_counter() - started,
    }


@torch.inference_mode()
def predict_tree_model(
    model: AdaptiveKernelWeighting,
    rows: pd.DataFrame,
    features: np.ndarray,
    kernel_store: FamilyKernelStore,
    split: str,
    device: torch.device,
    method_name: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    model.eval()
    parts = []
    diagnostics = []
    for family_id, index in family_indices(rows, split).items():
        started = time.perf_counter()
        output = _forward_family(
            model,
            features,
            index,
            kernel_store,
            family_id,
            device,
        )
        if device.type == "mps":
            torch.mps.synchronize()
        elapsed = time.perf_counter() - started
        part = rows.loc[
            index,
            ["FAM", "ANO", "sequence", "phylo_weight"],
        ].copy()
        part["prediction_weight"] = output["weight"].cpu().numpy()
        part["zero_probability"] = np.nan
        part["method_name"] = method_name
        parts.append(part)
        diagnostics.append(
            {
                "FAM": family_id,
                "ANO": len(index),
                "threshold": float(output["threshold"].cpu()),
                "softness": float(output["softness"].cpu()),
                "alpha": float(output["alpha"].cpu()),
                "bandwidth": float(output["bandwidth"].cpu()),
                "neighbor_mixture": float(output["mixture"].cpu()),
                "residual_scale": float(output["residual_scale"].cpu()),
                "predicted_neff": float(output["neff"].cpu()),
                "forward_seconds": elapsed,
            }
        )
    return pd.concat(parts, ignore_index=True), pd.DataFrame(diagnostics)
