from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import rankdata
from torch import nn
from torch.nn import functional as F

from analysis.deepsets_model import (
    family_indices,
    set_reproducible_seed,
)
from analysis.phylo_local import evaluate_prediction_frame
from analysis.sa_advanced_models import FamilyGraph


@dataclass(frozen=True)
class ResidueAwareConfig:
    static_dim: int
    projection_dim: int = 128
    attention_heads: int = 4
    hidden_dim: int = 256
    dropout: float = 0.10


@dataclass(frozen=True)
class ResidualGraphConfig:
    k: int = 10
    message_layers: int = 2
    hidden_dim: int = 256
    dropout: float = 0.10


@dataclass(frozen=True)
class ListwiseTrainingConfig:
    seed: int = 42
    max_epochs: int = 30
    patience: int = 6
    learning_rate: float = 5e-4
    weight_decay: float = 2e-4
    min_delta: float = 1e-4
    soft_rank_temperature: float = 0.25
    soft_rank_chunk_size: int = 512
    rank_weight: float = 1.0
    distribution_weight: float = 0.50
    weight_weight: float = 0.20
    neff_weight: float = 0.15
    zero_weight: float = 0.02
    correction_weight: float = 0.01
    selection_metric: str = "spearman"


class ProjectedResidueStore:
    """Read-only family store for projected last-layer residue embeddings."""

    def __init__(
        self,
        root: str | Path,
        rows: pd.DataFrame,
        projection_dim: int = 128,
    ) -> None:
        self.root = Path(root)
        self.family_dir = self.root / "families"
        self.projection_dim = int(projection_dim)
        self._offsets: dict[str, np.ndarray] = {}
        self._residue_paths: dict[str, Path] = {}
        for family_id, group in rows.groupby("FAM", sort=False):
            names_path = self.family_dir / f"{family_id}_names.csv"
            offsets_path = self.family_dir / f"{family_id}_offsets.npy"
            residues_path = (
                self.family_dir
                / f"{family_id}_projected_residues.npy"
            )
            summaries_path = self.family_dir / f"{family_id}_summaries.npy"
            for path in (
                names_path,
                offsets_path,
                residues_path,
                summaries_path,
            ):
                if not path.exists():
                    raise FileNotFoundError(path)
            names = (
                pd.read_csv(names_path)["sequence"].astype(str).tolist()
            )
            expected_names = group["sequence"].astype(str).tolist()
            if names != expected_names:
                raise AssertionError(
                    f"Residue cache names do not align for {family_id}"
                )
            offsets = np.load(offsets_path).astype(np.int64, copy=False)
            if (
                offsets.shape != (len(group) + 1,)
                or offsets[0] != 0
                or np.any(np.diff(offsets) <= 0)
            ):
                raise ValueError(f"Invalid offsets for {family_id}")
            residues = np.load(residues_path, mmap_mode="r")
            if residues.shape != (
                int(offsets[-1]),
                self.projection_dim,
            ):
                raise ValueError(f"Invalid projected residues for {family_id}")
            summaries = np.load(summaries_path, mmap_mode="r")
            if summaries.shape != (
                len(group),
                5 * self.projection_dim,
            ):
                raise ValueError(f"Invalid residue summaries for {family_id}")
            self._offsets[family_id] = offsets
            self._residue_paths[family_id] = residues_path

    def family_arrays(
        self,
        family_id: str,
    ) -> tuple[np.ndarray, np.ndarray]:
        residues = np.load(
            self._residue_paths[family_id],
            mmap_mode="r",
        )
        lengths = np.diff(self._offsets[family_id])
        return residues, lengths

    def family_tensors(
        self,
        family_id: str,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        residues, lengths = self.family_arrays(family_id)
        residue_tensor = torch.from_numpy(
            np.asarray(residues, dtype=np.float32)
        ).to(device)
        length_tensor = torch.from_numpy(
            np.asarray(lengths, dtype=np.int64)
        ).to(device)
        return residue_tensor, length_tensor


def _family_length_features(lengths: np.ndarray) -> np.ndarray:
    lengths = np.asarray(lengths, dtype=np.float32)
    median = float(np.median(lengths))
    scale = max(median, 1.0)
    relative = (lengths - median) / scale
    standard_deviation = max(float(lengths.std()), 1.0)
    percentile = rankdata(lengths, method="average") / len(lengths)
    return np.column_stack(
        [
            np.log1p(lengths),
            np.log(np.maximum(lengths, 1.0) / scale),
            relative,
            np.abs(relative),
            (lengths - lengths.mean()) / standard_deviation,
            percentile,
        ]
    ).astype(np.float32)


def residue_static_features_from_arrays(
    summaries: np.ndarray,
    lengths: np.ndarray,
    projection_dim: int = 128,
) -> np.ndarray:
    """Build one family's residue-aware features without filesystem I/O."""
    summaries = np.asarray(summaries, dtype=np.float32)
    lengths = np.asarray(lengths, dtype=np.int64)
    if summaries.shape != (len(lengths), 5 * projection_dim):
        raise ValueError("Residue summaries and lengths have incompatible shapes")
    if len(lengths) == 0 or np.any(lengths < 1):
        raise ValueError("Every sequence must have positive length")
    mean = summaries[:, :projection_dim]
    standard_deviation = summaries[:, projection_dim : 2 * projection_dim]
    segments = summaries[:, 2 * projection_dim :].reshape(
        len(lengths),
        3,
        projection_dim,
    )
    centered_summary = summaries - summaries.mean(axis=0, keepdims=True)
    internal_shape = np.concatenate(
        [
            standard_deviation,
            *(segments[:, position] - mean for position in range(3)),
        ],
        axis=1,
    )
    result = np.concatenate(
        [centered_summary, internal_shape, _family_length_features(lengths)],
        axis=1,
    ).astype(np.float32)
    if not np.isfinite(result).all():
        raise ValueError("Residue static features contain non-finite values")
    return result


def load_residue_static_features(
    rows: pd.DataFrame,
    store_root: str | Path,
    projection_dim: int = 128,
) -> np.ndarray:
    """Load leakage-free per-sequence residue summaries in row order."""
    store_root = Path(store_root)
    family_dir = store_root / "families"
    result = np.empty(
        (len(rows), 9 * projection_dim + 6),
        dtype=np.float32,
    )
    for family_id, group in rows.groupby("FAM", sort=False):
        index = group.index.to_numpy()
        names = (
            pd.read_csv(family_dir / f"{family_id}_names.csv")["sequence"]
            .astype(str)
            .tolist()
        )
        if names != group["sequence"].astype(str).tolist():
            raise AssertionError(
                f"Residue summary names do not align for {family_id}"
            )
        summaries = np.load(
            family_dir / f"{family_id}_summaries.npy"
        ).astype(np.float32)
        offsets = np.load(
            family_dir / f"{family_id}_offsets.npy"
        ).astype(np.int64)
        if summaries.shape != (len(group), 5 * projection_dim):
            raise ValueError(f"Invalid summary shape for {family_id}")
        result[index] = residue_static_features_from_arrays(
            summaries,
            np.diff(offsets),
            projection_dim,
        )
    if not np.isfinite(result).all():
        raise ValueError("Residue static features contain non-finite values")
    return result


def target_family_ranks(rows: pd.DataFrame) -> np.ndarray:
    ranks = np.empty(len(rows), dtype=np.float32)
    for _, group in rows.groupby("FAM", sort=False):
        index = group.index.to_numpy()
        ranks[index] = rankdata(
            group["phylo_weight"].to_numpy(dtype=np.float64),
            method="average",
        ).astype(np.float32)
    return ranks


def soft_rank(
    values: torch.Tensor,
    temperature: float = 0.25,
    chunk_size: int = 512,
) -> torch.Tensor:
    """Pairwise differentiable ranks with bounded peak memory."""
    if values.ndim != 1:
        raise ValueError("values must be one-dimensional")
    if temperature <= 0 or chunk_size < 1:
        raise ValueError("temperature and chunk_size must be positive")
    if len(values) < 2:
        return torch.ones_like(values)
    normalized = (
        values - values.mean()
    ) / values.std(unbiased=False).clamp_min(1e-6)
    parts = []
    for start in range(0, len(values), chunk_size):
        stop = min(start + chunk_size, len(values))
        difference = (
            normalized[start:stop, None] - normalized[None, :]
        ) / temperature
        parts.append(1.0 + torch.sigmoid(difference).sum(dim=1))
    return torch.cat(parts)


def soft_spearman_loss(
    values: torch.Tensor,
    target_rank: torch.Tensor,
    temperature: float = 0.25,
    chunk_size: int = 512,
) -> torch.Tensor:
    if values.shape != target_rank.shape:
        raise ValueError("values and target_rank must have the same shape")
    predicted_rank = soft_rank(values, temperature, chunk_size)
    predicted_centered = predicted_rank - predicted_rank.mean()
    target_centered = target_rank - target_rank.mean()
    denominator = (
        predicted_centered.square().sum().sqrt()
        * target_centered.square().sum().sqrt()
    ).clamp_min(1e-8)
    correlation = (
        predicted_centered * target_centered
    ).sum() / denominator
    return 1.0 - correlation


class ResidueAttentionPool(nn.Module):
    """Four learned content queries over all residues of each sequence."""

    def __init__(self, projection_dim: int = 128, heads: int = 4):
        super().__init__()
        if projection_dim < 1 or heads < 1:
            raise ValueError("projection_dim and heads must be positive")
        self.projection_dim = projection_dim
        self.heads = heads
        self.queries = nn.Parameter(
            torch.empty(heads, projection_dim)
        )
        nn.init.normal_(
            self.queries,
            mean=0.0,
            std=1.0 / math.sqrt(projection_dim),
        )
        self.norms = nn.ModuleList(
            [nn.LayerNorm(projection_dim) for _ in range(heads)]
        )

    def forward(
        self,
        residues: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        if residues.ndim != 2:
            raise ValueError("residues must have shape [tokens, channels]")
        if (
            lengths.ndim != 1
            or int(lengths.sum()) != len(residues)
            or (lengths <= 0).any()
        ):
            raise ValueError("lengths must partition all residue rows")
        if residues.shape[1] != self.projection_dim:
            raise ValueError("Unexpected projected residue dimension")
        scores = (
            residues @ self.queries.transpose(0, 1)
        ) / math.sqrt(self.projection_dim)
        sequence_index = torch.repeat_interleave(
            torch.arange(
                len(lengths),
                device=residues.device,
            ),
            lengths,
        )
        expanded_index = sequence_index[:, None].expand(-1, self.heads)
        maxima = torch.full(
            (len(lengths), self.heads),
            float("-inf"),
            dtype=scores.dtype,
            device=scores.device,
        )
        maxima.scatter_reduce_(
            0,
            expanded_index,
            scores,
            reduce="amax",
            include_self=True,
        )
        unnormalized = torch.exp(scores - maxima[sequence_index])
        denominators = torch.zeros(
            (len(lengths), self.heads),
            dtype=scores.dtype,
            device=scores.device,
        )
        denominators.index_add_(0, sequence_index, unnormalized)
        denominators = denominators.clamp_min(1e-8)
        weights = unnormalized / denominators[sequence_index]
        pooled_heads = []
        for head, norm in enumerate(self.norms):
            pooled = torch.zeros(
                (len(lengths), self.projection_dim),
                dtype=residues.dtype,
                device=residues.device,
            )
            pooled.index_add_(
                0,
                sequence_index,
                residues * weights[:, head, None],
            )
            pooled_heads.append(norm(pooled))
        pooled = torch.stack(pooled_heads, dim=1)
        pooled = pooled - pooled.mean(dim=0, keepdim=True)
        return pooled.flatten(start_dim=1)


def _calibrated_output(
    score: torch.Tensor,
    zero_logit: torch.Tensor,
    temperature: torch.Tensor,
) -> dict[str, torch.Tensor]:
    temperature = temperature.reshape(()).clamp_min(0.15)
    log_nonzero_probability = F.logsigmoid(-zero_logit)
    calibrated_logit = score / temperature + log_nonzero_probability
    log_probability = F.log_softmax(calibrated_logit, dim=0)
    probability = log_probability.exp()
    weight = len(score) * probability
    neff = 1.0 / probability.square().sum().clamp_min(1e-12)
    return {
        "weight": weight,
        "score": score,
        "zero_logit": zero_logit,
        "temperature": temperature,
        "log_probability": log_probability,
        "probability": probability,
        "neff": neff,
    }


class ResidueAwareMLP(nn.Module):
    def __init__(self, config: ResidueAwareConfig):
        super().__init__()
        self.config = config
        self.attention_pool = ResidueAttentionPool(
            config.projection_dim,
            config.attention_heads,
        )
        input_dim = (
            config.static_dim
            + config.projection_dim * config.attention_heads
        )
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, config.hidden_dim),
            nn.LayerNorm(config.hidden_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
        )
        self.score_head = nn.Sequential(
            nn.Linear(config.hidden_dim, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )
        self.zero_head = nn.Sequential(
            nn.Linear(config.hidden_dim, 96),
            nn.GELU(),
            nn.Linear(96, 1),
        )
        self.temperature_head = nn.Sequential(
            nn.Linear(2 * config.hidden_dim + 1, 96),
            nn.GELU(),
            nn.Linear(96, 1),
        )

    def forward(
        self,
        static_features: torch.Tensor,
        residues: torch.Tensor,
        lengths: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        if static_features.ndim != 2:
            raise ValueError("static_features must be [sequences, features]")
        if len(static_features) != len(lengths):
            raise ValueError("One residue segment is required per sequence")
        attention = self.attention_pool(residues, lengths)
        hidden = self.encoder(
            torch.cat([static_features, attention], dim=1)
        )
        log_size = torch.log1p(
            torch.as_tensor(
                len(hidden),
                dtype=hidden.dtype,
                device=hidden.device,
            )
        ).reshape(1)
        context = torch.cat(
            [hidden.mean(dim=0), hidden.amax(dim=0), log_size]
        )
        temperature = 0.15 + F.softplus(
            self.temperature_head(context).squeeze()
        )
        output = _calibrated_output(
            self.score_head(hidden).squeeze(-1),
            self.zero_head(hidden).squeeze(-1),
            temperature,
        )
        output["node_hidden"] = hidden
        output["attention_features"] = attention
        return output


class ResidueResidualGraph(nn.Module):
    """Frozen residue MLP plus a small learned graph correction to its score."""

    def __init__(
        self,
        base_model: ResidueAwareMLP,
        config: ResidualGraphConfig,
    ) -> None:
        super().__init__()
        if base_model.config.hidden_dim != config.hidden_dim:
            raise ValueError("Base and graph hidden dimensions must match")
        self.base_model = copy.deepcopy(base_model)
        for parameter in self.base_model.parameters():
            parameter.requires_grad_(False)
        self.config = config
        self.message_mlps = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(config.hidden_dim + 3, config.hidden_dim),
                    nn.GELU(),
                    nn.Linear(config.hidden_dim, config.hidden_dim),
                    nn.GELU(),
                )
                for _ in range(config.message_layers)
            ]
        )
        self.update_mlps = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(3 * config.hidden_dim, config.hidden_dim),
                    nn.LayerNorm(config.hidden_dim),
                    nn.GELU(),
                    nn.Dropout(config.dropout),
                )
                for _ in range(config.message_layers)
            ]
        )
        self.norms = nn.ModuleList(
            [nn.LayerNorm(config.hidden_dim) for _ in range(config.message_layers)]
        )
        self.correction_head = nn.Sequential(
            nn.Linear(config.hidden_dim, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )
        self.correction_scale_raw = nn.Parameter(torch.tensor(-2.0))

    def train(self, mode: bool = True):
        super().train(mode)
        self.base_model.eval()
        return self

    def forward(
        self,
        static_features: torch.Tensor,
        residues: torch.Tensor,
        lengths: torch.Tensor,
        neighbors: torch.Tensor,
        edge_features: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        if neighbors.shape != edge_features.shape[:2]:
            raise ValueError("Neighbor and edge shapes must align")
        with torch.no_grad():
            base = self.base_model(
                static_features,
                residues,
                lengths,
            )
        hidden = base["node_hidden"].detach()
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
            update = update_mlp(
                torch.cat(
                    [
                        hidden,
                        message.mean(dim=1),
                        message.amax(dim=1),
                    ],
                    dim=-1,
                )
            )
            hidden = norm(hidden + update)
        correction = self.correction_head(hidden).squeeze(-1)
        correction = correction - correction.mean()
        correction_scale = torch.sigmoid(self.correction_scale_raw)
        correction = correction_scale * correction
        output = _calibrated_output(
            base["score"] + correction,
            base["zero_logit"],
            base["temperature"],
        )
        output["node_hidden"] = hidden
        output["score_correction"] = correction
        output["correction_scale"] = correction_scale
        return output


def listwise_family_loss(
    output: dict[str, torch.Tensor],
    target: torch.Tensor,
    target_rank: torch.Tensor,
    config: ListwiseTrainingConfig,
) -> tuple[torch.Tensor, dict[str, float]]:
    target = target.clamp_min(0.0)
    target_probability = target / target.sum().clamp_min(1e-12)
    ranking = soft_spearman_loss(
        output["log_probability"],
        target_rank,
        config.soft_rank_temperature,
        config.soft_rank_chunk_size,
    )
    midpoint = 0.5 * (output["probability"] + target_probability)
    predicted_term = output["probability"] * (
        output["log_probability"] - torch.log(midpoint.clamp_min(1e-12))
    )
    target_term = torch.where(
        target_probability > 0,
        target_probability
        * (
            torch.log(target_probability.clamp_min(1e-12))
            - torch.log(midpoint.clamp_min(1e-12))
        ),
        torch.zeros_like(target_probability),
    )
    distribution = 0.5 * (
        predicted_term.sum() + target_term.sum()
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
    correction = output.get("score_correction")
    correction_loss = (
        correction.square().mean()
        if correction is not None
        else output["score"].sum() * 0.0
    )
    total = (
        config.rank_weight * ranking
        + config.distribution_weight * distribution
        + config.weight_weight * weight_loss
        + config.neff_weight * neff_loss
        + config.zero_weight * zero_loss
        + config.correction_weight * correction_loss
    )
    components = {
        "total": float(total.detach().cpu()),
        "ranking": float(ranking.detach().cpu()),
        "distribution": float(distribution.detach().cpu()),
        "weight": float(weight_loss.detach().cpu()),
        "neff": float(neff_loss.detach().cpu()),
        "zero": float(zero_loss.detach().cpu()),
        "correction": float(correction_loss.detach().cpu()),
    }
    return total, components


def _forward_family(
    model: nn.Module,
    static_features: np.ndarray,
    index: np.ndarray,
    store: ProjectedResidueStore,
    family_id: str,
    device: torch.device,
    graph: FamilyGraph | None = None,
) -> dict[str, torch.Tensor]:
    static = torch.from_numpy(static_features[index]).to(
        device=device,
        dtype=torch.float32,
    )
    residues, lengths = store.family_tensors(family_id, device)
    if graph is None:
        return model(static, residues, lengths)
    neighbors = torch.from_numpy(graph.neighbors).to(
        device=device,
        dtype=torch.long,
    )
    edge_features = torch.from_numpy(graph.edge_features).to(
        device=device,
        dtype=torch.float32,
    )
    return model(
        static,
        residues,
        lengths,
        neighbors,
        edge_features,
    )


@torch.inference_mode()
def predict_residue_model(
    model: nn.Module,
    static_features: np.ndarray,
    rows: pd.DataFrame,
    store: ProjectedResidueStore,
    split: str,
    device: torch.device,
    method_name: str,
    graphs: dict[str, FamilyGraph] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    model.eval()
    parts = []
    runtime_rows = []
    for family_id, index in family_indices(rows, split).items():
        started = time.perf_counter()
        output = _forward_family(
            model,
            static_features,
            index,
            store,
            family_id,
            device,
            None if graphs is None else graphs[family_id],
        )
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
                "predictor_seconds_with_residue_cache_read": elapsed,
                "correction_scale": (
                    float(output["correction_scale"].cpu())
                    if "correction_scale" in output
                    else np.nan
                ),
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


def _train_epoch(
    model: nn.Module,
    rows: pd.DataFrame,
    static_features: np.ndarray,
    target_ranks: np.ndarray,
    store: ProjectedResidueStore,
    config: ListwiseTrainingConfig,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    rng: np.random.Generator,
    graphs: dict[str, FamilyGraph] | None,
) -> dict[str, float]:
    model.train()
    groups = family_indices(rows, "train")
    order = list(groups)
    rng.shuffle(order)
    totals: dict[str, list[float]] = {}
    for family_id in order:
        index = groups[family_id]
        optimizer.zero_grad(set_to_none=True)
        output = _forward_family(
            model,
            static_features,
            index,
            store,
            family_id,
            device,
            None if graphs is None else graphs[family_id],
        )
        target = torch.from_numpy(
            rows.loc[index, "phylo_weight"].to_numpy(dtype=np.float32)
        ).to(device)
        target_rank = torch.from_numpy(target_ranks[index]).to(device)
        loss, components = listwise_family_loss(
            output,
            target,
            target_rank,
            config,
        )
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        for name, value in components.items():
            totals.setdefault(name, []).append(value)
    return {
        name: float(np.mean(values))
        for name, values in totals.items()
    }


def train_residue_model(
    rows: pd.DataFrame,
    static_features: np.ndarray,
    target_ranks: np.ndarray,
    store: ProjectedResidueStore,
    model: nn.Module,
    config: ListwiseTrainingConfig,
    device: torch.device,
    method_name: str,
    graphs: dict[str, FamilyGraph] | None = None,
) -> dict:
    if config.selection_metric not in {
        "spearman",
        "mae",
        "rmse",
        "neff_err",
        "js",
    }:
        raise ValueError(
            f"Unsupported selection metric: {config.selection_metric}"
        )
    minimize = config.selection_metric in {
        "mae",
        "rmse",
        "neff_err",
        "js",
    }
    set_reproducible_seed(config.seed)
    model = model.to(device)
    parameters = [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]
    optimizer = torch.optim.AdamW(
        parameters,
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min" if minimize else "max",
        factor=0.5,
        patience=3,
        min_lr=1e-5,
    )
    rng = np.random.default_rng(config.seed)
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    best_score = math.inf if minimize else -math.inf
    best_validation_metrics: dict[str, float] = {}
    stale = 0
    history = []
    started = time.perf_counter()
    for epoch in range(1, config.max_epochs + 1):
        components = _train_epoch(
            model,
            rows,
            static_features,
            target_ranks,
            store,
            config,
            optimizer,
            device,
            rng,
            graphs,
        )
        _, validation = predict_residue_model(
            model,
            static_features,
            rows,
            store,
            "validation",
            device,
            method_name,
            graphs,
        )
        validation_metrics = {
            metric: float(validation[metric].mean())
            for metric in (
                "spearman",
                "mae",
                "rmse",
                "neff_err",
                "js",
            )
        }
        score = validation_metrics[config.selection_metric]
        scheduler.step(score)
        record = {
            "epoch": epoch,
            "learning_rate": optimizer.param_groups[0]["lr"],
            **{
                f"validation_{metric}": value
                for metric, value in validation_metrics.items()
            },
        }
        record.update(
            {f"train_{name}": value for name, value in components.items()}
        )
        history.append(record)
        improved = (
            score < best_score - config.min_delta
            if minimize
            else score > best_score + config.min_delta
        )
        if improved:
            best_score = score
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            best_validation_metrics = validation_metrics
            stale = 0
        else:
            stale += 1
        if epoch == 1 or epoch % 5 == 0:
            print(
                f"{method_name} epoch {epoch}: "
                f"validation {config.selection_metric}={score:.4f}, "
                f"best={best_score:.4f}"
            )
        if stale >= config.patience:
            break
    model.load_state_dict(best_state)
    return {
        "model": model,
        "history": pd.DataFrame(history),
        "best_epoch": best_epoch,
        "best_validation_metric": best_score,
        "best_validation_metrics": best_validation_metrics,
        "best_validation_spearman": best_validation_metrics.get(
            "spearman",
            math.nan,
        ),
        "best_validation_mae": best_validation_metrics.get(
            "mae",
            math.nan,
        ),
        "training_seconds": time.perf_counter() - started,
    }


def refit_residue_model(
    rows: pd.DataFrame,
    static_features: np.ndarray,
    target_ranks: np.ndarray,
    store: ProjectedResidueStore,
    model: nn.Module,
    config: ListwiseTrainingConfig,
    epochs: int,
    device: torch.device,
    graphs: dict[str, FamilyGraph] | None = None,
) -> dict:
    if epochs < 1:
        raise ValueError("epochs must be positive")
    set_reproducible_seed(config.seed)
    model = model.to(device)
    optimizer = torch.optim.AdamW(
        [
            parameter
            for parameter in model.parameters()
            if parameter.requires_grad
        ],
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    rng = np.random.default_rng(config.seed)
    history = []
    started = time.perf_counter()
    for epoch in range(1, epochs + 1):
        components = _train_epoch(
            model,
            rows,
            static_features,
            target_ranks,
            store,
            config,
            optimizer,
            device,
            rng,
            graphs,
        )
        history.append(
            {
                "epoch": epoch,
                **{
                    f"train_{name}": value
                    for name, value in components.items()
                },
            }
        )
    return {
        "model": model,
        "history": pd.DataFrame(history),
        "training_seconds": time.perf_counter() - started,
    }


def ensemble_seed_predictions(
    predictions: pd.DataFrame,
    ensemble_method_name: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    required = {
        "seed",
        "FAM",
        "ANO",
        "sequence",
        "phylo_weight",
        "prediction_weight",
    }
    missing = required - set(predictions)
    if missing:
        raise ValueError(f"Missing prediction columns: {sorted(missing)}")
    counts = predictions.groupby(["FAM", "sequence"])["seed"].nunique()
    if counts.nunique() != 1:
        raise AssertionError("Every sequence must have the same seed count")
    result = (
        predictions.groupby(
            ["FAM", "ANO", "sequence"],
            as_index=False,
            sort=False,
        )
        .agg(
            phylo_weight=("phylo_weight", "first"),
            prediction_weight=("prediction_weight", "mean"),
            zero_probability=("zero_probability", "mean"),
        )
    )
    result["method_name"] = ensemble_method_name
    evaluation = evaluate_prediction_frame(
        result,
        result["prediction_weight"].to_numpy(),
        ensemble_method_name,
    )
    return result, evaluation
