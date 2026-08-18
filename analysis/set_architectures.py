from __future__ import annotations

import copy
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from analysis.deepsets_model import (
    DeepSetsConfig,
    FamilyDeepSets,
    TrainingConfig,
    family_indices,
    family_loss,
    set_reproducible_seed,
)
from analysis.phylo_local import evaluate_prediction_frame


CONTEXTUAL_METHOD = "sa_centered_pca_contextual_deepsets"
GATED_METHOD = "sa_centered_pca_gated_deepsets"
ATTENTION_METHOD = "sa_centered_pca_induced_attention"
SELECTED_METHOD = "sa_centered_pca_inner_selected_architecture"


@dataclass(frozen=True)
class ArchitectureSpec:
    method_name: str
    kind: str
    hidden_dim: int = 256
    set_dim: int = 192
    context_dim: int = 192
    dropout: float = 0.10
    attention_heads: int = 4
    attention_slots: int = 8


ARCHITECTURE_SPECS = (
    ArchitectureSpec(
        method_name=CONTEXTUAL_METHOD,
        kind="contextual_deepsets",
    ),
    ArchitectureSpec(
        method_name=GATED_METHOD,
        kind="gated_deepsets",
    ),
    ArchitectureSpec(
        method_name=ATTENTION_METHOD,
        kind="induced_attention",
        hidden_dim=224,
        set_dim=160,
        context_dim=160,
        attention_heads=4,
        attention_slots=8,
    ),
)


def _calibrated_output(
    score: torch.Tensor,
    zero_logit: torch.Tensor,
    temperature_raw: torch.Tensor,
) -> dict[str, torch.Tensor]:
    temperature = 0.15 + F.softplus(temperature_raw.squeeze())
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


class GatedDeepSets(nn.Module):
    """DeepSets with family context applied through feature-wise modulation."""

    def __init__(self, input_dim: int, spec: ArchitectureSpec):
        super().__init__()
        self.input_dim = input_dim
        self.spec = spec
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, spec.hidden_dim),
            nn.LayerNorm(spec.hidden_dim),
            nn.GELU(),
            nn.Dropout(spec.dropout),
            nn.Linear(spec.hidden_dim, spec.set_dim),
            nn.GELU(),
        )
        pooled_dim = 3 * spec.set_dim + 1
        self.context_encoder = nn.Sequential(
            nn.Linear(pooled_dim, spec.context_dim),
            nn.LayerNorm(spec.context_dim),
            nn.GELU(),
            nn.Linear(spec.context_dim, spec.context_dim),
            nn.GELU(),
        )
        self.film = nn.Linear(spec.context_dim, 2 * spec.set_dim)
        self.refined_norm = nn.LayerNorm(spec.set_dim)
        decoder_dim = spec.set_dim + spec.context_dim
        self.score_head = nn.Sequential(
            nn.Linear(decoder_dim, spec.hidden_dim),
            nn.LayerNorm(spec.hidden_dim),
            nn.GELU(),
            nn.Dropout(spec.dropout),
            nn.Linear(spec.hidden_dim, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )
        self.zero_head = nn.Sequential(
            nn.Linear(decoder_dim, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )
        self.temperature_head = nn.Sequential(
            nn.Linear(spec.context_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def forward(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        if features.ndim != 2:
            raise ValueError("features must have shape [family_size, feature_dim]")
        encoded = self.encoder(features)
        mean = encoded.mean(dim=0)
        variance = (encoded - mean).square().mean(dim=0)
        maximum = encoded.amax(dim=0)
        log_size = torch.log1p(
            torch.as_tensor(
                features.shape[0],
                dtype=features.dtype,
                device=features.device,
            )
        ).reshape(1)
        pooled = torch.cat(
            [mean, torch.sqrt(variance + 1e-6), maximum, log_size]
        )
        context = self.context_encoder(pooled)
        gamma, beta = self.film(context).chunk(2)
        refined = self.refined_norm(
            encoded * (1.0 + 0.5 * torch.tanh(gamma)) + beta
        )
        repeated = context.unsqueeze(0).expand(len(features), -1)
        decoded = torch.cat([refined, repeated], dim=1)
        score = self.score_head(decoded).squeeze(-1)
        zero_logit = self.zero_head(decoded).squeeze(-1)
        return _calibrated_output(
            score,
            zero_logit,
            self.temperature_head(context),
        )


class InducedSetAttention(nn.Module):
    """Linear-in-family-size attention through a small learned slot set."""

    def __init__(self, input_dim: int, spec: ArchitectureSpec):
        super().__init__()
        if spec.set_dim % spec.attention_heads:
            raise ValueError("set_dim must be divisible by attention_heads")
        self.input_dim = input_dim
        self.spec = spec
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, spec.hidden_dim),
            nn.LayerNorm(spec.hidden_dim),
            nn.GELU(),
            nn.Dropout(spec.dropout),
            nn.Linear(spec.hidden_dim, spec.set_dim),
            nn.GELU(),
        )
        self.slot_queries = nn.Parameter(
            torch.randn(spec.attention_slots, spec.set_dim) * 0.02
        )
        self.pool_attention = nn.MultiheadAttention(
            spec.set_dim,
            spec.attention_heads,
            dropout=spec.dropout,
            batch_first=True,
        )
        self.broadcast_attention = nn.MultiheadAttention(
            spec.set_dim,
            spec.attention_heads,
            dropout=spec.dropout,
            batch_first=True,
        )
        self.slot_norm = nn.LayerNorm(spec.set_dim)
        self.sequence_norm = nn.LayerNorm(spec.set_dim)
        self.context_encoder = nn.Sequential(
            nn.Linear(2 * spec.set_dim + 1, spec.context_dim),
            nn.LayerNorm(spec.context_dim),
            nn.GELU(),
            nn.Linear(spec.context_dim, spec.context_dim),
            nn.GELU(),
        )
        decoder_dim = spec.set_dim + spec.context_dim
        self.score_head = nn.Sequential(
            nn.Linear(decoder_dim, spec.hidden_dim),
            nn.LayerNorm(spec.hidden_dim),
            nn.GELU(),
            nn.Dropout(spec.dropout),
            nn.Linear(spec.hidden_dim, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )
        self.zero_head = nn.Sequential(
            nn.Linear(decoder_dim, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )
        self.temperature_head = nn.Sequential(
            nn.Linear(spec.context_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def forward(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        if features.ndim != 2:
            raise ValueError("features must have shape [family_size, feature_dim]")
        encoded = self.encoder(features).unsqueeze(0)
        query = self.slot_queries.unsqueeze(0)
        pooled, _ = self.pool_attention(
            query,
            encoded,
            encoded,
            need_weights=False,
        )
        slots = self.slot_norm(pooled + query)
        broadcast, _ = self.broadcast_attention(
            encoded,
            slots,
            slots,
            need_weights=False,
        )
        refined = self.sequence_norm(encoded + broadcast).squeeze(0)
        log_size = torch.log1p(
            torch.as_tensor(
                features.shape[0],
                dtype=features.dtype,
                device=features.device,
            )
        ).reshape(1)
        context_input = torch.cat(
            [
                slots.mean(dim=1).squeeze(0),
                slots.amax(dim=1).squeeze(0),
                log_size,
            ]
        )
        context = self.context_encoder(context_input)
        repeated = context.unsqueeze(0).expand(len(features), -1)
        decoded = torch.cat([refined, repeated], dim=1)
        score = self.score_head(decoded).squeeze(-1)
        zero_logit = self.zero_head(decoded).squeeze(-1)
        return _calibrated_output(
            score,
            zero_logit,
            self.temperature_head(context),
        )


def build_architecture(
    input_dim: int,
    spec: ArchitectureSpec,
) -> nn.Module:
    if spec.kind == "contextual_deepsets":
        return FamilyDeepSets(
            DeepSetsConfig(
                input_dim=input_dim,
                hidden_dim=spec.hidden_dim,
                set_dim=spec.set_dim,
                context_dim=spec.context_dim,
                dropout=spec.dropout,
                contextual=True,
            )
        )
    if spec.kind == "gated_deepsets":
        return GatedDeepSets(input_dim, spec)
    if spec.kind == "induced_attention":
        return InducedSetAttention(input_dim, spec)
    raise KeyError(spec.kind)


@torch.inference_mode()
def predict_architecture(
    model: nn.Module,
    standardized_features: np.ndarray,
    rows: pd.DataFrame,
    split: str,
    device: torch.device,
    method_name: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    model.eval()
    predictions = []
    family_meta = []
    for family_id, index in family_indices(rows, split).items():
        tensor = torch.from_numpy(
            standardized_features[index]
        ).to(device=device, dtype=torch.float32)
        started = time.perf_counter()
        output = model(tensor)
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
        predictions.append(part)
        family_meta.append(
            {
                "FAM": family_id,
                "ANO": len(index),
                "temperature": float(output["temperature"].cpu()),
                "predicted_neff": float(output["neff"].cpu()),
                "forward_seconds_single": elapsed,
            }
        )
    prediction_frame = pd.concat(predictions, ignore_index=True)
    evaluation = evaluate_prediction_frame(
        prediction_frame,
        prediction_frame["prediction_weight"].to_numpy(),
        method_name,
    )
    evaluation = evaluation.merge(
        pd.DataFrame(family_meta),
        on=["FAM", "ANO"],
        how="left",
    )
    return prediction_frame, evaluation


def train_architecture(
    rows: pd.DataFrame,
    standardized_features: np.ndarray,
    spec: ArchitectureSpec,
    training_config: TrainingConfig,
    device: torch.device,
) -> dict:
    set_reproducible_seed(int(training_config.seed))
    model = build_architecture(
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
    train_groups = family_indices(rows, "train")
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = 0
    best_score = -math.inf
    stale_epochs = 0
    history = []
    rng = np.random.default_rng(training_config.seed)
    started = time.perf_counter()

    for epoch in range(1, training_config.max_epochs + 1):
        model.train()
        order = list(train_groups)
        rng.shuffle(order)
        pending_losses = []
        component_totals: dict[str, list[float]] = {}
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

        _, validation = predict_architecture(
            model,
            standardized_features,
            rows,
            "validation",
            device,
            spec.method_name,
        )
        score = float(validation["spearman"].mean())
        scheduler.step(score)
        record = {
            "epoch": epoch,
            "validation_spearman": score,
            "learning_rate": optimizer.param_groups[0]["lr"],
        }
        for name, values in component_totals.items():
            record[f"train_{name}"] = float(np.mean(values))
        history.append(record)
        if score > best_score + training_config.min_delta:
            best_score = score
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
        if epoch == 1 or epoch % 5 == 0:
            print(
                f"{spec.method_name} epoch {epoch}: "
                f"validation Spearman={score:.4f}, best={best_score:.4f}"
            )
        if stale_epochs >= training_config.patience:
            print(f"{spec.method_name}: early stop at epoch {epoch}")
            break

    model.load_state_dict(best_state)
    return {
        "model": model,
        "history": pd.DataFrame(history),
        "best_epoch": best_epoch,
        "best_validation_spearman": best_score,
        "training_seconds": time.perf_counter() - started,
    }


def refit_architecture(
    rows: pd.DataFrame,
    standardized_features: np.ndarray,
    spec: ArchitectureSpec,
    training_config: TrainingConfig,
    epochs: int,
    device: torch.device,
) -> dict:
    if epochs < 1:
        raise ValueError("epochs must be positive")
    set_reproducible_seed(int(training_config.seed))
    model = build_architecture(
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
        pending_losses = []
        component_totals: dict[str, list[float]] = {}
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
    return {
        "model": model,
        "history": pd.DataFrame(history),
        "training_seconds": time.perf_counter() - started,
    }


def save_architecture_checkpoint(
    path: str | Path,
    result: dict,
    spec: ArchitectureSpec,
    training_config: TrainingConfig,
    feature_mean: np.ndarray,
    feature_scale: np.ndarray,
    selected_epochs: int,
    outer_fold: int,
) -> None:
    torch.save(
        {
            "state_dict": result["model"].cpu().state_dict(),
            "architecture_spec": asdict(spec),
            "input_dim": len(feature_mean),
            "training_config": asdict(training_config),
            "feature_mean": feature_mean,
            "feature_scale": feature_scale,
            "best_epoch": selected_epochs,
            "outer_fold": outer_fold,
            "nested_cv_checkpoint": True,
            "teacher_required_at_inference": False,
        },
        Path(path),
    )


def load_architecture_checkpoint(
    path: str | Path,
    device_name: str = "cpu",
) -> tuple[nn.Module, np.ndarray, np.ndarray, dict]:
    checkpoint = torch.load(
        Path(path),
        map_location=device_name,
        weights_only=False,
    )
    spec = ArchitectureSpec(**checkpoint["architecture_spec"])
    model = build_architecture(
        int(checkpoint["input_dim"]),
        spec,
    ).to(device_name)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return (
        model,
        np.asarray(checkpoint["feature_mean"], dtype=np.float32),
        np.asarray(checkpoint["feature_scale"], dtype=np.float32),
        checkpoint,
    )


def model_parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def benchmark_architecture_inference(
    rows: pd.DataFrame,
    embedding_dir: str | Path,
    checkpoint_path: str | Path,
    native_probe_path: str | Path,
    pca_control_path: str | Path,
) -> pd.DataFrame:
    from analysis.distillation import (
        StudentPCAControl,
        build_augmented_features,
        latent_geometry_features,
    )
    from analysis.embedding_feature_study import family_geometry_features

    embedding_dir = Path(embedding_dir)
    model, mean, scale, checkpoint = load_architecture_checkpoint(
        checkpoint_path
    )
    method_name = checkpoint["architecture_spec"]["method_name"]
    projector = StudentPCAControl.load(pca_control_path)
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
        latent = projector.transform(centered)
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
