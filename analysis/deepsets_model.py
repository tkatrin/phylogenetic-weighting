from __future__ import annotations

import copy
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from analysis.phylo_local import (
    METRIC_NAMES,
    evaluate_prediction_frame,
    json_default,
    paired_bootstrap,
)


@dataclass(frozen=True)
class DeepSetsConfig:
    input_dim: int
    hidden_dim: int = 256
    set_dim: int = 192
    context_dim: int = 192
    dropout: float = 0.10
    contextual: bool = True


@dataclass(frozen=True)
class TrainingConfig:
    seed: int = 42
    max_epochs: int = 180
    patience: int = 30
    learning_rate: float = 8e-4
    weight_decay: float = 2e-4
    family_batch_size: int = 8
    pairs_per_family: int = 768
    ranking_weight: float = 0.45
    weight_weight: float = 0.20
    neff_weight: float = 0.15
    zero_weight: float = 0.02
    min_delta: float = 1e-4


class FamilyDeepSets(nn.Module):
    """Permutation-equivariant family model with a calibration head."""

    def __init__(self, config: DeepSetsConfig):
        super().__init__()
        self.config = config
        self.encoder = nn.Sequential(
            nn.Linear(config.input_dim, config.hidden_dim),
            nn.LayerNorm(config.hidden_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, config.hidden_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, config.set_dim),
            nn.GELU(),
        )
        if config.contextual:
            pooled_dim = 3 * config.set_dim + 1
            self.context_encoder = nn.Sequential(
                nn.Linear(pooled_dim, config.context_dim),
                nn.LayerNorm(config.context_dim),
                nn.GELU(),
                nn.Linear(config.context_dim, config.context_dim),
                nn.GELU(),
            )
            decoder_dim = config.set_dim + config.context_dim
            self.temperature_head = nn.Sequential(
                nn.Linear(config.context_dim, 64),
                nn.GELU(),
                nn.Linear(64, 1),
            )
        else:
            self.context_encoder = None
            decoder_dim = config.set_dim
            self.global_temperature = nn.Parameter(torch.tensor(0.0))

        self.score_head = nn.Sequential(
            nn.Linear(decoder_dim, config.hidden_dim),
            nn.LayerNorm(config.hidden_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )
        self.zero_head = nn.Sequential(
            nn.Linear(decoder_dim, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )

    def forward(self, features: torch.Tensor) -> dict[str, torch.Tensor]:
        if features.ndim != 2:
            raise ValueError("features must have shape [family_size, feature_dim]")
        encoded = self.encoder(features)
        if self.config.contextual:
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
                [mean, torch.sqrt(variance + 1e-6), maximum, log_size],
                dim=0,
            )
            context = self.context_encoder(pooled)
            repeated = context.unsqueeze(0).expand(features.shape[0], -1)
            decoded = torch.cat([encoded, repeated], dim=1)
            temperature_raw = self.temperature_head(context).squeeze()
        else:
            decoded = encoded
            temperature_raw = self.global_temperature

        score = self.score_head(decoded).squeeze(-1)
        zero_logit = self.zero_head(decoded).squeeze(-1)
        temperature = 0.15 + F.softplus(temperature_raw)
        log_nonzero_probability = F.logsigmoid(-zero_logit)
        calibrated_logit = score / temperature + log_nonzero_probability
        log_probability = F.log_softmax(calibrated_logit, dim=0)
        probability = log_probability.exp()
        weight = features.shape[0] * probability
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


def set_reproducible_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def fit_feature_standardizer(
    features: np.ndarray,
    train_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    mean = features[train_mask].mean(axis=0, dtype=np.float64)
    scale = features[train_mask].std(axis=0, dtype=np.float64)
    scale = np.where(scale < 1e-6, 1.0, scale)
    return mean.astype(np.float32), scale.astype(np.float32)


def family_indices(frame: pd.DataFrame, split: str) -> dict[str, np.ndarray]:
    selected = frame.index[frame["split"].eq(split)].to_numpy()
    part = frame.loc[selected]
    return {
        family_id: group.index.to_numpy()
        for family_id, group in part.groupby("FAM", sort=False)
    }


def _pairwise_ranking_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    pairs_per_family: int,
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
    return F.softplus(-direction * predicted_difference).mean()


def family_loss(
    output: dict[str, torch.Tensor],
    target: torch.Tensor,
    config: TrainingConfig,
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
    ranking = _pairwise_ranking_loss(
        output["log_probability"],
        target,
        config.pairs_per_family,
    )
    zero_target = target.eq(0).to(target.dtype)
    zero_count = float(zero_target.sum().detach().cpu())
    if zero_count:
        positive_weight = min(
            float((len(target) - zero_count) / max(zero_count, 1.0)),
            20.0,
        )
    else:
        positive_weight = 1.0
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
        kl
        + config.ranking_weight * ranking
        + config.weight_weight * weight_loss
        + config.neff_weight * neff_loss
        + config.zero_weight * zero_loss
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


@torch.inference_mode()
def predict_families(
    model: FamilyDeepSets,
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


def _validation_score(evaluation: pd.DataFrame) -> float:
    return float(evaluation["spearman"].mean())


def train_family_model(
    rows: pd.DataFrame,
    standardized_features: np.ndarray,
    model_config: DeepSetsConfig,
    training_config: TrainingConfig,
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

        _, validation_evaluation = predict_families(
            model,
            standardized_features,
            rows,
            "validation",
            device,
            method_name,
        )
        score = _validation_score(validation_evaluation)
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
                f"{method_name} epoch {epoch}: "
                f"validation Spearman={score:.4f}, "
                f"best={best_score:.4f}"
            )
        if stale_epochs >= training_config.patience:
            print(f"{method_name}: early stop at epoch {epoch}")
            break

    training_seconds = time.perf_counter() - started
    model.load_state_dict(best_state)
    predictions, evaluation = predict_families(
        model,
        standardized_features,
        rows,
        "validation",
        device,
        method_name,
    )
    return {
        "model": model,
        "history": pd.DataFrame(history),
        "predictions": predictions,
        "evaluation": evaluation,
        "best_epoch": best_epoch,
        "best_validation_spearman": best_score,
        "training_seconds": training_seconds,
    }


def model_parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def load_deepsets_checkpoint(
    path: str | Path,
    device_name: str = "cpu",
) -> tuple[FamilyDeepSets, np.ndarray, np.ndarray, dict]:
    checkpoint = torch.load(
        Path(path),
        map_location=device_name,
        weights_only=False,
    )
    model = FamilyDeepSets(
        DeepSetsConfig(**checkpoint["model_config"])
    ).to(device_name)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return (
        model,
        np.asarray(checkpoint["feature_mean"], dtype=np.float32),
        np.asarray(checkpoint["feature_scale"], dtype=np.float32),
        checkpoint,
    )


def save_context_effect_analysis(
    rows: pd.DataFrame,
    evaluation: pd.DataFrame,
    output_dir: str | Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    output_dir = Path(output_dir)
    metrics = ["spearman", "mae", "neff_err", "js"]
    wide = evaluation.pivot(
        index="FAM",
        columns="method_name",
        values=metrics,
    ).reset_index()
    wide.columns = [
        "_".join(column).strip("_")
        if isinstance(column, tuple)
        else column
        for column in wide.columns
    ]
    validation = rows[rows["split"].eq("validation")]
    metadata = (
        validation.groupby("FAM")
        .agg(
            ANO=("ANO", "first"),
            zero_fraction=(
                "phylo_weight",
                lambda values: float((values == 0).mean()),
            ),
            target_std=("phylo_weight", "std"),
            target_max=("phylo_weight", "max"),
        )
        .reset_index()
    )
    result = metadata.merge(wide, on="FAM", how="inner")
    for metric in metrics:
        result[f"delta_{metric}_context_minus_independent"] = (
            result[f"{metric}_family_deepsets_multitask"]
            - result[f"{metric}_independent_mlp_multitask"]
        )
    result["size_group"] = pd.cut(
        result["ANO"],
        bins=[0, 150, 250, 500, np.inf],
        labels=["100-150", "151-250", "251-500", ">500"],
        include_lowest=True,
    )
    by_size = (
        result.groupby("size_group", observed=True)
        .agg(
            n_families=("FAM", "nunique"),
            mean_ano=("ANO", "mean"),
            delta_spearman=(
                "delta_spearman_context_minus_independent",
                "mean",
            ),
            delta_mae=("delta_mae_context_minus_independent", "mean"),
            delta_neff_err=(
                "delta_neff_err_context_minus_independent",
                "mean",
            ),
            delta_js=("delta_js_context_minus_independent", "mean"),
        )
        .reset_index()
    )
    result.to_csv(
        output_dir / "deepsets_context_effect_by_family.csv",
        index=False,
    )
    by_size.to_csv(
        output_dir / "deepsets_context_effect_by_size.csv",
        index=False,
    )
    return result, by_size


@torch.inference_mode()
def benchmark_model_latency(
    model: FamilyDeepSets,
    standardized_features: np.ndarray,
    rows: pd.DataFrame,
    split: str = "validation",
    target_sizes: tuple[int, ...] = (100, 250, 500, 2500),
    repeats: int = 100,
) -> pd.DataFrame:
    model = model.cpu().eval()
    groups = family_indices(rows, split)
    candidates = [
        (family_id, len(index), index)
        for family_id, index in groups.items()
    ]
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    result = []
    try:
        for target_size in target_sizes:
            family_id, size, index = min(
                candidates,
                key=lambda item: abs(item[1] - target_size),
            )
            numpy_features = standardized_features[index]
            tensor = torch.from_numpy(numpy_features).to(dtype=torch.float32)
            for _ in range(20):
                model(tensor)
            model_times = []
            pipeline_times = []
            for _ in range(repeats):
                started = time.perf_counter()
                model(tensor)
                model_times.append(time.perf_counter() - started)

                started = time.perf_counter()
                current = torch.from_numpy(
                    numpy_features.copy()
                ).to(dtype=torch.float32)
                model(current)["weight"].numpy()
                pipeline_times.append(time.perf_counter() - started)
            result.append(
                {
                    "target_size": target_size,
                    "FAM": family_id,
                    "ANO": size,
                    "model_median_ms": 1000 * float(np.median(model_times)),
                    "model_p95_ms": 1000
                    * float(np.quantile(model_times, 0.95)),
                    "numpy_to_weights_median_ms": 1000
                    * float(np.median(pipeline_times)),
                    "microseconds_per_sequence": 1e6
                    * float(np.median(pipeline_times))
                    / size,
                    "repeats": repeats,
                    "torch_threads": 1,
                }
            )
    finally:
        torch.set_num_threads(previous_threads)
    return pd.DataFrame(result).drop_duplicates(subset=["FAM"])


def _summarize_model(
    result: dict,
    model_name: str,
) -> dict[str, float | int | str]:
    evaluation = result["evaluation"]
    row: dict[str, float | int | str] = {
        "method_name": model_name,
        "n_families": evaluation["FAM"].nunique(),
        "best_epoch": result["best_epoch"],
        "training_seconds": result["training_seconds"],
        "parameter_count": model_parameter_count(result["model"]),
    }
    for metric in METRIC_NAMES:
        row[f"{metric}_mean"] = evaluation[metric].mean()
        row[f"{metric}_median"] = evaluation[metric].median()
    return row


def save_deepsets_plots(
    histories: dict[str, pd.DataFrame],
    comparison: pd.DataFrame,
    latency: pd.DataFrame,
    output_dir: Path,
) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(17, 5))
    for method_name, history in histories.items():
        axes[0].plot(
            history["epoch"],
            history["validation_spearman"],
            label=method_name,
        )
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Validation macro mean Spearman")
    axes[0].set_title("Training history")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    plot = comparison.sort_values("spearman_mean")
    axes[1].barh(plot["method_name"], plot["spearman_mean"])
    axes[1].set_xlabel("Validation macro mean Spearman")
    axes[1].set_title("Family model and baselines")
    axes[1].grid(axis="x", alpha=0.25)

    for method_name, part in latency.groupby("method_name"):
        axes[2].plot(
            part["ANO"],
            part["numpy_to_weights_median_ms"],
            marker="o",
            label=method_name,
        )
    axes[2].set_xlabel("Family size")
    axes[2].set_ylabel("Median model latency, ms")
    axes[2].set_title("CPU inference, one thread")
    axes[2].legend()
    axes[2].grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_dir / "deepsets_study.png", dpi=180)
    plt.close(figure)


def run_deepsets_study(
    rows: pd.DataFrame,
    pca_density_features: np.ndarray,
    existing_model_evaluation: pd.DataFrame,
    existing_model_summary: pd.DataFrame,
    output_dir: str | Path,
    training_config: TrainingConfig | None = None,
    device_name: str = "cpu",
) -> dict:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    training_config = training_config or TrainingConfig()
    if rows["split"].eq("test").any():
        raise AssertionError("Test rows must not enter DeepSets study")
    if rows.loc[rows["split"].eq("train"), "FAM"].nunique() != 180:
        raise AssertionError("DeepSets study requires 180 train families")
    if rows.loc[rows["split"].eq("validation"), "FAM"].nunique() != 60:
        raise AssertionError("DeepSets study requires 60 validation families")

    train_mask = rows["split"].eq("train").to_numpy()
    mean, scale = fit_feature_standardizer(
        pca_density_features,
        train_mask,
    )
    standardized = (
        (pca_density_features.astype(np.float32) - mean) / scale
    ).astype(np.float32)
    np.savez_compressed(
        output_dir / "deepsets_standardizer.npz",
        mean=mean,
        scale=scale,
    )
    device = torch.device(device_name)
    configurations = {
        "independent_mlp_multitask": DeepSetsConfig(
            input_dim=standardized.shape[1],
            contextual=False,
        ),
        "family_deepsets_multitask": DeepSetsConfig(
            input_dim=standardized.shape[1],
            contextual=True,
        ),
    }
    results = {}
    for model_name, model_config in configurations.items():
        print(f"\nTraining {model_name}")
        result = train_family_model(
            rows,
            standardized,
            model_config,
            training_config,
            device,
            model_name,
        )
        results[model_name] = result
        torch.save(
            {
                "state_dict": result["model"].cpu().state_dict(),
                "model_config": asdict(model_config),
                "training_config": asdict(training_config),
                "feature_mean": mean,
                "feature_scale": scale,
                "best_epoch": result["best_epoch"],
            },
            output_dir / f"{model_name}.pt",
        )

    summaries = pd.DataFrame(
        [
            _summarize_model(result, model_name)
            for model_name, result in results.items()
        ]
    ).sort_values("spearman_mean", ascending=False)
    evaluation = pd.concat(
        [result["evaluation"] for result in results.values()],
        ignore_index=True,
    )
    predictions = pd.concat(
        [result["predictions"] for result in results.values()],
        ignore_index=True,
    )
    history = pd.concat(
        [
            result["history"].assign(method_name=model_name)
            for model_name, result in results.items()
        ],
        ignore_index=True,
    )

    best_name = summaries.iloc[0]["method_name"]
    context_comparison = paired_bootstrap(
        evaluation,
        "family_deepsets_multitask",
        "independent_mlp_multitask",
    )
    baseline_names = [
        "gradient_boosting_depth3__pca_density",
        "extra_trees__pca_density",
        "ridge_a10__pca_density",
    ]
    baselines = existing_model_summary[
        existing_model_summary["method_name"].isin(baseline_names)
    ].copy()
    comparison = pd.concat([summaries, baselines], ignore_index=True, sort=False)
    comparison = comparison.sort_values(
        "spearman_mean",
        ascending=False,
    ).reset_index(drop=True)
    paired_against_baselines = {}
    combined_evaluation = pd.concat(
        [evaluation, existing_model_evaluation],
        ignore_index=True,
        sort=False,
    )
    for baseline_name in baseline_names:
        if baseline_name in set(combined_evaluation["method_name"]):
            paired_against_baselines[baseline_name] = paired_bootstrap(
                combined_evaluation,
                best_name,
                baseline_name,
            )

    latency_parts = []
    for model_name, result in results.items():
        latency_parts.append(
            benchmark_model_latency(
                result["model"],
                standardized,
                rows,
            ).assign(method_name=model_name)
        )
    latency = pd.concat(latency_parts, ignore_index=True)

    summaries.to_csv(
        output_dir / "deepsets_validation_summary.csv",
        index=False,
    )
    evaluation.to_csv(
        output_dir / "deepsets_validation_per_family.csv",
        index=False,
    )
    predictions.to_csv(
        output_dir / "deepsets_validation_predictions.csv.gz",
        index=False,
        compression="gzip",
    )
    history.to_csv(
        output_dir / "deepsets_training_history.csv",
        index=False,
    )
    comparison.to_csv(
        output_dir / "deepsets_baseline_comparison.csv",
        index=False,
    )
    latency.to_csv(
        output_dir / "deepsets_inference_latency.csv",
        index=False,
    )
    context_effect, context_effect_by_size = save_context_effect_analysis(
        rows,
        evaluation,
        output_dir,
    )
    interpretation = {
        "best_deep_model": best_name,
        "family_context_minus_independent": context_comparison,
        "best_deep_minus_baselines": paired_against_baselines,
        "test_was_used": False,
        "device": str(device),
        "feature_standardizer_fit_on": "train only",
        "model_only_latency_excludes": [
            "ESM-C embedding",
            "PCA projection",
            "density feature construction",
            "feature standardization",
        ],
    }
    (output_dir / "deepsets_interpretation.json").write_text(
        json.dumps(interpretation, indent=2, default=json_default)
    )
    save_deepsets_plots(
        {
            model_name: result["history"]
            for model_name, result in results.items()
        },
        comparison,
        latency,
        output_dir,
    )
    return {
        "results": results,
        "summary": summaries,
        "evaluation": evaluation,
        "predictions": predictions,
        "history": history,
        "comparison": comparison,
        "latency": latency,
        "context_effect": context_effect,
        "context_effect_by_size": context_effect_by_size,
        "interpretation": interpretation,
    }
