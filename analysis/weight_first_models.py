from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from analysis.phylo_local import evaluate_prediction_frame
from analysis.sa_residue_models import ListwiseTrainingConfig


@dataclass(frozen=True)
class WeightFirstProfile:
    name: str
    rank_weight: float
    distribution_weight: float
    weight_weight: float
    neff_weight: float
    zero_weight: float

    def training_config(
        self,
        seed: int,
        max_epochs: int,
        patience: int,
    ) -> ListwiseTrainingConfig:
        return ListwiseTrainingConfig(
            seed=seed,
            max_epochs=max_epochs,
            patience=patience,
            rank_weight=self.rank_weight,
            distribution_weight=self.distribution_weight,
            weight_weight=self.weight_weight,
            neff_weight=self.neff_weight,
            zero_weight=self.zero_weight,
            correction_weight=0.01,
            selection_metric="mae",
        )

    def to_dict(self) -> dict:
        return asdict(self)


WEIGHT_FIRST_PROFILES = (
    WeightFirstProfile(
        name="mae_focus",
        rank_weight=0.05,
        distribution_weight=0.25,
        weight_weight=1.00,
        neff_weight=0.20,
        zero_weight=0.05,
    ),
    WeightFirstProfile(
        name="balanced",
        rank_weight=0.05,
        distribution_weight=0.50,
        weight_weight=1.00,
        neff_weight=0.50,
        zero_weight=0.05,
    ),
    WeightFirstProfile(
        name="neff_guarded",
        rank_weight=0.05,
        distribution_weight=0.50,
        weight_weight=1.00,
        neff_weight=2.00,
        zero_weight=0.05,
    ),
)


def power_calibrate_family(
    weights: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """Apply a monotone power transform and restore sum(weights) == n."""
    values = np.asarray(weights, dtype=np.float64)
    if values.ndim != 1 or not len(values):
        raise ValueError("weights must be a non-empty vector")
    if not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha must be finite and positive")
    safe = np.clip(values, 1e-12, None)
    log_value = alpha * np.log(safe)
    transformed = np.exp(log_value - np.max(log_value))
    total = float(transformed.sum())
    if not np.isfinite(total) or total <= 1e-12:
        return np.ones(len(values), dtype=np.float64)
    return transformed * (len(values) / total)


def power_calibrate_predictions(
    predictions: pd.DataFrame,
    alpha: float,
    method_name: str,
) -> pd.DataFrame:
    required = {
        "FAM",
        "ANO",
        "sequence",
        "phylo_weight",
        "prediction_weight",
    }
    missing = required - set(predictions)
    if missing:
        raise ValueError(f"Missing prediction columns: {sorted(missing)}")
    parts = []
    for _, group in predictions.groupby("FAM", sort=False):
        part = group.copy()
        part["prediction_weight"] = power_calibrate_family(
            part["prediction_weight"].to_numpy(dtype=np.float64),
            alpha,
        )
        part["method_name"] = method_name
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def _macro_metrics(
    predictions: pd.DataFrame,
    alpha: float,
) -> dict[str, float]:
    calibrated = power_calibrate_predictions(
        predictions,
        alpha,
        "calibration_candidate",
    )
    evaluation = evaluate_prediction_frame(
        calibrated,
        calibrated["prediction_weight"].to_numpy(dtype=np.float64),
        "calibration_candidate",
    )
    return {
        metric: float(evaluation[metric].mean())
        for metric in ("mae", "rmse", "neff_err", "js")
    }


def fit_power_calibrator(
    predictions: pd.DataFrame,
    lower: float = 0.20,
    upper: float = 5.00,
    rmse_tolerance: float = 0.005,
    neff_tolerance: float = 0.010,
    js_tolerance: float = 0.001,
    constraint_reference: dict[str, float] | None = None,
) -> dict[str, float]:
    """Fit alpha by macro MAE under predefined RMSE/Neff/JS constraints."""
    if lower <= 0 or upper <= lower:
        raise ValueError("Invalid alpha bounds")
    if min(rmse_tolerance, neff_tolerance, js_tolerance) < 0:
        raise ValueError("Metric tolerances must be non-negative")
    baseline = _macro_metrics(predictions, 1.0)
    reference = baseline if constraint_reference is None else {
        "rmse": float(constraint_reference["rmse"]),
        "neff_err": float(constraint_reference["neff_err"]),
        "js": float(constraint_reference["js"]),
    }

    def add_selection_columns(frame: pd.DataFrame) -> pd.DataFrame:
        frame = frame.copy()
        frame["feasible"] = (
            (frame["rmse"] <= reference["rmse"] + rmse_tolerance)
            & (
                frame["neff_err"]
                <= reference["neff_err"] + neff_tolerance
            )
            & (frame["js"] <= reference["js"] + js_tolerance)
        )
        frame["fallback_score"] = (
            frame["mae"]
            + np.maximum(
                frame["rmse"] - reference["rmse"] - rmse_tolerance,
                0.0,
            )
            + np.maximum(
                frame["neff_err"]
                - reference["neff_err"]
                - neff_tolerance,
                0.0,
            )
            + 5.0
            * np.maximum(
                frame["js"] - reference["js"] - js_tolerance,
                0.0,
            )
        )
        return frame

    def choose(frame: pd.DataFrame) -> pd.Series:
        feasible = frame[frame["feasible"]]
        if len(feasible):
            return feasible.loc[feasible["mae"].idxmin()]
        return frame.loc[frame["fallback_score"].idxmin()]

    coarse = np.linspace(lower, upper, 241)
    coarse = np.unique(np.append(coarse, 1.0))
    records = []
    for alpha in coarse:
        metrics = _macro_metrics(predictions, float(alpha))
        records.append({"alpha": float(alpha), **metrics})
    coarse_frame = add_selection_columns(pd.DataFrame(records))
    coarse_best = choose(coarse_frame)
    fine_lower = max(lower, float(coarse_best["alpha"]) - 0.04)
    fine_upper = min(upper, float(coarse_best["alpha"]) + 0.04)
    fine = np.unique(
        np.append(np.linspace(fine_lower, fine_upper, 161), 1.0)
    )
    fine_records = []
    for alpha in fine:
        metrics = _macro_metrics(predictions, float(alpha))
        fine_records.append({"alpha": float(alpha), **metrics})
    frame = add_selection_columns(pd.DataFrame(fine_records))
    best = choose(frame)
    return {
        "alpha": float(best["alpha"]),
        "validation_macro_mae": float(best["mae"]),
        "validation_macro_rmse": float(best["rmse"]),
        "validation_macro_neff_error": float(best["neff_err"]),
        "validation_macro_js": float(best["js"]),
        "uncalibrated_validation_macro_mae": baseline["mae"],
        "uncalibrated_validation_macro_rmse": baseline["rmse"],
        "uncalibrated_validation_macro_neff_error": baseline["neff_err"],
        "uncalibrated_validation_macro_js": baseline["js"],
        "constraint_reference_macro_rmse": reference["rmse"],
        "constraint_reference_macro_neff_error": reference["neff_err"],
        "constraint_reference_macro_js": reference["js"],
        "lower_bound": lower,
        "upper_bound": upper,
        "rmse_tolerance": rmse_tolerance,
        "neff_tolerance": neff_tolerance,
        "js_tolerance": js_tolerance,
        "feasible": bool(best["feasible"]),
        "selection_rule": (
            "lowest macro MAE under constraints"
            if bool(best["feasible"])
            else "predefined penalized fallback"
        ),
    }


def absolute_error_diagnostics(
    predictions: pd.DataFrame,
    method_name: str,
) -> pd.DataFrame:
    """Return family-balanced errors for low, middle and high targets."""
    rows = []
    for family_id, group in predictions.groupby("FAM", sort=False):
        target = group["phylo_weight"].to_numpy(dtype=np.float64)
        predicted = group["prediction_weight"].to_numpy(dtype=np.float64)
        absolute = np.abs(target - predicted)
        low = target <= np.quantile(target, 0.10)
        high = target >= np.quantile(target, 0.90)
        middle = ~(low | high)
        zero = target == 0
        zero_probability = group.get(
            "zero_probability",
            pd.Series(np.nan, index=group.index),
        ).to_numpy(dtype=np.float64)
        finite_zero_probability = np.isfinite(zero_probability)
        rows.append(
            {
                "method_name": method_name,
                "FAM": family_id,
                "ANO": len(group),
                "mae_low10": float(absolute[low].mean()),
                "mae_mid80": (
                    float(absolute[middle].mean())
                    if middle.any()
                    else np.nan
                ),
                "mae_high10": float(absolute[high].mean()),
                "mae_zero": (
                    float(absolute[zero].mean())
                    if zero.any()
                    else np.nan
                ),
                "zero_fraction": float(zero.mean()),
                "zero_brier": (
                    float(
                        np.mean(
                            (
                                zero_probability[finite_zero_probability]
                                - zero[finite_zero_probability]
                            )
                            ** 2
                        )
                    )
                    if finite_zero_probability.any()
                    else np.nan
                ),
                "maximum_absolute_error": float(absolute.max()),
            }
        )
    return pd.DataFrame(rows)
