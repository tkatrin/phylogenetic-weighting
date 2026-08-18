from __future__ import annotations

import argparse
import gc
import json
from dataclasses import asdict, replace
from pathlib import Path

import pandas as pd
import torch

from analysis.distillation import center_embeddings_within_families
from analysis.embedding_feature_study import load_ordered_embeddings
from analysis.panther_robust_balancing_experiment import _refit_fixed_epochs
from analysis.run_adaptive_kernel_tree_cv import _load_cached_stage_features
from analysis.sa_residue_models import load_residue_static_features
from analysis.train_panther_adaptive_final import build_panther_development_rows
from analysis.tree_wasserstein_models import (
    FamilyKernelStore,
    MultiScaleAdaptiveWeighting,
    MultiScaleKernelConfig,
    TreeTrainingConfig,
    build_tree_geometries,
)


METHOD = "sa_multiscale_density__panther_development800__seed_ensemble"
DEFAULT_SEEDS = (42, 43, 44, 45, 46)


def validate_development_selection(selection: dict) -> None:
    if selection.get("selected_variant") != "multiscale_arch__balanced_loss":
        raise AssertionError("Only the preselected multiscale balanced variant is allowed")
    if int(selection.get("selected_epochs", 0)) < 1:
        raise AssertionError("A positive development-selected epoch count is required")
    if selection.get("confirmation_required") != (
        "new PANTHER families with sampling_rank > 1258"
    ):
        raise AssertionError("Selection protocol does not point to a fresh confirmation set")


def refit_panther_multiscale_final(
    dataset_dir: str | Path,
    embedding_root: str | Path,
    final_stage_dir: str | Path,
    selection_protocol_path: str | Path,
    output_dir: str | Path,
    device_name: str = "mps",
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    reuse: bool = False,
) -> dict:
    dataset_dir = Path(dataset_dir)
    embedding_root = Path(embedding_root)
    final_stage_dir = Path(final_stage_dir)
    selection_protocol_path = Path(selection_protocol_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    selection = json.loads(selection_protocol_path.read_text())
    validate_development_selection(selection)
    epochs = int(selection["selected_epochs"])
    selected_seeds = tuple(sorted(set(map(int, seeds))))
    if not selected_seeds:
        raise ValueError("At least one seed is required")
    device = torch.device(device_name)
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS was requested but is unavailable")

    rows, families = build_panther_development_rows(dataset_dir)
    rows["split"] = "train"
    embeddings = load_ordered_embeddings(rows, embedding_root / "embeddings")
    centered = center_embeddings_within_families(rows, embeddings)
    residue_static = load_residue_static_features(
        rows, embedding_root / "residue_summaries"
    )
    features, latent = _load_cached_stage_features(
        rows, embeddings, centered, residue_static, final_stage_dir
    )
    kernel_store = FamilyKernelStore(rows, latent)
    geometries = build_tree_geometries(rows, families, rooting="as_is")
    model_config = MultiScaleKernelConfig(input_dim=features.shape[1])
    training_config = TreeTrainingConfig(max_epochs=epochs, patience=epochs)
    runtime_rows = []
    for seed in selected_seeds:
        seed_dir = output_dir / f"seed_{seed}"
        seed_dir.mkdir(parents=True, exist_ok=True)
        checkpoint_path = seed_dir / "checkpoint.pt"
        if reuse and checkpoint_path.exists():
            runtime_path = seed_dir / "runtime.json"
            if runtime_path.exists():
                runtime_rows.append(json.loads(runtime_path.read_text()))
            print(f"Multiscale final seed {seed}: reused", flush=True)
            continue
        print(f"Multiscale final seed {seed}: epochs={epochs}", flush=True)
        model, history, elapsed = _refit_fixed_epochs(
            MultiScaleAdaptiveWeighting(model_config),
            rows,
            features,
            kernel_store,
            geometries,
            "balanced",
            replace(training_config, seed=seed),
            epochs,
            device,
        )
        torch.save(
            {
                "state_dict": {
                    key: value.detach().cpu()
                    for key, value in model.state_dict().items()
                },
                "method_name": METHOD,
                "architecture": "multiscale",
                "objective": "balanced",
                "model_config": asdict(model_config),
                "training_config": asdict(replace(training_config, seed=seed)),
                "seed": seed,
                "epochs": epochs,
                "training_population": "PANTHER development-800",
                "feature_stage": str(final_stage_dir),
                "disclosed_test_used": False,
                "disclosed_test_was_used": False,
            },
            checkpoint_path,
        )
        history.to_csv(seed_dir / "training_history.csv", index=False)
        runtime = {"seed": seed, "epochs": epochs, "training_seconds": elapsed}
        (seed_dir / "runtime.json").write_text(json.dumps(runtime, indent=2))
        runtime_rows.append(runtime)
        del model
        gc.collect()
        if device.type == "mps":
            torch.mps.empty_cache()
    runtime = pd.DataFrame(runtime_rows).drop_duplicates("seed").sort_values("seed")
    runtime.to_csv(output_dir / "refit_runtime.csv", index=False)
    protocol = {
        "method_name": METHOD,
        "architecture": "per-sequence five-scale density mixture",
        "objective": "balanced (robust loss rejected by development ablation)",
        "selection_source": str(selection_protocol_path),
        "selected_epochs": epochs,
        "training_population": "PANTHER development-800",
        "feature_stage": str(final_stage_dir),
        "seeds": list(selected_seeds),
        "disclosed_old_test_200_used": False,
        "disclosed_fresh_test_200_used": False,
        "confirmation_holdout": "sampling ranks >= 1259",
    }
    (output_dir / "protocol.json").write_text(
        json.dumps(protocol, indent=2, ensure_ascii=False)
    )
    return {"protocol": protocol, "runtime": runtime}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Refit final PANTHER multiscale model")
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--embedding-root", type=Path, required=True)
    parser.add_argument("--final-stage-dir", type=Path, required=True)
    parser.add_argument("--selection-protocol-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--reuse", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = refit_panther_multiscale_final(
        dataset_dir=args.dataset_dir,
        embedding_root=args.embedding_root,
        final_stage_dir=args.final_stage_dir,
        selection_protocol_path=args.selection_protocol_path,
        output_dir=args.output_dir,
        device_name=args.device,
        seeds=tuple(args.seeds),
        reuse=args.reuse,
    )
    print(result["runtime"].to_string(index=False))


if __name__ == "__main__":
    main()
