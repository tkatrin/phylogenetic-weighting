from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from analysis.phylo_local import (
    StudyPaths,
    analyze_problem_families,
    json_default,
    load_study_tables,
    parse_pandit_families,
    prepare_model_sweep_features,
    run_classical_benchmark,
    run_model_sweep,
    run_rooting_sensitivity,
    save_test_size_analysis,
)


DEFAULT_RESULT_ROOT = Path(
    "results/plm_phylo_gsc94_strict"
)
DEFAULT_OUTPUT_DIR = Path("analysis_outputs")


def save_combined_test_plot(summary: pd.DataFrame, output_dir: Path) -> None:
    plot = summary.dropna(subset=["spearman_mean"]).sort_values("spearman_mean")
    figure, axis = plt.subplots(figsize=(9, 5))
    axis.barh(plot["method_name"], plot["spearman_mean"])
    axis.set_xlabel("Test macro mean Spearman")
    axis.set_title("PLM and classical methods on the fixed test set")
    axis.grid(axis="x", alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_dir / "combined_test_spearman.png", dpi=180)
    plt.close(figure)


def run_study(
    result_root: str | Path = DEFAULT_RESULT_ROOT,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
) -> dict:
    paths = StudyPaths.from_result_root(result_root, output_dir)
    tables = load_study_tables(paths)
    family_ids = tables["weights"]["FAM"].drop_duplicates().tolist()
    families = parse_pandit_families(paths.pandit_path, family_ids)

    print("1/5 Rooting sensitivity")
    rooting = run_rooting_sensitivity(
        tables["weights"],
        families,
        paths.output_dir,
    )

    print("2/5 Classical baselines")
    classical = run_classical_benchmark(
        tables["weights"],
        tables["split"],
        families,
        tables["test_eval"],
        paths.output_dir,
    )
    size_analysis = save_test_size_analysis(
        classical["combined_test"],
        paths.output_dir,
    )
    save_combined_test_plot(
        classical["combined_summary"],
        paths.output_dir,
    )

    print("3/5 Train-only PCA feature preparation")
    rows, features, feature_info = prepare_model_sweep_features(
        tables["weights"],
        tables["split"],
        paths.embedding_dir,
        paths.output_dir,
    )

    print("4/5 Validation-only model sweep")
    model_sweep = run_model_sweep(
        rows,
        features,
        feature_info,
        paths.output_dir,
    )

    print("5/5 Difficult-family diagnostics")
    problem_families = analyze_problem_families(
        ["PF07391", "PF00904"],
        families,
        tables["weights"],
        tables["test_predictions"],
        classical["combined_test"],
        rooting,
        classical["predictions"],
        classical["selected"],
        paths.output_dir,
    )

    rooting_summary = {
        column: {
            "mean": float(rooting[column].mean()),
            "median": float(rooting[column].median()),
            "q10": float(rooting[column].quantile(0.1)),
        }
        for column in [
            "midpoint_vs_as_is_spearman",
            "midpoint_vs_first_leaf_spearman",
        ]
    }
    report = {
        "result_root": str(paths.result_root),
        "output_dir": str(paths.output_dir.resolve()),
        "classical_selected_on_validation": classical["selected"],
        "plm_vs_best_classical": classical["comparison"],
        "model_sweep": model_sweep["interpretation"],
        "rooting_sensitivity": rooting_summary,
        "problem_families": problem_families.to_dict(orient="records"),
    }
    (paths.output_dir / "study_summary.json").write_text(
        json.dumps(report, indent=2, default=json_default)
    )

    return {
        "paths": paths,
        "tables": tables,
        "families": families,
        "rooting": rooting,
        "classical": classical,
        "size_analysis": size_analysis,
        "model_sweep": model_sweep,
        "problem_families": problem_families,
        "report": report,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--result-root",
        type=Path,
        default=DEFAULT_RESULT_ROOT,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
    )
    args = parser.parse_args()
    result = run_study(args.result_root, args.output_dir)
    print("\nClassical/test summary")
    print(
        result["classical"]["combined_summary"][
            [
                "method_name",
                "n_families",
                "spearman_mean",
                "spearman_median",
                "mae_mean",
                "neff_err_mean",
            ]
        ].to_string(index=False)
    )
    print("\nModel sweep/validation summary")
    print(
        result["model_sweep"]["summary"][
            [
                "method_name",
                "spearman_mean",
                "mae_mean",
                "neff_err_mean",
                "fit_seconds",
            ]
        ].head(15).to_string(index=False)
    )


if __name__ == "__main__":
    main()
