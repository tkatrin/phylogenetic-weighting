from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis.run_panther_adaptive_transfer import METHOD as ADAPTIVE_TRANSFER
from analysis.run_panther_external_study import (
    HENIKOFF,
    IDEAL_GSC94,
    PANDIT_FROZEN_CLUSTERING,
    PANTHER_SELECTED_CLUSTERING,
    STANDARD_CLUSTERING,
    UNIFORM,
)


METHOD_LABELS = {
    UNIFORM: "Равные веса",
    HENIKOFF: "Henikoff",
    STANDARD_CLUSTERING: "Кластеризация 0,8",
    PANDIT_FROZEN_CLUSTERING: "Кластеризация PANDIT",
    PANTHER_SELECTED_CLUSTERING: "Кластеризация PANTHER-val",
    ADAPTIVE_TRANSFER: "SaAMPLIFY, перенос",
    IDEAL_GSC94: "Идеальная GSC94",
}


def _family_size_stats(values: pd.Series) -> dict[str, float | int]:
    array = values.to_numpy(dtype=float)
    return {
        "families": len(array),
        "sequences": int(array.sum()),
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "q25": float(np.quantile(array, 0.25)),
        "q75": float(np.quantile(array, 0.75)),
        "q90": float(np.quantile(array, 0.90)),
        "q95": float(np.quantile(array, 0.95)),
        "q99": float(np.quantile(array, 0.99)),
        "maximum": int(array.max()),
    }


def _metric_value(summary: pd.DataFrame, method: str, metric: str, column: str = "mean") -> float:
    row = summary[
        summary["method_name"].eq(method) & summary["metric"].eq(metric)
    ]
    return float(row[column].iloc[0]) if len(row) else np.nan


def _make_figure(
    panther_manifest: pd.DataFrame,
    pandit_sizes: pd.Series,
    metrics: pd.DataFrame,
    summary: pd.DataFrame,
    runtime: pd.DataFrame,
    output_path: Path,
) -> None:
    methods = [
        method
        for method in (
            UNIFORM,
            HENIKOFF,
            STANDARD_CLUSTERING,
            PANDIT_FROZEN_CLUSTERING,
            PANTHER_SELECTED_CLUSTERING,
            ADAPTIVE_TRANSFER,
        )
        if method in set(metrics["method_name"])
    ]
    colors = dict(zip(methods, plt.cm.tab10(np.linspace(0, 0.8, len(methods))), strict=True))
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    ax = axes[0, 0]
    bins = np.logspace(
        np.log10(2),
        np.log10(max(panther_manifest["ANO"].max(), pandit_sizes.max())),
        30,
    )
    ax.hist(pandit_sizes, bins=bins, alpha=0.55, density=True, label="PANDIT-300")
    ax.hist(panther_manifest["ANO"], bins=bins, alpha=0.55, density=True, label="PANTHER-1000")
    ax.set_xscale("log")
    ax.set_xlabel("Число последовательностей в семействе (log)")
    ax.set_ylabel("Плотность семейств")
    ax.set_title("Распределение размеров")
    ax.legend(frameon=False)

    ax = axes[0, 1]
    y = np.arange(len(methods))
    means = [_metric_value(summary, method, "phylogenetic_z2") for method in methods]
    lows = [_metric_value(summary, method, "phylogenetic_z2", "ci_2.5") for method in methods]
    highs = [_metric_value(summary, method, "phylogenetic_z2", "ci_97.5") for method in methods]
    ax.errorbar(
        means,
        y,
        xerr=[np.asarray(means) - np.asarray(lows), np.asarray(highs) - np.asarray(means)],
        fmt="o",
        color="black",
        capsize=3,
    )
    ax.set_yticks(y, [METHOD_LABELS[method] for method in methods])
    ax.invert_yaxis()
    ax.set_xlabel("Macro phylogenetic Z2 (меньше — лучше)")
    ax.set_title("Внешняя оценка на PANTHER")
    ax.grid(axis="x", alpha=0.25)

    ax = axes[1, 0]
    order = ["2-24", "25-49", "50-99", "100-249", "250-499", "500+"]
    for method in methods:
        part = metrics[metrics["method_name"].eq(method)]
        grouped = part.groupby("size_stratum", observed=True)["phylogenetic_z2"].mean()
        values = [grouped.get(label, np.nan) for label in order]
        ax.plot(order, values, marker="o", label=METHOD_LABELS[method], color=colors[method])
    ax.set_xlabel("Размер семейства")
    ax.set_ylabel("Macro phylogenetic Z2")
    ax.set_title("Качество по диапазонам размера")
    ax.tick_params(axis="x", rotation=30)
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.2)

    ax = axes[1, 1]
    ax.scatter(
        runtime["ANO"],
        runtime["pairwise_clustering_seconds"],
        s=10,
        alpha=0.45,
        label="Кластеризация",
    )
    ax.scatter(
        runtime["ANO"],
        runtime["gsc94_target_seconds"],
        s=10,
        alpha=0.45,
        label="GSC94 по готовому дереву",
    )
    ax.set_xscale("log")
    ax.set_yscale("symlog", linthresh=1e-3)
    ax.set_xlabel("Размер семейства (log)")
    ax.set_ylabel("Время, с")
    ax.set_title("Вычислительная цена классических методов")
    ax.legend(frameon=False)
    ax.grid(alpha=0.2)

    fig.tight_layout()
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def summarize_panther_external_study(
    dataset_dir: str | Path,
    classical_dir: str | Path,
    transfer_dir: str | Path,
    pandit_rows_path: str | Path,
    output_report: str | Path,
) -> dict:
    dataset_dir = Path(dataset_dir)
    classical_dir = Path(classical_dir)
    transfer_dir = Path(transfer_dir)
    output_report = Path(output_report)
    output_report.parent.mkdir(parents=True, exist_ok=True)
    manifest = pd.read_csv(dataset_dir / "family_manifest.csv")
    pandit_rows = pd.read_csv(pandit_rows_path, usecols=["FAM", "ANO"])
    pandit_sizes = pandit_rows.drop_duplicates("FAM").set_index("FAM")["ANO"]
    metrics_path = transfer_dir / "all_metrics_per_family.csv"
    metrics = pd.read_csv(
        metrics_path if metrics_path.exists() else classical_dir / "metrics_per_family.csv"
    )
    heldout_path = (
        transfer_dir / "heldout_test_metrics_summary.csv"
        if (transfer_dir / "heldout_test_metrics_summary.csv").exists()
        else classical_dir / "heldout_test_metrics_summary.csv"
    )
    summary = pd.read_csv(heldout_path)
    heldout_paired = pd.read_csv(
        transfer_dir / "heldout_test_paired_comparisons.csv"
    )
    heldout_metrics = metrics[metrics["split"].eq("test")].copy()
    runtime = pd.read_csv(classical_dir / "runtime_per_family.csv")
    panther_stats = _family_size_stats(manifest["ANO"])
    pandit_stats = _family_size_stats(pandit_sizes)
    figure_path = output_report.with_name("panther_external_study.png")
    _make_figure(
        manifest,
        pandit_sizes,
        heldout_metrics,
        summary,
        runtime,
        figure_path,
    )

    result_methods = [
        method
        for method in (
            UNIFORM,
            HENIKOFF,
            STANDARD_CLUSTERING,
            PANDIT_FROZEN_CLUSTERING,
            PANTHER_SELECTED_CLUSTERING,
            ADAPTIVE_TRANSFER,
        )
        if method in set(summary["method_name"])
    ]
    metric_lines = []
    for method in result_methods:
        z2 = _metric_value(summary, method, "phylogenetic_z2")
        low = _metric_value(summary, method, "phylogenetic_z2", "ci_2.5")
        high = _metric_value(summary, method, "phylogenetic_z2", "ci_97.5")
        z4 = _metric_value(summary, method, "phylogenetic_z4")
        representation_rmse = _metric_value(
            summary, method, "representation_weighted_rmse"
        )
        normalized_tree_wasserstein = _metric_value(
            summary, method, "normalized_tree_wasserstein"
        )
        neff = _metric_value(summary, method, "log_neff_error")
        rmse = _metric_value(summary, method, "rmse")
        metric_lines.append(
            f"| {METHOD_LABELS[method]} | {z2:.6f} [{low:.6f}; {high:.6f}] | "
            f"{z4:.4f} | {rmse:.4f} | {representation_rmse:.4f} | "
            f"{normalized_tree_wasserstein:.4f} | {neff:.4f} |"
        )
    overlap_families = int((manifest["exact_sequence_overlap_count"] > 0).sum())
    failures = pd.read_csv(dataset_dir / "download_failures.csv")
    split = pd.read_csv(dataset_dir / "family_split.csv")
    split_counts = split["split"].value_counts().to_dict()
    total_cluster_seconds = float(runtime["pairwise_clustering_seconds"].sum())
    total_henikoff_seconds = float(runtime["henikoff_seconds"].sum())
    total_gsc_seconds = float(runtime["gsc94_target_seconds"].sum())

    def paired_delta(baseline: str, metric: str) -> tuple[float, float, float]:
        row = heldout_paired[
            heldout_paired["first"].eq(ADAPTIVE_TRANSFER)
            & heldout_paired["second"].eq(baseline)
            & heldout_paired["metric"].eq(metric)
        ].iloc[0]
        return float(row["mean_delta"]), float(row["ci_2.5"]), float(row["ci_97.5"])

    model_vs_henikoff_z2 = paired_delta(HENIKOFF, "phylogenetic_z2")
    model_vs_selected_z2 = paired_delta(
        PANTHER_SELECTED_CLUSTERING, "phylogenetic_z2"
    )
    model_vs_standard_z2 = paired_delta(STANDARD_CLUSTERING, "phylogenetic_z2")
    model_vs_standard_representation = paired_delta(
        STANDARD_CLUSTERING, "representation_weighted_rmse"
    )
    embedding_summary_path = (
        transfer_dir.parent
        / "panther_v19_sa_embeddings"
        / "embedding_runtime_summary.json"
    )
    embedding_summary = json.loads(embedding_summary_path.read_text())
    embedding_seconds = float(embedding_summary["embedding_compute_seconds"])
    transfer_runtime = pd.read_csv(
        transfer_dir / "adaptive_transfer_runtime_per_family.csv"
    )
    transfer_seconds = float(transfer_runtime["total_seconds"].sum())
    report = f"""# Внешнее исследование на PANTHER v19

## Что изменилось

Старая выборка PANDIT содержала ровно 300 семейств, причём все имели не менее 100 последовательностей. Это не случайная выборка семейства из какой-либо базы, а срез с отсечением малого размера. Новая основная популяция — все {int(json.loads((dataset_dir / 'protocol.json').read_text())['catalog_family_count']):,} семейств PANTHER v19. Из полного каталога без возвращения и без порога по размеру выбрано 1 000 семейств (seed 20260802).

PANTHER выбран потому, что для каждого доступного семейства предоставляет согласованные дерево, множественное выравнивание и полные белковые последовательности. Это позволяет менять базу, не смешивая эффект новой популяции с эффектом нового алгоритма построения дерева. Описание ресурсов и API: [PANTHER version 16](https://pmc.ncbi.nlm.nih.gov/articles/PMC7778891/), [текущая PANTHER](https://www.pantherdb.org/).

## Репрезентативность размеров

| Выборка | Семейств | Последовательностей | Среднее N | Медиана N | Q25–Q75 | Q95 | Максимум |
|---|---:|---:|---:|---:|---:|---:|---:|
| PANDIT-300 | {pandit_stats['families']} | {pandit_stats['sequences']:,} | {pandit_stats['mean']:.1f} | {pandit_stats['median']:.1f} | {pandit_stats['q25']:.0f}–{pandit_stats['q75']:.0f} | {pandit_stats['q95']:.0f} | {pandit_stats['maximum']} |
| PANTHER-1000 | {panther_stats['families']} | {panther_stats['sequences']:,} | {panther_stats['mean']:.1f} | {panther_stats['median']:.1f} | {panther_stats['q25']:.0f}–{panther_stats['q75']:.0f} | {panther_stats['q95']:.0f} | {panther_stats['maximum']} |

«Нормального» универсального распределения размеров для всех белковых баз не существует: Pfam считает доменные семейства, а PANTHER — в основном полноразмерные генные семейства по референсным геномам. Поэтому корректная формулировка здесь — репрезентативность относительно каталога PANTHER v19, а не относительно всех возможных белков.

## Протокол без утечки

- Выборка: равновероятная случайная выборка из полного каталога; технически пустые API-ресурсы заменялись следующими ID из заранее замороженной перестановки. Подтверждённых технических исключений: {len(failures)}.
- Разбиение текущей внешней проверки: train {split_counts.get('train', 0)}, validation {split_counts.get('validation', 0)}, test {split_counts.get('test', 0)}, стратификация по логарифму размера семейства. Test-200 раскрыт только после замороженного переноса модели.
- Основная цель: GSC94 на официально укоренённом дереве PANTHER; основная метрика: macro phylogenetic Z2.
- Кластерная модель PANDIT перенесена с пятью уже выбранными fold-конфигурациями, без настройки по PANTHER.
- SaAMPLIFY-модель — ансамбль 25 существующих PANDIT-checkpoint; PANTHER-деревья и веса использовались только после предсказания для оценки.
- Семейств с хотя бы одной точной последовательностью из прежней PANDIT-300: {overlap_families}.

## Результаты на заранее скрытом test-200

| Метод | Macro Z2, 95% bootstrap CI | Z4 | RMSE | Repr.-weighted RMSE | Норм. Tree-Wasserstein | Абс. log-ошибка Neff |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(metric_lines)}

Идеальная модель имеет Z2 = Z4 = Tree-Wasserstein = 0. Z4 и representation-weighted RMSE сильнее Z2 штрафуют крупные ошибки именно для недопредставленных последовательностей. Сравнивать абсолютные значения PANDIT и PANTHER следует осторожно: Z2 нормирован на длину дерева, но сложность популяций, полные белки вместо доменов и распределение размеров различаются. Главный вывод дают сравнения методов внутри одних и тех же PANTHER-семейств и результаты по диапазонам размера.

Парный bootstrap по одним и тем же test-200 семействам подтверждает, что перенос SaAMPLIFY хуже Henikoff по Z2: разность «модель минус Henikoff» = {model_vs_henikoff_z2[0]:+.6f} [{model_vs_henikoff_z2[1]:+.6f}; {model_vs_henikoff_z2[2]:+.6f}]. Модель также хуже кластеризации, выбранной на validation-200: {model_vs_selected_z2[0]:+.6f} [{model_vs_selected_z2[1]:+.6f}; {model_vs_selected_z2[2]:+.6f}]. От стандартной кластеризации 0,8 её Z2 статистически не отличается: {model_vs_standard_z2[0]:+.6f} [{model_vs_standard_z2[1]:+.6f}; {model_vs_standard_z2[2]:+.6f}]. При этом по representation-weighted RMSE модель лучше стандартной кластеризации: {model_vs_standard_representation[0]:+.4f} [{model_vs_standard_representation[1]:+.4f}; {model_vs_standard_representation[2]:+.4f}]. Положительная разность означает большую ошибку модели, отрицательная — меньшую.

На готовых PANTHER-выравниваниях Henikoff занял {total_henikoff_seconds:.1f} с, попарная кластеризация — {total_cluster_seconds:.1f} с, а вычисление целевых GSC94 по готовым деревьям — {total_gsc_seconds:.1f} с. SaAMPLIFY от сырых последовательностей заняла {embedding_seconds:.1f} с, применение ансамбля из 25 голов — ещё {transfer_seconds:.1f} с; установка программ и загрузка уже закешированной модели в это время не входят.

Эти времена не являются полностью симметричным сравнением «от сырых последовательностей»: PANTHER уже предоставляет выравнивания и деревья, поэтому время их построения для классических методов здесь не измерялось. Время загрузки готового ресурса нельзя подменять временем построения MSA. Для модели, напротив, приведён полный инференс от сырых последовательностей до весов.

![Сравнение выборок и методов]({figure_path.resolve()})

## Почему не другие базы как основная

- **eggNOG v6** значительно шире, но ортологические группы вложены на 1 601 таксономическом уровне; одни и те же последовательности многократно входят в разные группы, а архив деревьев и MSA очень велик. Без отдельного определения уровня выборки «случайное семейство eggNOG» неоднозначно. [eggNOG v6](https://academic.oup.com/nar/article/51/D1/D389/6833261).
- **TreeFam 9** предоставляет деревья и выравнивания, но ограничен животными и основан на старом релизе, поэтому хуже подходит для общей проверки. [TreeFam 9](https://academic.oup.com/nar/article/42/D1/D922/1045764).
- **Pfam** ближе к старой доменной постановке, но не даёт единого готового корпуса укоренённых деревьев для всех семейств. Его стоит использовать второй внешней проверкой, строя деревья по единому заранее зафиксированному протоколу; это уже отдельный эксперимент по чувствительности к построению дерева.

## Ограничения и следующий шаг

PANTHER смещён к референсным геномам и модельным организмам; это репрезентативная выборка каталога семейств, а не естественного изобилия белков в биосфере. Кроме того, перенос PANDIT-модели проверяет устойчивость к смене домена, но не показывает потолок модели, переобученной на PANTHER.

Следующий честный шаг: переобучить ровно зафиксированную архитектуру на train-600 и выбрать эпоху только по validation-200. Текущий test-200 уже раскрыт в эксперименте переноса и остаётся историческим benchmark; его нельзя использовать для выбора архитектуры или заявлять как новый финальный тест. После замораживания переобученной модели нужно один раз оценить её на новых PANTHER-семействах вне текущей 1 000-семейной выборки, продолжив заранее зафиксированную случайную перестановку каталога.
"""
    output_report.write_text(report)
    summary_payload = {
        "panther_size_stats": panther_stats,
        "pandit_size_stats": pandit_stats,
        "exact_overlap_families": overlap_families,
        "technical_exclusions": len(failures),
        "methods": result_methods,
        "figure": str(figure_path),
        "report": str(output_report),
    }
    output_report.with_suffix(".json").write_text(
        json.dumps(summary_payload, indent=2, ensure_ascii=False)
    )
    return summary_payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize the PANTHER external study")
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--classical-dir", type=Path, required=True)
    parser.add_argument("--transfer-dir", type=Path, required=True)
    parser.add_argument("--pandit-rows", type=Path, required=True)
    parser.add_argument("--output-report", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    print(
        json.dumps(
            summarize_panther_external_study(
                args.dataset_dir,
                args.classical_dir,
                args.transfer_dir,
                args.pandit_rows,
                args.output_report,
            ),
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
