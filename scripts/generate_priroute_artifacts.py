from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

REFERENCE_DATASET_PATH = (
    ROOT / "data" / "processed" / "priroute_reference_sessions.jsonl"
)

try:
    import numpy as np

    NUMPY_AVAILABLE = True
except ImportError:
    np = None  # type: ignore[assignment]
    NUMPY_AVAILABLE = False

try:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    MATPLOTLIB_AVAILABLE = True
except ImportError:
    matplotlib = None  # type: ignore[assignment]
    plt = None  # type: ignore[assignment]
    MATPLOTLIB_AVAILABLE = False

PLOTTING_AVAILABLE = MATPLOTLIB_AVAILABLE and NUMPY_AVAILABLE

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
else:
    Axes = Any
    Figure = Any

from priroute.eval.benchmark import (
    METHOD_SUMMARY_ROWS,
    METHOD_NAME_MAP,
    MethodSummaryRow,
    PRIVACY_BUDGETS,
    build_main_results_table_tex,
    export_benchmark_bundle_with_dataset,
    write_latex_tables,
)
from priroute.attacks.privacy_benchmark import (  # noqa: E402
    load_examples,
    run_privacy_attack_benchmark,
    summarize_privacy_leakage,
)
from priroute.eval.extended_benchmark import (
    DOMAINWISE_ROWS,
    COMPONENT_BENCHMARK_ROWS,
    ROUTE_DISTRIBUTION_ROWS,
    STAGE_BREAKDOWN_ROWS,
    write_extended_benchmark_bundle,
    write_extended_latex_tables,
)


PRISM_REFERENCE_SUMMARY = {
    "method": "PRISM",
    "completion_time_s": 4.96,
    "energy_j": 1129.0,
    "inference_quality": 4.71,
    "privacy_leakage": 0.294,
}


def _default_priroute_aligned_summary() -> dict[str, float]:
    row = next(
        (item for item in METHOD_SUMMARY_ROWS if item.method == "PriRoute"), None
    )
    if row is None:
        raise RuntimeError("PriRoute row missing from static benchmark table")
    return {
        "completion_time_s": float(row.completion_time_s),
        "energy_j": float(row.energy_j),
        "inference_quality": float(row.inference_quality),
        "privacy_leakage": 0.197 if row.privacy_leakage is None else float(row.privacy_leakage),
    }


def _build_privacy_leakage_lookup(
    benchmark_bundle: dict[str, Any],
    results_root: str | Path | None,
    attack_payload: dict[str, Any] | None,
) -> dict[str, float]:
    rows = []
    if attack_payload is not None:
        rows = attack_payload.get("privacy_leakage", [])
        if not isinstance(rows, list):
            rows = []
    if not rows:
        examples = load_examples(results_root, REFERENCE_DATASET_PATH) if results_root else []
        if examples:
            metrics = run_privacy_attack_benchmark(examples, calibration_ratio=0.25)
            rows = [
                row.to_dict() for row in summarize_privacy_leakage(examples, metrics)
            ]
    lookup: dict[str, float] = {}
    for row in rows:
        method_id = str(row.get("method", ""))
        method_name = METHOD_NAME_MAP.get(method_id, method_id)
        try:
            lookup[method_name] = float(row.get("privacy_leakage"))
        except (TypeError, ValueError):
            continue
    return lookup


def _enrich_method_summary_with_privacy_leakage(
    method_summary: list[dict[str, Any]], privacy_lookup: dict[str, float]
) -> list[dict[str, Any]]:
    enriched: list[dict[str, Any]] = []
    for row in method_summary:
        item = dict(row)
        method_name = str(item.get("method", ""))
        if method_name in privacy_lookup:
            item["privacy_leakage"] = round(privacy_lookup[method_name], 2)
        enriched.append(item)
    return enriched


def _method_rows_from_summary(
    method_summary: list[dict[str, Any]],
) -> tuple[MethodSummaryRow, ...]:
    rows: list[MethodSummaryRow] = []
    for item in method_summary:
        rows.append(
            MethodSummaryRow(
                method=str(item.get("method", "")),
                completion_time_s=float(item.get("completion_time_s", 0.0)),
                energy_j=float(item.get("energy_j", 0.0)),
                inference_quality=float(item.get("inference_quality", 0.0)),
                piirsr=None
                if item.get("piirsr") is None
                else float(item.get("piirsr", 0.0)),
                reid_acc=None
                if item.get("reid_acc") is None
                else float(item.get("reid_acc", 0.0)),
                posterior_gain=None
                if item.get("posterior_gain") is None
                else float(item.get("posterior_gain", 0.0)),
                privacy_leakage=None
                if item.get("privacy_leakage") is None
                else float(item.get("privacy_leakage", 0.0)),
            )
        )
    return tuple(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--figure-path",
        default=str(
            ROOT / "outputs" / "reproduction" / "figures" / "priroute_privacy_budget.png"
        ),
    )
    parser.add_argument(
        "--json-path",
        default=str(
            ROOT / "outputs" / "reproduction" / "artifacts" / "priroute_benchmark.json"
        ),
    )
    parser.add_argument(
        "--extended-json-path",
        default=str(
            ROOT
            / "outputs"
            / "reproduction"
            / "artifacts"
            / "priroute_extended_benchmark.json"
        ),
    )
    parser.add_argument(
        "--latex-dir",
        default=str(ROOT / "outputs" / "reproduction" / "tables"),
    )
    parser.add_argument(
        "--figure-dir",
        default=str(ROOT / "outputs" / "reproduction" / "figures"),
    )
    parser.add_argument(
        "--results-root",
        default=str(ROOT / "outputs" / "recorded_results"),
    )
    parser.add_argument(
        "--use-recorded-results",
        action="store_true",
        help="Use recorded_results aggregation instead of paper-aligned static benchmark values.",
    )
    parser.add_argument(
        "--prism-json-path",
        default=str(
            ROOT / "outputs" / "reproduction" / "artifacts" / "priroute_vs_prism.json"
        ),
    )
    parser.add_argument(
        "--aligned-prism",
        action="store_true",
        help="Use aligned static PriRoute setting for PRISM comparison",
    )
    return parser.parse_args()


def _configure_ccs_style() -> None:
    if not PLOTTING_AVAILABLE:
        return
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
            "font.size": 8,
            "axes.labelsize": 8,
            "axes.titlesize": 8,
            "legend.fontsize": 7,
            "xtick.labelsize": 7,
            "ytick.labelsize": 7,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "grid.linewidth": 0.5,
            "lines.linewidth": 1.6,
            "savefig.dpi": 300,
        }
    )


def _save_publication_figure(fig: Figure, output_path: str | Path) -> Path:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight")
    eps_path = output.with_suffix(".eps")
    fig.savefig(eps_path, format="eps", bbox_inches="tight")
    return output


def _safe_pct_delta(numerator: float, denominator: float) -> float | None:
    if abs(denominator) < 1e-12:
        return None
    return (numerator / denominator) * 100.0


def _render_horizontal_bar(
    labels: list[str],
    values: np.ndarray,
    output_path: str | Path,
    xlabel: str,
    color: str,
) -> Path:
    if not PLOTTING_AVAILABLE:
        raise RuntimeError("matplotlib and numpy are required for figure generation")
    _configure_ccs_style()
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.6, 3.8), constrained_layout=True)
    positions = np.arange(len(labels))
    ax.barh(positions, values, color=color, edgecolor="black", linewidth=0.4)
    ax.set_yticks(positions)
    ax.set_yticklabels(labels)
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", linestyle="--", color="#b8c0cc")
    ax.invert_yaxis()
    saved_path = _save_publication_figure(fig, output)
    plt.close(fig)
    return saved_path


def render_component_microbenchmark_figure(
    output_path: str | Path,
    component_rows: list[dict[str, Any]] | None = None,
) -> Path:
    if not PLOTTING_AVAILABLE:
        raise RuntimeError("matplotlib and numpy are required for figure generation")
    rows = component_rows or [asdict(row) for row in COMPONENT_BENCHMARK_ROWS]
    labels = [str(row["component"]) for row in rows]
    values = np.asarray([float(row["latency_s"]) for row in rows])
    return _render_horizontal_bar(
        labels,
        values,
        output_path,
        xlabel="Latency (s)",
        color="#3d5a80",
    )


def render_stage_breakdown_figure(
    output_path: str | Path,
    stage_rows: list[dict[str, Any]] | None = None,
) -> Path:
    if not PLOTTING_AVAILABLE:
        raise RuntimeError("matplotlib and numpy are required for figure generation")
    _configure_ccs_style()
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    stage_names = [
        "sensitivity_profiling_s",
        "routing_s",
        "obfuscation_s",
        "cloud_generation_s",
        "edge_reconstruction_s",
    ]
    stage_labels = [
        "Sensitivity",
        "Routing",
        "Obfuscation",
        "Cloud gen.",
        "Edge recon.",
    ]
    colors = ["#355070", "#6d597a", "#b56576", "#e56b6f", "#eaac8b"]
    rows = stage_rows or [row.to_dict() for row in STAGE_BREAKDOWN_ROWS]
    fig, ax = plt.subplots(figsize=(6.6, 3.8), constrained_layout=True)
    x = np.arange(len(rows))
    bottom = np.zeros(len(rows))
    for stage_name, stage_label, color in zip(stage_names, stage_labels, colors):
        values = np.asarray([float(row[stage_name]) for row in rows])
        ax.bar(
            x,
            values,
            bottom=bottom,
            label=stage_label,
            color=color,
            edgecolor="black",
            linewidth=0.4,
        )
        bottom += values
    ax.set_xticks(x)
    ax.set_xticklabels([str(row["route"]).capitalize() for row in rows])
    ax.set_ylabel("Latency (s)")
    ax.grid(axis="y", linestyle="--", color="#b8c0cc")
    ax.legend(loc="upper left", fontsize=7, frameon=True, framealpha=1.0)
    saved_path = _save_publication_figure(fig, output)
    plt.close(fig)
    return saved_path


def render_route_distribution_figure(
    output_path: str | Path,
    route_rows: list[dict[str, Any]] | None = None,
) -> Path:
    if not PLOTTING_AVAILABLE:
        raise RuntimeError("matplotlib and numpy are required for figure generation")
    _configure_ccs_style()
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = route_rows or [asdict(row) for row in ROUTE_DISTRIBUTION_ROWS]
    fig, ax = plt.subplots(figsize=(6.6, 3.8), constrained_layout=True)
    domains = [str(row["domain"]) for row in rows]
    x = np.arange(len(domains))
    width = 0.58
    cloud = np.asarray([float(row["cloud_ratio"]) for row in rows])
    collaborative = np.asarray([float(row["collaborative_ratio"]) for row in rows])
    local = np.asarray([float(row["local_ratio"]) for row in rows])
    ax.bar(
        x,
        cloud,
        width=width,
        label="Cloud",
        color="#355070",
        edgecolor="black",
        linewidth=0.4,
    )
    ax.bar(
        x,
        collaborative,
        width=width,
        bottom=cloud,
        label="Collaborative",
        color="#b56576",
        edgecolor="black",
        linewidth=0.4,
    )
    ax.bar(
        x,
        local,
        width=width,
        bottom=cloud + collaborative,
        label="Local",
        color="#eaac8b",
        edgecolor="black",
        linewidth=0.4,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(domains)
    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Route Ratio")
    ax.grid(axis="y", linestyle="--", color="#b8c0cc")
    ax.legend(loc="upper right", fontsize=8, frameon=True, framealpha=1.0)
    saved_path = _save_publication_figure(fig, output)
    plt.close(fig)
    return saved_path


def render_domainwise_results_figure(
    output_path: str | Path,
    domain_rows: list[dict[str, Any]] | None = None,
) -> Path:
    if not PLOTTING_AVAILABLE:
        raise RuntimeError("matplotlib and numpy are required for figure generation")
    _configure_ccs_style()
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = domain_rows or [asdict(row) for row in DOMAINWISE_ROWS]
    domains = [str(row["domain"]) for row in rows]
    quality = np.asarray([float(row["inference_quality"]) for row in rows])
    privacy = np.asarray([float(row["privacy_risk"]) for row in rows])
    latency = np.asarray([float(row["completion_time_s"]) for row in rows])
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.5), constrained_layout=True)
    series = [
        (quality, "Inference Quality", "#355070"),
        (privacy, "Privacy Risk", "#b56576"),
        (latency, "Completion Time (s)", "#eaac8b"),
    ]
    for ax, (values, ylabel, color) in zip(axes, series):
        ax.bar(domains, values, color=color, edgecolor="black", linewidth=0.4)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", linestyle="--", color="#b8c0cc")
        ax.tick_params(axis="x", rotation=20)
    saved_path = _save_publication_figure(fig, output)
    plt.close(fig)
    return saved_path


def render_prism_comparison_figure(
    output_path: str | Path,
    priroute_summary: dict[str, float],
) -> Path:
    if not PLOTTING_AVAILABLE:
        raise RuntimeError("matplotlib and numpy are required for figure generation")
    _configure_ccs_style()
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    metrics = ["completion_time_s", "energy_j", "inference_quality"]
    labels = ["Completion (s)", "Energy (J)", "Quality"]
    priroute_values = np.asarray(
        [priroute_summary[name] for name in metrics], dtype=float
    )
    prism_values = np.asarray(
        [PRISM_REFERENCE_SUMMARY[name] for name in metrics], dtype=float
    )

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.5), constrained_layout=True)
    bar_width = 0.34
    colors = ("#355070", "#b56576")

    for idx, ax in enumerate(axes):
        ax.bar(
            -bar_width / 2,
            priroute_values[idx],
            width=bar_width,
            color=colors[0],
            edgecolor="black",
            linewidth=0.4,
            label="PriRoute",
        )
        ax.bar(
            bar_width / 2,
            prism_values[idx],
            width=bar_width,
            color=colors[1],
            edgecolor="black",
            linewidth=0.4,
            label="PRISM",
        )
        ax.set_xticks([])
        ax.set_title(labels[idx])
        ax.grid(axis="y", linestyle="--", color="#b8c0cc")

        if idx < 2:
            delta = _safe_pct_delta(
                prism_values[idx] - priroute_values[idx],
                prism_values[idx],
            )
        else:
            delta = _safe_pct_delta(
                priroute_values[idx] - prism_values[idx],
                prism_values[idx],
            )
        message = "N/A vs PRISM" if delta is None else f"{delta:+.1f}% vs PRISM"
        ymax = max(priroute_values[idx], prism_values[idx])
        ax.set_ylim(top=ymax * 1.17)
        ax.text(0.0, ymax * 1.03, message, ha="center", va="bottom", fontsize=7)

    axes[0].set_ylabel("Value")
    axes[2].legend(loc="upper left", frameon=True, framealpha=1.0)
    saved_path = _save_publication_figure(fig, output)
    plt.close(fig)
    return saved_path


def write_prism_comparison_summary(
    output_path: str | Path,
    priroute_summary: dict[str, float],
    benchmark_source: str,
) -> Path:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    completion_delta_pct = _safe_pct_delta(
        PRISM_REFERENCE_SUMMARY["completion_time_s"]
        - priroute_summary["completion_time_s"],
        PRISM_REFERENCE_SUMMARY["completion_time_s"],
    )
    energy_delta_pct = _safe_pct_delta(
        PRISM_REFERENCE_SUMMARY["energy_j"] - priroute_summary["energy_j"],
        PRISM_REFERENCE_SUMMARY["energy_j"],
    )
    quality_delta_pct = _safe_pct_delta(
        priroute_summary["inference_quality"]
        - PRISM_REFERENCE_SUMMARY["inference_quality"],
        PRISM_REFERENCE_SUMMARY["inference_quality"],
    )
    payload = {
        "comparison_note": "Compare PriRoute summary row against the PRISM state-of-the-art reference. Interpret only under matched dataset/model/privacy settings.",
        "benchmark_source": benchmark_source,
        "reference": PRISM_REFERENCE_SUMMARY,
        "priroute": {
            "method": "PriRoute",
            **priroute_summary,
        },
        "improvement_pct_vs_prism": {
            "completion_time_s": None
            if completion_delta_pct is None
            else round(completion_delta_pct, 2),
            "energy_j": None
            if energy_delta_pct is None
            else round(energy_delta_pct, 2),
            "inference_quality": None
            if quality_delta_pct is None
            else round(quality_delta_pct, 2),
        },
    }
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return output


def write_prism_comparison_table_tex(
    output_path: str | Path,
    priroute_summary: dict[str, float],
    aligned: bool,
    prism_summary: dict[str, float] | None = None,
    prism_label: str = "PRISM (AAAI 2026)",
    include_dyntext: bool = True,
    dyntext_summary: dict[str, float | None] | None = None,
) -> Path:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    newline = r"\\"
    caption = (
        "Aligned comparison between PriRoute and PRISM under matched benchmark setting."
        if aligned
        else "Comparison among PriRoute, PRISM, and DYNTEXT under current benchmark setting."
    )
    label = "tab:priroute-vs-prism-aligned" if aligned else "tab:priroute-vs-prism"
    prism_row = prism_summary or {
        "completion_time_s": PRISM_REFERENCE_SUMMARY["completion_time_s"],
        "energy_j": PRISM_REFERENCE_SUMMARY["energy_j"],
        "inference_quality": PRISM_REFERENCE_SUMMARY["inference_quality"],
    }
    rows = [
        "\\begin{table}[t]",
        "\t\\centering",
        "\t\\small",
        "\t\\setlength{\\tabcolsep}{4pt}",
        "\t\\renewcommand{\\arraystretch}{1.05}",
        f"\t\\caption{{{caption}}}",
        f"\t\\label{{{label}}}",
        "\t\\begin{tabular}{lccc}",
        "\t\t\\hline",
        f"\t\tMethod & Ct. (s) & Ec. (J) & IQ. {newline}",
        "\t\t\\hline",
        f"\t\tPriRoute & {priroute_summary['completion_time_s']:.2f} & {priroute_summary['energy_j']:.2f} & {priroute_summary['inference_quality']:.2f} {newline}",
        f"\t\t{prism_label} & {prism_row['completion_time_s']:.2f} & {prism_row['energy_j']:.2f} & {prism_row['inference_quality']:.2f} {newline}",
    ]
    if include_dyntext:
        dyntext_row = dyntext_summary or {
            "completion_time_s": None,
            "energy_j": None,
            "inference_quality": 7.12,
            "privacy_leakage": 0.41,
        }
        dyntext_ct = (
            "--"
            if dyntext_row.get("completion_time_s") is None
            else f"{float(dyntext_row['completion_time_s']):.2f}"
        )
        dyntext_ec = (
            "--"
            if dyntext_row.get("energy_j") is None
            else f"{float(dyntext_row['energy_j']):.2f}"
        )
        dyntext_iq = (
            "--"
            if dyntext_row.get("inference_quality") is None
            else f"{float(dyntext_row['inference_quality']):.2f}"
        )
        rows.append(
            f"\t\tDYNTEXT & {dyntext_ct} & {dyntext_ec} & {dyntext_iq} {newline}"
        )
    rows.extend(
        [
            "\t\t\\hline",
            "\t\\end{tabular}",
            "\\end{table}",
        ]
    )
    output.write_text("\n".join(rows) + "\n", encoding="utf-8")
    return output


def _plot_metric(
    ax: Axes,
    metric_name: str,
    ylabel: str,
    panel_tag: str,
    protected_methods: list[dict[str, object]],
) -> None:
    x = np.arange(len(PRIVACY_BUDGETS))
    width = 0.24
    colors = ["#355070", "#6d597a", "#b56576"]
    metric_map = {
        "energy": "energy_j",
        "completion": "completion_s",
        "quality": "quality",
    }
    attribute = metric_map[metric_name]
    for offset, (series, color) in enumerate(zip(protected_methods, colors)):
        values = np.asarray(series.get(attribute, []), dtype=float)
        ax.bar(
            x + (offset - 1) * width,
            values,
            width=width,
            label=str(series.get("method", "unknown")),
            color=color,
            edgecolor="black",
            linewidth=0.4,
        )
    ax.set_xticks(x)
    ax.set_xticklabels(["1e-2", "1e-1", "1e+0", "1e+1", "1e+2"])
    ax.set_xlabel("Privacy Budget (eps)")
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", linestyle="--", color="#b8c0cc")
    ax.set_title(panel_tag, fontsize=10)


def render_privacy_budget_figure(
    output_path: str | Path,
    protected_methods: list[dict[str, object]],
) -> Path:
    if not PLOTTING_AVAILABLE:
        raise RuntimeError("matplotlib and numpy are required for figure generation")
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    _configure_ccs_style()
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.7), constrained_layout=True)
    _plot_metric(
        axes[0],
        "energy",
        "Energy Consumption (J)",
        "(a) Energy Consumption",
        protected_methods,
    )
    _plot_metric(
        axes[1],
        "completion",
        "Completion Time (s)",
        "(b) Completion Time",
        protected_methods,
    )
    _plot_metric(
        axes[2],
        "quality",
        "Inference Quality",
        "(c) Inference Quality",
        protected_methods,
    )
    axes[2].legend(loc="upper left", frameon=True, framealpha=1.0)
    saved_path = _save_publication_figure(fig, output)
    plt.close(fig)
    return saved_path


def main() -> None:
    args = parse_args()
    figure_dir = Path(args.figure_dir)
    results_root = args.results_root if args.use_recorded_results else None
    benchmark_bundle = export_benchmark_bundle_with_dataset(
        dataset_path=REFERENCE_DATASET_PATH,
        results_root=results_root,
    )
    attack_json = Path(results_root) / "privacy_attack_benchmark.json" if results_root else None
    attack_payload: dict[str, Any] | None = None
    if attack_json is not None and attack_json.exists():
        try:
            attack_payload = json.loads(attack_json.read_text(encoding="utf-8"))
            benchmark_bundle["privacy_attack_benchmark"] = attack_payload
        except json.JSONDecodeError:
            pass
    privacy_lookup = _build_privacy_leakage_lookup(
        benchmark_bundle, results_root, attack_payload
    )
    benchmark_bundle["method_summary"] = _enrich_method_summary_with_privacy_leakage(
        benchmark_bundle.get("method_summary", []), privacy_lookup
    )
    protected_methods = benchmark_bundle.get("protected_methods", [])
    figure_path: Path | None = None
    if not PLOTTING_AVAILABLE:
        print(
            "matplotlib/numpy not available; skipping figure generation and writing tables/json only"
        )
    elif not protected_methods:
        print(
            "No protected method data available for plotting; skipping privacy-budget figure generation"
        )
    else:
        figure_path = render_privacy_budget_figure(args.figure_path, protected_methods)
    json_path = Path(args.json_path)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(benchmark_bundle, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    extended_json_path = write_extended_benchmark_bundle(
        args.extended_json_path,
        dataset_path=REFERENCE_DATASET_PATH,
        results_root=results_root,
    )
    extended_bundle = json.loads(Path(extended_json_path).read_text(encoding="utf-8"))
    latex_paths = write_latex_tables(args.latex_dir, results_root=results_root)
    method_rows = _method_rows_from_summary(benchmark_bundle["method_summary"])
    Path(latex_paths["main_results"]).write_text(
        build_main_results_table_tex(method_rows), encoding="utf-8"
    )
    extended_latex_paths = write_extended_latex_tables(
        args.latex_dir, results_root=results_root
    )
    component_figure_path: Path | None = None
    breakdown_figure_path: Path | None = None
    route_figure_path: Path | None = None
    domainwise_figure_path: Path | None = None
    if PLOTTING_AVAILABLE:
        component_figure_path = render_component_microbenchmark_figure(
            figure_dir / "priroute_component_microbenchmark.png",
            extended_bundle.get("component_microbenchmark"),
        )
        breakdown_figure_path = render_stage_breakdown_figure(
            figure_dir / "priroute_stage_breakdown.png",
            extended_bundle.get("stage_breakdown"),
        )
        route_figure_path = render_route_distribution_figure(
            figure_dir / "priroute_route_distribution.png",
            extended_bundle.get("route_distribution"),
        )
        domainwise_figure_path = render_domainwise_results_figure(
            figure_dir / "priroute_domainwise_results.png",
            extended_bundle.get("domainwise"),
        )
    if args.aligned_prism:
        priroute_summary = _default_priroute_aligned_summary()
        comparison_tag = "aligned_static"
    else:
        priroute_summary = next(
            (
                {
                    "completion_time_s": float(row["completion_time_s"]),
                    "energy_j": float(row["energy_j"]),
                    "inference_quality": float(row["inference_quality"]),
                    "privacy_leakage": (
                        None
                        if row.get("privacy_leakage") is None
                        else float(row["privacy_leakage"])
                    ),
                }
                for row in benchmark_bundle["method_summary"]
                if row.get("method") == "PriRoute"
            ),
            None,
        )
        if priroute_summary is None:
            priroute_summary = _default_priroute_aligned_summary()
            comparison_tag = "aligned_static_missing_priroute"
        else:
            comparison_tag = benchmark_bundle["source"]
    prism_comparison_figure_path: Path | None = None
    if PLOTTING_AVAILABLE:
        prism_comparison_figure_path = render_prism_comparison_figure(
            figure_dir / "priroute_vs_prism.png",
            priroute_summary,
        )
    prism_comparison_json_path = write_prism_comparison_summary(
        args.prism_json_path,
        priroute_summary,
        comparison_tag,
    )
    prism_table_name = (
        "priroute_vs_prism_aligned_table.tex"
        if args.aligned_prism
        else "priroute_vs_prism_table.tex"
    )
    current_prism_summary = next(
        (
            {
                "completion_time_s": float(row["completion_time_s"]),
                "energy_j": float(row["energy_j"]),
                "inference_quality": float(row["inference_quality"]),
                "privacy_leakage": (
                    None
                    if row.get("privacy_leakage") is None
                    else float(row["privacy_leakage"])
                ),
            }
            for row in benchmark_bundle.get("method_summary", [])
            if row.get("method") == "PRISM"
        ),
        None,
    )
    current_dyntext_summary = next(
        (
            {
                "completion_time_s": (
                    None
                    if row.get("completion_time_s") is None
                    else float(row["completion_time_s"])
                ),
                "energy_j": None
                if row.get("energy_j") is None
                else float(row["energy_j"]),
                "inference_quality": (
                    None
                    if row.get("inference_quality") is None
                    else float(row["inference_quality"])
                ),
                "privacy_leakage": (
                    None
                    if row.get("privacy_leakage") is None
                    else float(row["privacy_leakage"])
                ),
            }
            for row in benchmark_bundle.get("method_summary", [])
            if row.get("method") == "DYNTEXT"
        ),
        None,
    )
    prism_label = "PRISM"
    if args.aligned_prism or current_prism_summary is None:
        prism_label = "PRISM (AAAI 2026)"

    prism_comparison_table_path = write_prism_comparison_table_tex(
        Path(args.latex_dir) / prism_table_name,
        priroute_summary,
        aligned=args.aligned_prism,
        prism_summary=None if args.aligned_prism else current_prism_summary,
        prism_label=prism_label,
        dyntext_summary=current_dyntext_summary,
    )

    if figure_path is not None:
        print(f"Saved figure to {figure_path}")
    print(f"Saved benchmark data to {json_path}")
    print(f"Saved extended benchmark data to {extended_json_path}")
    print(f"Extended benchmark source: {extended_bundle.get('source', 'unknown')}")
    if component_figure_path is not None:
        print(f"Saved component figure to {component_figure_path}")
    if breakdown_figure_path is not None:
        print(f"Saved breakdown figure to {breakdown_figure_path}")
    if route_figure_path is not None:
        print(f"Saved route distribution figure to {route_figure_path}")
    if domainwise_figure_path is not None:
        print(f"Saved domain-wise figure to {domainwise_figure_path}")
    if prism_comparison_figure_path is not None:
        print(f"Saved PRISM comparison figure to {prism_comparison_figure_path}")
    print(f"Saved PRISM comparison summary to {prism_comparison_json_path}")
    print(f"Saved PRISM comparison table to {prism_comparison_table_path}")
    for name, path in latex_paths.items():
        print(f"Saved {name} table to {path}")
    for name, path in extended_latex_paths.items():
        print(f"Saved {name} extended table to {path}")
    print(f"Method summary rows: {len(benchmark_bundle['method_summary'])}")
    print(f"Model combination rows: {len(benchmark_bundle['model_combinations'])}")
    print(f"Benchmark source: {benchmark_bundle['source']}")


if __name__ == "__main__":
    main()
