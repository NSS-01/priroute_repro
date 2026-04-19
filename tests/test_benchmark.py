from __future__ import annotations

import importlib.util
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from priroute.eval.benchmark import (
    METHOD_SUMMARY_ROWS,
    PROTECTED_METHOD_SERIES,
    SOTA_COMPARISON_ROWS,
    _energy_from_metrics,
    build_dataset_manifest,
    build_main_results_table_tex,
    build_model_pairs_table_tex,
    build_sota_table_tex,
    export_benchmark_bundle,
    export_benchmark_bundle_with_dataset,
    validate_benchmark_tables,
    write_latex_tables,
    write_benchmark_bundle,
)
from priroute.eval.host_power import annotate_results_with_measured_energy
from priroute.eval.extended_benchmark import (
    ABLATION_ROWS,
    ATTACK_ROWS,
    COMPONENT_BENCHMARK_ROWS,
    DOMAINWISE_ROWS,
    ROUTE_DISTRIBUTION_ROWS,
    STAGE_BREAKDOWN_ROWS,
    build_ablation_table_tex,
    build_attack_table_tex,
    build_component_microbenchmark_table_tex,
    build_domainwise_table_tex,
    export_extended_benchmark_bundle,
    write_extended_benchmark_bundle,
    write_extended_latex_tables,
)


class BenchmarkTests(unittest.TestCase):
    def test_no_windows_absolute_paths_in_source(self) -> None:
        windows_abs_path_pattern = re.compile(r"\b[A-Za-z]:[\\/]")
        scanned_roots = [
            ROOT / "src",
            ROOT / "scripts",
            ROOT / "tests",
        ]
        allowed_suffixes = {".py", ".md", ".toml", ".json", ".yml", ".yaml", ".txt"}

        hits: list[str] = []
        for base in scanned_roots:
            for path in base.rglob("*"):
                if not path.is_file() or path.suffix.lower() not in allowed_suffixes:
                    continue
                text = path.read_text(encoding="utf-8")
                if windows_abs_path_pattern.search(text):
                    rel = path.relative_to(ROOT)
                    hits.append(str(rel))

        self.assertEqual(
            hits,
            [],
            f"Found hardcoded Windows absolute paths in: {', '.join(hits)}",
        )

    def test_cloud_only_energy_counts_idle_and_transmission_costs(self) -> None:
        energy = _energy_from_metrics(
            {
                "edge_latency_ms": 0.0,
                "cloud_latency_ms": 10000.0,
                "total_latency_ms": 10000.0,
                "upload_bytes": 1_048_576.0,
                "cloud_response_bytes": 524_288.0,
            }
        )
        assert energy is not None
        self.assertAlmostEqual(energy, 60.6, places=2)

    def test_privacy_budget_series_are_valid(self) -> None:
        validate_benchmark_tables()
        for series in PROTECTED_METHOD_SERIES:
            self.assertEqual(len(series.energy_j), 5)
            self.assertEqual(len(series.completion_s), 5)
            self.assertEqual(len(series.quality), 5)

    def test_write_benchmark_bundle_emits_expected_payload(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            output = write_benchmark_bundle(Path(tmpdir) / "benchmark.json")
            payload = json.loads(output.read_text(encoding="utf-8"))

        exported = export_benchmark_bundle()
        self.assertEqual(payload, exported)
        self.assertEqual(len(payload["method_summary"]), 5)
        self.assertEqual(len(payload["sota_comparison"]), 3)
        self.assertEqual(len(payload["model_combinations"]), 8)

    def test_default_benchmark_bundle_prefers_paper_aligned_static_values(self) -> None:
        payload = export_benchmark_bundle_with_dataset()
        self.assertEqual(payload["source"], "fallback_static")
        self.assertEqual(payload["method_summary"][0]["method"], "PriRoute")
        self.assertEqual(payload["method_summary"][0]["completion_time_s"], 9.07)

    def test_default_extended_bundle_prefers_paper_aligned_static_values(self) -> None:
        payload = export_extended_benchmark_bundle()
        self.assertEqual(payload["source"], "fallback_static")
        self.assertEqual(payload["ablation"][0]["variant"], "PriRoute")
        self.assertEqual(payload["ablation"][0]["completion_time_s"], 9.07)

    def test_latex_table_generation_matches_reference_rows(self) -> None:
        main_table = build_main_results_table_tex()
        model_table = build_model_pairs_table_tex()
        sota_table = build_sota_table_tex()

        self.assertIn("PIIRSR", main_table)
        self.assertIn("PriRoute      & 9.07", main_table)
        self.assertIn("Cloud-Only    & 9.07", main_table)
        self.assertIn("L1 + S2", model_table)
        self.assertIn("L2 + S4", model_table)
        self.assertIn("0.037", model_table)
        self.assertIn("ProSan", sota_table)
        self.assertIn("L1 denotes GPT-4o", model_table)

    def test_write_latex_tables_emits_both_inputs(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            outputs = write_latex_tables(tmpdir)

            self.assertTrue(outputs["main_results"].exists())
            self.assertTrue(outputs["model_pairs"].exists())
            self.assertTrue(outputs["sota_results"].exists())
            self.assertIn(
                "\\label{tab:main-results}",
                outputs["main_results"].read_text(encoding="utf-8"),
            )
            self.assertIn(
                "\\label{tab:model-pairs}",
                outputs["model_pairs"].read_text(encoding="utf-8"),
            )
            self.assertIn(
                "\\label{tab:sota-results}",
                outputs["sota_results"].read_text(encoding="utf-8"),
            )

    def test_dynamic_latex_table_includes_recorded_methods(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            outputs = write_latex_tables(
                tmpdir,
                results_root=Path(__file__).resolve().parents[1]
                / "outputs"
                / "recorded_results",
            )
            main_table = outputs["main_results"].read_text(encoding="utf-8")

        self.assertIn("PRISM-style", main_table)
        self.assertIn("Uniform Abstraction (legacy)", main_table)

    def test_reference_dataset_builder_generates_160_unique_prompts(self) -> None:
        script_path = (
            Path(__file__).resolve().parents[1]
            / "scripts"
            / "build_priroute_reference_dataset.py"
        )
        spec = importlib.util.spec_from_file_location(
            "build_priroute_reference_dataset", script_path
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        with tempfile.TemporaryDirectory() as tmpdir:
            setattr(module, "OUTPUT_PATH", Path(tmpdir) / "reference.jsonl")
            module.main()
            rows = [
                json.loads(line)
                for line in getattr(module, "OUTPUT_PATH")
                .read_text(encoding="utf-8")
                .splitlines()
                if line.strip()
            ]

        self.assertEqual(len(rows), 160)
        prompts_by_domain: dict[str, set[str]] = {}
        for row in rows:
            prompts_by_domain.setdefault(row["domain"], set()).add(row["prompt"])
        self.assertEqual(
            {domain: len(prompts) for domain, prompts in prompts_by_domain.items()},
            {"tourism": 40, "medical": 40, "banking": 40, "general": 40},
        )

    def test_dataset_manifest_records_path_row_count_and_hash(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            dataset_path = Path(tmpdir) / "dataset.jsonl"
            dataset_path.write_text('{"id": 1}\n{"id": 2}\n', encoding="utf-8")

            manifest = build_dataset_manifest(dataset_path)
            bundle = export_benchmark_bundle_with_dataset(dataset_path)

        self.assertEqual(manifest["row_count"], 2)
        self.assertEqual(manifest["path"], dataset_path.name)
        self.assertEqual(bundle["dataset"]["row_count"], 2)
        self.assertIn("sha256", bundle["dataset"])

    def test_extended_bundle_contains_core_sections(self) -> None:
        bundle = export_extended_benchmark_bundle()
        self.assertIn("source", bundle)
        self.assertEqual(
            len(bundle["component_microbenchmark"]), len(COMPONENT_BENCHMARK_ROWS)
        )
        self.assertEqual(len(bundle["stage_breakdown"]), len(STAGE_BREAKDOWN_ROWS))
        self.assertEqual(
            len(bundle["route_distribution"]), len(ROUTE_DISTRIBUTION_ROWS)
        )
        self.assertEqual(len(bundle["ablation"]), len(ABLATION_ROWS))
        self.assertEqual(len(bundle["domainwise"]), len(DOMAINWISE_ROWS))
        self.assertEqual(len(bundle["attack"]), len(ATTACK_ROWS))

    def test_extended_artifact_writers_emit_expected_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            json_path = write_extended_benchmark_bundle(Path(tmpdir) / "extended.json")
            table_paths = write_extended_latex_tables(tmpdir)
            payload = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertIn("component_microbenchmark", payload)
            self.assertTrue(table_paths["component_microbenchmark"].exists())
            self.assertTrue(table_paths["ablation"].exists())
            self.assertTrue(table_paths["domainwise"].exists())
            self.assertTrue(table_paths["attack"].exists())
            self.assertIn(
                "\\label{tab:component-microbenchmark}",
                table_paths["component_microbenchmark"].read_text(encoding="utf-8"),
            )

    def test_component_table_matches_reference_values(self) -> None:
        table = build_component_microbenchmark_table_tex()
        self.assertIn("Sensitivity profiling", table)
        self.assertIn("Cloud sketch generation", table)

    def test_extended_tables_include_new_sections(self) -> None:
        self.assertIn("w/o ADRE", build_ablation_table_tex())
        self.assertIn("Tourism", build_domainwise_table_tex())
        self.assertIn("Cloud-Only", build_attack_table_tex())

    def test_benchmark_bundle_uses_results_jsonl_when_available(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            priroute_dir = root / "priroute"
            edge_dir = root / "direct_edge"
            cloud_dir = root / "direct_cloud"
            priroute_dir.mkdir(parents=True, exist_ok=True)
            edge_dir.mkdir(parents=True, exist_ok=True)
            cloud_dir.mkdir(parents=True, exist_ok=True)
            priroute_row = {
                "method": "priroute",
                "metrics": {
                    "total_latency_ms": 5000.0,
                    "edge_latency_ms": 2000.0,
                    "inference_quality": 7.2,
                },
                "metadata": {
                    "cloud_model": "qwen-max",
                    "edge_model": "Qwen2.5-1.5B-Instruct",
                },
            }
            edge_row = {
                "method": "direct_edge",
                "metrics": {
                    "total_latency_ms": 8000.0,
                    "edge_latency_ms": 8000.0,
                    "token_overlap": 0.5,
                },
                "metadata": {
                    "cloud_model": "qwen-max",
                    "edge_model": "Qwen2.5-1.5B-Instruct",
                },
            }
            cloud_row = {
                "method": "direct_cloud",
                "metrics": {
                    "total_latency_ms": 6000.0,
                    "cloud_latency_ms": 6000.0,
                    "edge_latency_ms": 0.0,
                    "inference_quality": 7.4,
                    "upload_bytes": 1024.0,
                    "cloud_response_bytes": 2048.0,
                },
            }
            (priroute_dir / "results.jsonl").write_text(
                json.dumps(priroute_row) + "\n", encoding="utf-8"
            )
            (edge_dir / "results.jsonl").write_text(
                json.dumps(edge_row) + "\n", encoding="utf-8"
            )
            (cloud_dir / "results.jsonl").write_text(
                json.dumps(cloud_row) + "\n", encoding="utf-8"
            )

            bundle = export_benchmark_bundle_with_dataset(results_root=root)

        self.assertEqual(bundle["source"], "aggregated_results_jsonl")
        summary_rows = bundle["method_summary"]
        methods = {row["method"] for row in summary_rows}
        self.assertIn("PriRoute", methods)
        self.assertIn("Edge-Only", methods)
        self.assertIn("Cloud-Only", methods)
        cloud_summary = next(
            row for row in summary_rows if row["method"] == "Cloud-Only"
        )
        self.assertGreater(cloud_summary["energy_j"], 0.0)
        self.assertEqual(len(bundle["model_combinations"]), 1)

    def test_benchmark_bundle_prefers_measured_energy_when_annotated(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            cloud_dir = root / "direct_cloud"
            cloud_dir.mkdir(parents=True, exist_ok=True)
            results_path = cloud_dir / "results.jsonl"

            rows = [
                {
                    "method": "direct_cloud",
                    "metrics": {
                        "total_latency_ms": 1000.0,
                        "cloud_latency_ms": 1000.0,
                        "edge_latency_ms": 0.0,
                        "inference_quality": 5.0,
                    },
                },
                {
                    "method": "direct_cloud",
                    "metrics": {
                        "total_latency_ms": 3000.0,
                        "cloud_latency_ms": 3000.0,
                        "edge_latency_ms": 0.0,
                        "inference_quality": 7.0,
                    },
                },
            ]
            with results_path.open("w", encoding="utf-8") as handle:
                for row in rows:
                    handle.write(json.dumps(row) + "\n")

            annotate_results_with_measured_energy(results_path, total_energy_j=40.0)
            bundle = export_benchmark_bundle_with_dataset(results_root=root)

        cloud_summary = next(
            row for row in bundle["method_summary"] if row["method"] == "Cloud-Only"
        )
        self.assertEqual(cloud_summary["energy_j"], 20.0)

    def test_extended_bundle_uses_results_jsonl_when_available(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            priroute_dir = root / "priroute"
            cloud_dir = root / "direct_cloud"
            priroute_dir.mkdir(parents=True, exist_ok=True)
            cloud_dir.mkdir(parents=True, exist_ok=True)
            priroute_rows = [
                {
                    "request_id": "medical-1",
                    "method": "priroute",
                    "route": "medium",
                    "metrics": {
                        "total_latency_ms": 4000.0,
                        "edge_latency_ms": 1000.0,
                        "cloud_latency_ms": 3000.0,
                        "inference_quality": 6.5,
                        "sensitivity_profiling_ms": 100.0,
                        "routing_ms": 50.0,
                        "obfuscation_ms": 70.0,
                        "cloud_generation_ms": 3000.0,
                        "edge_reconstruction_ms": 1000.0,
                        "upload_bytes": 2048.0,
                        "cloud_response_bytes": 1024.0,
                        "attribute_recovery_risk": 0.2,
                        "session_linkage_risk": 0.3,
                    },
                    "risk_summary": {"memory": 0.4},
                },
                {
                    "request_id": "tourism-2",
                    "method": "priroute",
                    "route": "low",
                    "metrics": {
                        "total_latency_ms": 2000.0,
                        "edge_latency_ms": 200.0,
                        "cloud_latency_ms": 1800.0,
                        "inference_quality": 7.0,
                        "sensitivity_profiling_ms": 80.0,
                        "routing_ms": 30.0,
                        "obfuscation_ms": 20.0,
                        "cloud_generation_ms": 1800.0,
                        "edge_reconstruction_ms": 200.0,
                        "upload_bytes": 1024.0,
                        "cloud_response_bytes": 512.0,
                        "attribute_recovery_risk": 0.1,
                        "session_linkage_risk": 0.2,
                    },
                    "risk_summary": {"memory": 0.3},
                },
            ]
            cloud_row = {
                "request_id": "tourism-9",
                "method": "direct_cloud",
                "metrics": {
                    "total_latency_ms": 1200.0,
                    "edge_latency_ms": 0.0,
                    "attribute_recovery_risk": 0.6,
                    "session_linkage_risk": 0.5,
                },
                "risk_summary": {"memory": 0.7},
            }
            (priroute_dir / "results.jsonl").write_text(
                "\n".join(json.dumps(row) for row in priroute_rows) + "\n",
                encoding="utf-8",
            )
            (cloud_dir / "results.jsonl").write_text(
                json.dumps(cloud_row) + "\n", encoding="utf-8"
            )

            bundle = export_extended_benchmark_bundle(results_root=root)
            table_paths = write_extended_latex_tables(
                root / "tables", results_root=root
            )
            domainwise_table = table_paths["domainwise"].read_text(encoding="utf-8")

        self.assertEqual(bundle["source"], "aggregated_results_jsonl")
        self.assertEqual(len(bundle["domainwise"]), 2)
        self.assertEqual(len(bundle["route_distribution"]), 2)
        attack_methods = {row["method"] for row in bundle["attack"]}
        self.assertIn("PriRoute", attack_methods)
        self.assertIn("Cloud-Only", attack_methods)
        self.assertIn("Medical", domainwise_table)

    def test_extended_bundle_uses_dynamic_ablation_results_when_available(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            priroute_dir = root / "ablations" / "priroute" / "priroute"
            adre_dir = root / "ablations" / "w_o_ADRE" / "priroute"
            priroute_dir.mkdir(parents=True, exist_ok=True)
            adre_dir.mkdir(parents=True, exist_ok=True)
            priroute_rows = [
                {
                    "method": "priroute",
                    "metrics": {
                        "total_latency_ms": 4000.0,
                        "edge_latency_ms": 1000.0,
                        "cloud_latency_ms": 3000.0,
                        "inference_quality": 7.0,
                        "attribute_recovery_risk": 0.1,
                        "session_linkage_risk": 0.2,
                    },
                    "risk_summary": {"memory": 0.3},
                    "metadata": {"ablation_label": "PriRoute"},
                }
            ]
            adre_rows = [
                {
                    "method": "priroute",
                    "metrics": {
                        "total_latency_ms": 5000.0,
                        "edge_latency_ms": 1000.0,
                        "cloud_latency_ms": 4000.0,
                        "inference_quality": 6.5,
                        "attribute_recovery_risk": 0.2,
                        "session_linkage_risk": 0.4,
                    },
                    "risk_summary": {"memory": 0.5},
                    "metadata": {"ablation_label": "w/o ADRE"},
                }
            ]
            (priroute_dir / "results.jsonl").write_text(
                "\n".join(json.dumps(row) for row in priroute_rows) + "\n",
                encoding="utf-8",
            )
            (adre_dir / "results.jsonl").write_text(
                "\n".join(json.dumps(row) for row in adre_rows) + "\n",
                encoding="utf-8",
            )

            bundle = export_extended_benchmark_bundle(results_root=root)
            table_paths = write_extended_latex_tables(
                root / "tables", results_root=root
            )
            ablation_table = table_paths["ablation"].read_text(encoding="utf-8")

        ablation_rows = bundle["ablation"]
        self.assertEqual(ablation_rows[0]["variant"], "PriRoute")
        self.assertEqual(ablation_rows[0]["completion_time_s"], 4.0)
        self.assertEqual(ablation_rows[1]["variant"], "w/o ADRE")
        self.assertEqual(ablation_rows[1]["piirsr"], 0.2)
        self.assertEqual(ablation_rows[1]["reid_acc"], 0.4)
        self.assertEqual(ablation_rows[1]["posterior_gain"], 0.5)
        self.assertIn("PriRoute", ablation_table)
        self.assertIn("w/o ADRE", ablation_table)

    def test_real_dataset_builder_normalizes_jsonl_input(self) -> None:
        script_path = (
            Path(__file__).resolve().parents[1]
            / "scripts"
            / "build_priroute_eval_dataset.py"
        )
        spec = importlib.util.spec_from_file_location(
            "build_priroute_eval_dataset", script_path
        )
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        with tempfile.TemporaryDirectory() as tmpdir:
            raw_path = Path(tmpdir) / "raw.jsonl"
            raw_path.write_text(
                json.dumps(
                    {
                        "case_id": "m1",
                        "conversation_id": "visit-1",
                        "turn": 2,
                        "question": "Patient has chest pain and asks whether to seek care.",
                        "reference": "Recommend urgent clinical evaluation.",
                        "age": "63",
                        "condition": "hypertension",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            output_path = Path(tmpdir) / "normalized.jsonl"
            argv_backup = sys.argv
            try:
                sys.argv = [
                    "build_priroute_eval_dataset.py",
                    "--input",
                    str(raw_path),
                    "--output",
                    str(output_path),
                    "--domain",
                    "medical",
                    "--prompt-field",
                    "question",
                    "--reference-field",
                    "reference",
                    "--id-field",
                    "case_id",
                    "--session-field",
                    "conversation_id",
                    "--turn-field",
                    "turn",
                    "--context-fields",
                    "age,condition",
                    "--sensitive-fields",
                    "condition",
                ]
                module.main()
            finally:
                sys.argv = argv_backup

            rows = [
                json.loads(line)
                for line in output_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            manifest = json.loads(
                output_path.with_suffix(
                    output_path.suffix + ".manifest.json"
                ).read_text(encoding="utf-8")
            )

        self.assertEqual(rows[0]["id"], "m1")
        self.assertEqual(rows[0]["session_id"], "visit-1")
        self.assertEqual(rows[0]["turn_id"], 2)
        self.assertEqual(rows[0]["context"]["age"], "63")
        self.assertEqual(rows[0]["sensitive_attributes"]["condition"], "hypertension")
        self.assertEqual(manifest["row_count"], 1)


if __name__ == "__main__":
    unittest.main()
