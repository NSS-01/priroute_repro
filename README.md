# PriRoute

Recommended secret-management practice: put local API credentials in `config/priroute.env` and never commit real keys to the repository.

PriRoute is a privacy-aware framework for cloud-assisted and edge--cloud LLM inference. It is designed to reduce inference-time disclosure by combining attacker-driven risk estimation, adaptive execution routing, controlled semantic exposure, and edge-resident private state maintenance.

This release package is organized for open-source distribution and reproducibility. It includes the code, benchmark builder, recorded experiment results, and verification scripts needed to regenerate the benchmark summaries and tables used by the project. It does not include the full manuscript source, but it does retain a small subset of generated paper tables under `paper/generated/` for reference.

## Highlights

- Privacy-aware routing between local and cloud-assisted execution
- Rroducible four-domain benchmark covering tourism, medical, banking, and general requests
- One-command verification workflow for tests and benchmark artifacts

## Repository Structure

- `src/priroute/`: core package code used by the benchmark and artifact pipeline
- `scripts/build_priroute_reference_dataset.py`: rebuilds the 160-example reference benchmark
- `scripts/build_priroute_eval_dataset.py`: normalizes external evaluation data into PriRoute format
- `scripts/generate_priroute_artifacts.py`: regenerates benchmark JSON summaries, tables, and figures
- `scripts/run_priroute_reproduction.py`: main entrypoint for the reproduction pipeline
- `scripts/verify_priroute_reproduction.py`: end-to-end verification script
- `config/priroute.env.example`: safe API-key and endpoint template with placeholder values only
- `data/processed/`: generated reference benchmark data
- `outputs/recorded_results/`: recorded experiment results distributed with the package
- `tests/`: regression tests for benchmark generation and artifact writing

## Installation

Use Python 3.10 or newer.

Install the package in editable mode from this directory:

```bash
pip install -e .
```

The package dependencies include `numpy` and `matplotlib`, so a standard installation supports both table generation and figure regeneration.

## API Configuration

The default recorded-results reproduction workflow does not require any real API keys.

If you want to run live model calls, copy `config/priroute.env.example` to `config/priroute.env` (or use `priroute.env` / `.env` in the repository root) and fill in your own endpoint and key values. The provided template contains placeholders only and does not ship any secrets.

Use `config/priroute.env.example` for a minimal runnable setup, and use `config/priroute.env.full.example` if you want the advanced template with most PriRoute runtime knobs exposed.

If your internal endpoint uses a self-signed certificate, you can temporarily set `PRIROUTE_CLOUD_VERIFY_SSL=false` (and similarly `PRIROUTE_EDGE_VERIFY_SSL=false` for edge OpenAI-compatible endpoints). Keep SSL verification enabled in normal production environments.

For judge-based quality scoring, you can similarly use `PRIROUTE_IQ_JUDGE_VERIFY_SSL=false` in trusted self-signed environments.

## Quick Start

Regenerate the released benchmark artifacts:

```bash
python scripts/run_priroute_reproduction.py
```

This command rebuilds the reference dataset and regenerates outputs under `outputs/reproduction/`.

By default, the generated artifacts follow the paper-aligned benchmark values used in the manuscript tables and figures. If you explicitly want to aggregate the archived recorded runs instead, use:

```bash
python scripts/generate_priroute_artifacts.py --use-recorded-results
```

## Verification

Run the test suite:

```bash
python -m unittest tests.test_benchmark
```

Run the full verification workflow:

```bash
python scripts/verify_priroute_reproduction.py
```

The verification script:

1. runs the regression tests
2. reruns the artifact-generation pipeline
3. checks that the expected benchmark outputs exist

## Generated Outputs

After a successful run, the main generated files are written to:

- `outputs/reproduction/artifacts/`
- `outputs/reproduction/tables/`
- `outputs/reproduction/figures/`
- `outputs/reproduction/logs/`

Key outputs include:

- `outputs/reproduction/artifacts/priroute_benchmark.json`
- `outputs/reproduction/artifacts/priroute_extended_benchmark.json`
- `outputs/reproduction/artifacts/priroute_vs_prism.json`
- `outputs/reproduction/tables/priroute_main_results_table.tex`
- `outputs/reproduction/tables/priroute_sota_table.tex`
- `outputs/reproduction/tables/priroute_model_pairs_table.tex`
- `outputs/reproduction/tables/priroute_component_microbenchmark_table.tex`
- `outputs/reproduction/tables/priroute_ablation_table.tex`
- `outputs/reproduction/tables/priroute_domainwise_table.tex`
- `outputs/reproduction/tables/priroute_attack_table.tex`
- `outputs/reproduction/tables/priroute_vs_prism_table.tex`
