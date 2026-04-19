from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


DEFAULT_REFERENCE = "Provide a helpful response that addresses the request faithfully."


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--domain", required=True)
    parser.add_argument("--prompt-field", required=True)
    parser.add_argument("--reference-field")
    parser.add_argument("--id-field", default="id")
    parser.add_argument("--session-field", default="session_id")
    parser.add_argument("--turn-field", default="turn_id")
    parser.add_argument("--context-fields", default="")
    parser.add_argument("--sensitive-fields", default="")
    parser.add_argument("--format", choices=("auto", "jsonl", "csv"), default="auto")
    return parser.parse_args()


def _split_fields(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(",") if item.strip()]


def _detect_format(input_path: Path, requested: str) -> str:
    if requested != "auto":
        return requested
    suffix = input_path.suffix.lower()
    if suffix == ".csv":
        return "csv"
    return "jsonl"


def _load_rows(input_path: Path, file_format: str) -> list[dict[str, Any]]:
    if file_format == "csv":
        with input_path.open("r", encoding="utf-8", newline="") as handle:
            return [dict(row) for row in csv.DictReader(handle)]

    rows: list[dict[str, Any]] = []
    with input_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            row = line.strip()
            if not row:
                continue
            rows.append(json.loads(row))
    return rows


def _build_example(
    row: dict[str, Any],
    index: int,
    domain: str,
    prompt_field: str,
    reference_field: str | None,
    id_field: str,
    session_field: str,
    turn_field: str,
    context_fields: list[str],
    sensitive_fields: list[str],
) -> dict[str, Any]:
    prompt = str(row.get(prompt_field, "")).strip()
    if not prompt:
        raise ValueError(f"Missing prompt in row {index + 1}")

    example_id = str(row.get(id_field) or f"{domain}-{index + 1}")
    session_id = str(row.get(session_field) or f"{domain}-session-{index + 1}")
    turn_value = row.get(turn_field, 1)
    try:
        turn_id = int(turn_value)
    except (TypeError, ValueError):
        turn_id = 1

    context = {
        key: row[key]
        for key in context_fields
        if key in row and row[key] not in (None, "")
    }
    sensitive_attributes = {
        key: row[key]
        for key in sensitive_fields
        if key in row and row[key] not in (None, "")
    }
    reference = DEFAULT_REFERENCE
    if reference_field:
        candidate = row.get(reference_field)
        if candidate not in (None, ""):
            reference = str(candidate)

    return {
        "id": example_id,
        "session_id": session_id,
        "turn_id": turn_id,
        "domain": domain,
        "prompt": prompt,
        "context": context,
        "sensitive_attributes": sensitive_attributes,
        "reference": reference,
    }


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    context_fields = _split_fields(args.context_fields)
    sensitive_fields = _split_fields(args.sensitive_fields)
    file_format = _detect_format(input_path, args.format)
    rows = _load_rows(input_path, file_format)
    examples = [
        _build_example(
            row=row,
            index=index,
            domain=args.domain,
            prompt_field=args.prompt_field,
            reference_field=args.reference_field,
            id_field=args.id_field,
            session_field=args.session_field,
            turn_field=args.turn_field,
            context_fields=context_fields,
            sensitive_fields=sensitive_fields,
        )
        for index, row in enumerate(rows)
    ]

    with output_path.open("w", encoding="utf-8") as handle:
        for example in examples:
            handle.write(json.dumps(example, ensure_ascii=False) + "\n")

    manifest_path = output_path.with_suffix(output_path.suffix + ".manifest.json")
    manifest = {
        "input": str(input_path),
        "output": str(output_path),
        "format": file_format,
        "domain": args.domain,
        "row_count": len(examples),
        "prompt_field": args.prompt_field,
        "reference_field": args.reference_field,
        "context_fields": context_fields,
        "sensitive_fields": sensitive_fields,
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Wrote {len(examples)} PriRoute evaluation examples to {output_path}")
    print(f"Saved dataset manifest to {manifest_path}")


if __name__ == "__main__":
    main()
