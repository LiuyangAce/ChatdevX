"""Benchmark runner for hierarchical orchestrator workflows.

Input rows are normalized to:
id, question, choices, answer, dataset
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from runtime.orchestration.hierarchical import extract_answer, extract_json_object
from runtime.sdk import run_workflow


@dataclass
class BenchmarkExample:
    id: str
    question: str
    answer: str
    dataset: str
    choices: Any = None

    def to_prompt_payload(self) -> dict[str, Any]:
        payload = {
            "id": self.id,
            "question": self.question,
            "answer": self.answer,
            "dataset": self.dataset,
        }
        if self.choices not in (None, "", []):
            payload["choices"] = self.choices
        return payload


def _parse_choices(raw: Any) -> Any:
    if raw in (None, ""):
        return None
    if isinstance(raw, (list, dict)):
        return raw
    text = str(raw)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return text


def _example_from_mapping(row: dict[str, Any], idx: int, default_dataset: str) -> BenchmarkExample:
    question = row.get("question") or row.get("prompt") or row.get("input") or ""
    answer = row.get("answer") or row.get("target") or row.get("label") or ""
    dataset = row.get("dataset") or default_dataset
    return BenchmarkExample(
        id=str(row.get("id") or row.get("task_id") or idx),
        question=str(question),
        answer=str(answer),
        dataset=str(dataset).lower(),
        choices=_parse_choices(row.get("choices") or row.get("options")),
    )


def load_examples(path: Path, *, default_dataset: str = "unknown") -> list[BenchmarkExample]:
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        examples = []
        with path.open("r", encoding="utf-8") as handle:
            for idx, line in enumerate(handle):
                if not line.strip():
                    continue
                payload = json.loads(line)
                if not isinstance(payload, dict):
                    raise ValueError(f"JSONL row {idx + 1} must be an object")
                examples.append(_example_from_mapping(payload, idx, default_dataset))
        return examples

    if suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        rows = payload if isinstance(payload, list) else payload.get("data", [])
        if not isinstance(rows, list):
            raise ValueError("JSON benchmark file must be a list or contain a data list")
        return [_example_from_mapping(row, idx, default_dataset) for idx, row in enumerate(rows)]

    if suffix == ".csv":
        with path.open("r", encoding="utf-8", newline="") as handle:
            return [
                _example_from_mapping(row, idx, default_dataset)
                for idx, row in enumerate(csv.DictReader(handle))
            ]

    raise ValueError(f"Unsupported benchmark file type: {path.suffix}")


def _token_total(token_usage: dict[str, Any] | None) -> int:
    if not token_usage:
        return 0
    total = (token_usage.get("total_usage") or {}).get("total_tokens")
    return int(total) if isinstance(total, (int, float)) else 0


def _prediction_from_output(text: str) -> str:
    payload = extract_json_object(text)
    if payload and "answer" in payload:
        return str(payload["answer"])
    return text.strip()


def _child_token_total(text: str) -> int:
    payload = extract_json_object(text)
    if not payload:
        return 0
    metrics = payload.get("metrics") or {}
    total = metrics.get("total_child_tokens")
    return int(total) if isinstance(total, (int, float)) else 0


def run_benchmark(
    yaml_file: str,
    examples: Iterable[BenchmarkExample],
    *,
    limit: int | None = None,
    session_prefix: str = "hier_bench",
) -> dict[str, Any]:
    rows = []
    correct = 0
    total = 0
    total_tokens = 0
    total_duration_ms = 0

    for idx, example in enumerate(examples):
        if limit is not None and idx >= limit:
            break
        prompt = json.dumps(example.to_prompt_payload(), ensure_ascii=False)
        started = time.perf_counter()
        result = run_workflow(
            yaml_file,
            task_prompt=prompt,
            session_name=f"{session_prefix}_{example.id}",
        )
        duration_ms = int((time.perf_counter() - started) * 1000)
        output_text = result.final_message.text_content() if result.final_message else ""
        predicted = _prediction_from_output(output_text)
        pred_norm = extract_answer(predicted, example.dataset)
        gold_norm = extract_answer(example.answer, example.dataset)
        is_correct = bool(pred_norm) and pred_norm == gold_norm
        token_total = _token_total(result.meta_info.token_usage) or _child_token_total(output_text)

        total += 1
        correct += int(is_correct)
        total_tokens += token_total
        total_duration_ms += duration_ms
        rows.append(
            {
                "id": example.id,
                "dataset": example.dataset,
                "question": example.question,
                "gold": example.answer,
                "prediction": predicted,
                "normalized_gold": gold_norm,
                "normalized_prediction": pred_norm,
                "correct": is_correct,
                "duration_ms": duration_ms,
                "token_total": token_total,
                "output": output_text,
                "output_dir": str(result.meta_info.output_dir),
            }
        )

    accuracy = correct / total if total else 0.0
    return {
        "total": total,
        "correct": correct,
        "accuracy": accuracy,
        "avg_tokens": total_tokens / total if total else 0.0,
        "avg_duration_ms": total_duration_ms / total if total else 0.0,
        "tokens_per_correct": total_tokens / correct if correct else None,
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a hierarchical orchestrator benchmark")
    parser.add_argument("--workflow", required=True, help="Workflow YAML path or yaml_instance filename")
    parser.add_argument("--data", required=True, help="JSONL/JSON/CSV benchmark file")
    parser.add_argument("--dataset", default="unknown", help="Default dataset label when rows omit dataset")
    parser.add_argument("--limit", type=int, default=None, help="Optional row limit")
    parser.add_argument("--output", default=None, help="Optional JSON output path")
    args = parser.parse_args()

    examples = load_examples(Path(args.data), default_dataset=args.dataset)
    summary = run_benchmark(args.workflow, examples, limit=args.limit)
    text = json.dumps(summary, ensure_ascii=False, indent=2)
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
