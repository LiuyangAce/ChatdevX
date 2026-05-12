"""Executor for hierarchical master-orchestrator nodes."""

from __future__ import annotations

import concurrent.futures
import copy
import json
import time
from pathlib import Path
from typing import Any, Dict, List

from entity.configs import Node
from entity.configs.node.hierarchical_orchestrator import HierarchicalOrchestratorConfig
from entity.messages import Message, MessageRole
from runtime.node.executor.base import NodeExecutor
from runtime.orchestration.hierarchical import (
    OrchestratorCandidate,
    OrchestratorResult,
    extract_json_object,
    fuse_results,
    infer_dataset,
    parse_orchestrator_output,
    route_candidates,
)


class HierarchicalOrchestratorNodeExecutor(NodeExecutor):
    """Route a task to multiple sub-orchestrators and fuse their answers."""

    def __init__(self, context, subgraphs: dict):
        super().__init__(context)
        self.subgraphs = subgraphs or {}

    def execute(self, node: Node, inputs: List[Message]) -> List[Message]:
        if node.node_type != "hierarchical_orchestrator":
            raise ValueError(f"Node {node.id} is not a hierarchical_orchestrator node")

        config = node.as_config(HierarchicalOrchestratorConfig)
        if config is None:
            raise ValueError(f"Node {node.id} missing hierarchical orchestrator configuration")

        self._ensure_not_cancelled()
        task = self._build_task(inputs)
        dataset = infer_dataset(task)
        candidates = [
            OrchestratorCandidate(
                id=item.id,
                role=item.role,
                route_datasets=tuple(item.route_datasets),
                route_keywords=tuple(item.route_keywords),
                is_judge=item.is_judge,
            )
            for item in config.sub_orchestrators
        ]
        primary_candidates = [candidate for candidate in candidates if not candidate.is_judge]
        selected = route_candidates(task, primary_candidates or candidates, top_k=config.top_k)
        selected_ids = [candidate.id for candidate in selected]
        route_scores = {candidate.id: candidate.route_score for candidate in selected}

        self.log_manager.info(
            f"Hierarchical orchestrator {node.id}: selected {selected_ids} for dataset={dataset}",
            node_id=node.id,
            details={"dataset": dataset, "selected": selected_ids},
        )

        run_records = self._run_selected(node, selected, inputs)
        results = [record["result"] for record in run_records]
        fusion = fuse_results(
            results,
            route_scores,
            dataset=dataset,
            disagreement_threshold=config.disagreement_threshold,
        )

        judge_record = None
        if config.enable_judge and fusion.needs_judge:
            judge_candidates = [candidate for candidate in candidates if candidate.is_judge]
            if judge_candidates:
                judge = judge_candidates[0]
                judge_input = self._build_judge_input(inputs, fusion.to_dict(), results)
                judge_records = self._run_selected(node, [judge], judge_input)
                if judge_records:
                    judge_record = judge_records[0]
                    judge_result = judge_record["result"]
                    results.append(judge_result)
                    route_scores[judge.id] = 1.0
                    fusion = fuse_results(
                        results,
                        route_scores,
                        dataset=dataset,
                        disagreement_threshold=config.disagreement_threshold,
                    )

        payload = {
            "answer": fusion.answer,
            "confidence": fusion.confidence,
            "dataset": fusion.dataset,
            "selected_orchestrator": fusion.selected_orchestrator,
            "disagreement": fusion.disagreement,
            "needs_judge": fusion.needs_judge,
            "metrics": self._summarize_run_metrics(run_records, judge_record),
            "route": {
                "selected": selected_ids,
                "route_scores": route_scores,
                "judge_used": judge_record is not None,
            },
            "weighted_results": fusion.to_dict()["weighted_results"],
        }

        if config.trace:
            trace_path = self._write_trace(node, task, payload, run_records, judge_record)
            payload["trace_path"] = str(trace_path)

        return [
            self._build_message(
                MessageRole.ASSISTANT,
                json.dumps(payload, ensure_ascii=False, indent=2),
                source=node.id,
                metadata={"hierarchical_orchestrator": payload},
            )
        ]

    def _build_task(self, inputs: List[Message]) -> Dict[str, Any] | str:
        if not inputs:
            return ""
        text = self._inputs_to_text(inputs)
        parsed = extract_json_object(inputs[-1].text_content()) or extract_json_object(text)
        if parsed is not None:
            return parsed
        return text

    def _run_selected(
        self,
        node: Node,
        selected: List[OrchestratorCandidate],
        inputs: List[Message],
    ) -> List[Dict[str, Any]]:
        if not selected:
            return []

        records_by_id: Dict[str, Dict[str, Any]] = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(selected)) as executor:
            futures = {
                executor.submit(self._run_subgraph, node, candidate, inputs): candidate.id
                for candidate in selected
            }
            for future in concurrent.futures.as_completed(futures):
                candidate_id = futures[future]
                records_by_id[candidate_id] = future.result()

        return [records_by_id[candidate.id] for candidate in selected if candidate.id in records_by_id]

    def _run_subgraph(
        self,
        node: Node,
        candidate: OrchestratorCandidate,
        inputs: List[Message],
    ) -> Dict[str, Any]:
        subgraph_key = self._subgraph_key(node.id, candidate.id)
        if subgraph_key not in self.subgraphs:
            raise ValueError(f"Subgraph for sub-orchestrator '{candidate.id}' not found")

        self._ensure_not_cancelled()
        subgraph = copy.deepcopy(self.subgraphs[subgraph_key])
        task_payload = [message.clone() for message in inputs]
        if not task_payload:
            task_payload = [self._build_message(MessageRole.USER, "", source=node.id)]

        start_time = time.perf_counter()
        from workflow.graph import GraphExecutor

        executor = GraphExecutor.execute_graph(subgraph, task_prompt=task_payload)
        duration_ms = int((time.perf_counter() - start_time) * 1000)
        final_text = executor.get_final_output()
        token_usage = executor.token_tracker.get_token_usage() if executor.token_tracker else None
        parsed = parse_orchestrator_output(candidate.id, final_text)
        if token_usage:
            total_tokens = ((token_usage or {}).get("total_usage") or {}).get("total_tokens")
            if isinstance(total_tokens, (int, float)):
                parsed.estimated_cost = float(total_tokens)

        return {
            "candidate": {
                "id": candidate.id,
                "role": candidate.role,
                "route_score": candidate.route_score,
                "is_judge": candidate.is_judge,
            },
            "result": parsed,
            "duration_ms": duration_ms,
            "token_usage": token_usage,
            "raw_output": final_text,
        }

    def _build_judge_input(
        self,
        original_inputs: List[Message],
        fusion_payload: Dict[str, Any],
        results: List[OrchestratorResult],
    ) -> List[Message]:
        content = {
            "task": self._build_task(original_inputs),
            "current_fusion": fusion_payload,
            "candidate_results": [
                {
                    "orchestrator_id": result.orchestrator_id,
                    "answer": result.answer,
                    "confidence": result.confidence,
                    "verifier_score": result.verifier_score,
                    "reasoning_summary": result.reasoning_summary,
                    "status": result.status,
                }
                for result in results
            ],
            "instruction": (
                "Resolve the disagreement and return JSON with answer, confidence, "
                "reasoning_summary, verifier_score, estimated_cost, and status."
            ),
        }
        return [
            *[message.clone() for message in original_inputs],
            self._build_message(
                MessageRole.USER,
                json.dumps(content, ensure_ascii=False),
                source="MASTER_ORCHESTRATOR",
                preserve_role=True,
            ),
        ]

    def _write_trace(
        self,
        node: Node,
        task: Dict[str, Any] | str,
        payload: Dict[str, Any],
        run_records: List[Dict[str, Any]],
        judge_record: Dict[str, Any] | None,
    ) -> Path:
        graph_dir = Path(self.context.global_state.get("graph_directory", "."))
        trace_dir = graph_dir / "hierarchical_traces"
        trace_dir.mkdir(parents=True, exist_ok=True)
        trace_path = trace_dir / f"{node.id}_{int(time.time() * 1000)}.json"
        trace = {
            "node_id": node.id,
            "task": task,
            "fusion": payload,
            "sub_orchestrators": [self._record_to_trace(record) for record in run_records],
            "judge": self._record_to_trace(judge_record) if judge_record else None,
        }
        with trace_path.open("w", encoding="utf-8") as handle:
            json.dump(trace, handle, ensure_ascii=False, indent=2)
        return trace_path

    @staticmethod
    def _record_to_trace(record: Dict[str, Any] | None) -> Dict[str, Any] | None:
        if record is None:
            return None
        result = record["result"]
        return {
            "candidate": record["candidate"],
            "result": {
                "orchestrator_id": result.orchestrator_id,
                "answer": result.answer,
                "confidence": result.confidence,
                "reasoning_summary": result.reasoning_summary,
                "verifier_score": result.verifier_score,
                "estimated_cost": result.estimated_cost,
                "status": result.status,
                "metadata": result.metadata,
            },
            "duration_ms": record["duration_ms"],
            "token_usage": record["token_usage"],
            "raw_output": record["raw_output"],
        }

    @staticmethod
    def _summarize_run_metrics(
        run_records: List[Dict[str, Any]],
        judge_record: Dict[str, Any] | None,
    ) -> Dict[str, Any]:
        records = list(run_records)
        if judge_record is not None:
            records.append(judge_record)

        total_tokens = 0
        for record in records:
            token_usage = record.get("token_usage") or {}
            total_usage = token_usage.get("total_usage") or {}
            tokens = total_usage.get("total_tokens")
            if isinstance(tokens, (int, float)):
                total_tokens += int(tokens)

        return {
            "sub_orchestrator_count": len(run_records),
            "judge_used": judge_record is not None,
            "total_child_tokens": total_tokens,
            "total_child_duration_ms": sum(int(record.get("duration_ms") or 0) for record in records),
        }

    @staticmethod
    def _subgraph_key(node_id: str, sub_orchestrator_id: str) -> str:
        return f"{node_id}:{sub_orchestrator_id}"
