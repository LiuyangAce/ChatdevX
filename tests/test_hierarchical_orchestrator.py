import json

from runtime.sdk import run_workflow
from runtime.orchestration.hierarchical import (
    OrchestratorCandidate,
    OrchestratorResult,
    extract_answer,
    fuse_results,
    parse_orchestrator_output,
    route_candidates,
)


def test_parse_orchestrator_output_json_protocol():
    text = json.dumps(
        {
            "answer": "42",
            "confidence": 0.8,
            "reasoning_summary": "computed directly",
            "verifier_score": 0.9,
            "estimated_cost": 123,
            "status": "ok",
        }
    )

    result = parse_orchestrator_output("math", text)

    assert result.answer == "42"
    assert result.confidence == 0.8
    assert result.verifier_score == 0.9
    assert result.estimated_cost == 123
    assert result.status == "ok"


def test_parse_orchestrator_output_fallback_text():
    result = parse_orchestrator_output("legacy", "The answer is B")

    assert result.answer == "The answer is B"
    assert result.confidence == 0.5
    assert result.verifier_score == 0.5
    assert result.status == "ok"


def test_parse_orchestrator_output_marks_model_errors_failed():
    result = parse_orchestrator_output(
        "math",
        'Error calling model gpt-4o: invalid_request_error\nOriginal input: {"answer":"7"}',
    )

    assert result.answer == ""
    assert result.confidence == 0.0
    assert result.verifier_score == 0.0
    assert result.status == "failed"


def test_extract_answer_for_gsm_and_mmlu():
    assert extract_answer("Therefore the answer is 1,234.", "gsm") == "1234"
    assert extract_answer("I choose (C) because...", "mmlu") == "C"


def test_route_candidates_prefers_dataset_and_keywords():
    task = {"dataset": "gsm", "question": "How many apples remain after adding 3?"}
    candidates = [
        OrchestratorCandidate(id="knowledge", route_datasets=("mmlu",)),
        OrchestratorCandidate(id="math", route_datasets=("gsm",), route_keywords=("apples", "adding")),
        OrchestratorCandidate(id="judge", is_judge=True),
    ]

    selected = route_candidates(task, candidates, top_k=2)

    assert [item.id for item in selected] == ["math", "knowledge"]
    assert selected[0].route_score > selected[1].route_score


def test_fuse_results_uses_weighted_vote_and_marks_disagreement():
    results = [
        OrchestratorResult("math", "42", confidence=0.9, verifier_score=0.9, estimated_cost=100),
        OrchestratorResult("knowledge", "41", confidence=0.6, verifier_score=0.5, estimated_cost=50),
        OrchestratorResult("verify", "42", confidence=0.8, verifier_score=0.8, estimated_cost=10),
    ]
    route_scores = {"math": 0.9, "knowledge": 0.4, "verify": 0.7}

    fusion = fuse_results(results, route_scores, dataset="gsm", disagreement_threshold=0.2)

    assert fusion.answer == "42"
    assert fusion.selected_orchestrator in {"math", "verify"}
    assert fusion.disagreement > 0
    assert fusion.needs_judge is True


def test_fuse_results_penalizes_missing_status_and_empty_answer():
    results = [
        OrchestratorResult("bad", "", confidence=1.0, verifier_score=1.0, status="failed"),
        OrchestratorResult("good", "A", confidence=0.4, verifier_score=0.4),
    ]

    fusion = fuse_results(results, {"bad": 1.0, "good": 0.2}, dataset="mmlu")

    assert fusion.answer == "A"
    assert fusion.selected_orchestrator == "good"


def test_fuse_results_accepts_correct_status_as_success():
    for status in ("correct", "solved", "confirmed", "verified", "complete"):
        result = OrchestratorResult("verifier", "7", confidence=1.0, verifier_score=1.0, status=status)

        fusion = fuse_results([result], {"verifier": 0.7}, dataset="gsm")

        weighted = fusion.weighted_results[0]
        assert fusion.answer == "7"
        assert weighted.weight > 0.9


def test_hierarchical_orchestrator_workflow_runs_inline_subgraphs(tmp_path):
    workflow_path = tmp_path / "hierarchical.yaml"
    workflow_path.write_text(
        """
version: 0.4.0
vars: {}
graph:
  id: hierarchical_mock
  log_level: INFO
  is_majority_voting: false
  start: Master
  end: Master
  nodes:
    - id: Master
      type: hierarchical_orchestrator
      config:
        top_k: 3
        enable_judge: false
        trace: false
        sub_orchestrators:
          - id: math
            role: math solver
            route_datasets: [gsm]
            route_keywords: [apples]
            subgraph:
              type: config
              config:
                id: math_sub
                start: Out
                end: Out
                nodes:
                  - id: Out
                    type: literal
                    config:
                      role: assistant
                      content: '{"answer":"42","confidence":0.9,"reasoning_summary":"math","verifier_score":0.9,"estimated_cost":100,"status":"ok"}'
                edges: []
          - id: knowledge
            role: knowledge solver
            route_datasets: [mmlu]
            subgraph:
              type: config
              config:
                id: knowledge_sub
                start: Out
                end: Out
                nodes:
                  - id: Out
                    type: literal
                    config:
                      role: assistant
                      content: '{"answer":"41","confidence":0.6,"reasoning_summary":"knowledge","verifier_score":0.5,"estimated_cost":80,"status":"ok"}'
                edges: []
          - id: verifier
            role: verifier
            route_datasets: [gsm, mmlu, srdd]
            subgraph:
              type: config
              config:
                id: verifier_sub
                start: Out
                end: Out
                nodes:
                  - id: Out
                    type: literal
                    config:
                      role: assistant
                      content: '{"answer":"42","confidence":0.8,"reasoning_summary":"verified","verifier_score":0.8,"estimated_cost":20,"status":"ok"}'
                edges: []
  edges: []
""",
        encoding="utf-8",
    )

    result = run_workflow(
        workflow_path,
        task_prompt=json.dumps({"id": "gsm-1", "dataset": "gsm", "question": "apples"}),
        session_name="hierarchical_mock_test",
    )

    payload = json.loads(result.final_message.text_content())
    assert payload["answer"] == "42"
    assert payload["route"]["selected"] == ["math", "verifier", "knowledge"]
    assert len(payload["weighted_results"]) == 3
