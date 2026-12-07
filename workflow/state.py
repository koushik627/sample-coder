from typing import Any, Literal, TypedDict

from sandbox import ExecutionResult, ProblemSpec
from sandbox.metrics import CodeMetrics


class SolverState(TypedDict, total=False):
    problem: str
    max_repair_attempts: int
    repair_attempt: int
    candidate_prompt_a: str
    candidate_prompt_b: str
    spec_response: str
    spec: ProblemSpec
    spec_valid: bool
    patterns: list[dict[str, Any]]
    candidate_a: str
    candidate_b: str
    verification_a: ExecutionResult
    verification_b: ExecutionResult
    metrics_a: CodeMetrics | None
    metrics_b: CodeMetrics | None
    decision: Literal["accept", "repair", "fail"]
    selected_coder: Literal["A", "B"]
    selection_reason: str
    final_code: str
    error: str
