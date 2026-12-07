import sys
from typing import Any

from sandbox import ExecutionResult, ProblemSpec, ProblemSpecError
from sandbox.metrics import CodeMetrics, measure_code

from .state import SolverState


class SolverNodes:
    def __init__(
        self,
        spec_agent,
        coding_agent_a,
        coding_agent_b,
        sandbox,
        pattern_rag=None,
    ):
        self.spec_agent = spec_agent
        self.coding_agent_a = coding_agent_a
        self.coding_agent_b = coding_agent_b
        self.coder_a_model = getattr(coding_agent_a, "model_name", "model A")
        self.coder_b_model = getattr(coding_agent_b, "model_name", "model B")
        self.sandbox = sandbox
        self.pattern_rag = pattern_rag

    def extract_spec(self, state: SolverState) -> dict[str, str]:
        response = self.spec_agent.extract_problem_spec(state["problem"])
        return {"spec_response": response}

    def validate_spec(self, state: SolverState) -> dict[str, Any]:
        try:
            spec = ProblemSpec.from_json(state["spec_response"])
        except ProblemSpecError as error:
            return {
                "spec_valid": False,
                "error": f"Cannot safely test a solution: {error}",
            }
        return {"spec": spec, "spec_valid": True}

    def retrieve_patterns(self, state: SolverState) -> dict[str, Any]:
        patterns = []
        if self.pattern_rag is not None:
            patterns = self.pattern_rag.retrieve(state["problem"], top_k=3)
        return {"patterns": patterns}

    def generate_candidate_a(self, state: SolverState) -> dict[str, str]:
        print(f"Generating candidate A ({self.coder_a_model}).", file=sys.stderr)
        candidate = self.coding_agent_a.generate_coding_solution(
            state["candidate_prompt_a"],
            retrieved_patterns=state["patterns"],
        )
        return {"candidate_a": candidate}

    def generate_candidate_b(self, state: SolverState) -> dict[str, str]:
        print(f"Generating candidate B ({self.coder_b_model}).", file=sys.stderr)
        candidate = self.coding_agent_b.generate_coding_solution(
            state["candidate_prompt_b"],
            retrieved_patterns=state["patterns"],
        )
        return {"candidate_b": candidate}

    def verify_candidates(self, state: SolverState) -> dict[str, Any]:
        verification_a = self.sandbox.evaluate(state["candidate_a"], state["spec"])
        verification_b = self.sandbox.evaluate(state["candidate_b"], state["spec"])
        return {
            "verification_a": verification_a,
            "verification_b": verification_b,
            "metrics_a": self._measure_candidate(verification_a),
            "metrics_b": self._measure_candidate(verification_b),
        }

    @staticmethod
    def _measure_candidate(verification: ExecutionResult) -> CodeMetrics | None:
        if verification.source_code is None:
            return None
        return measure_code(verification.source_code)

    def select_candidate(self, state: SolverState) -> dict[str, Any]:
        verification_a = state["verification_a"]
        verification_b = state["verification_b"]
        passes_a = verification_a.passed
        passes_b = verification_b.passed

        if passes_a and not passes_b:
            return self._accept(
                "A",
                f"Only candidate A ({self.coder_a_model}) passed all supplied tests.",
            )
        if passes_b and not passes_a:
            return self._accept(
                "B",
                f"Only candidate B ({self.coder_b_model}) passed all supplied tests.",
            )
        if passes_a and passes_b:
            return self._select_passing_candidate(state)

        if state["repair_attempt"] < state["max_repair_attempts"]:
            decision = "repair"
            reason = "Neither candidate passed; repair both while retries remain."
        else:
            decision = "fail"
            reason = "Neither candidate passed and no repair attempts remain."
        print(reason, file=sys.stderr)
        return {"decision": decision, "selection_reason": reason}

    def _select_passing_candidate(self, state: SolverState) -> dict[str, Any]:
        metrics_a = state["metrics_a"]
        metrics_b = state["metrics_b"]
        if metrics_a is None or metrics_b is None:
            raise RuntimeError("passing candidates must have code metrics")

        if metrics_a.rank <= metrics_b.rank:
            selected = "A"
            selected_model = self.coder_a_model
            chosen_metrics, other_metrics = metrics_a, metrics_b
        else:
            selected = "B"
            selected_model = self.coder_b_model
            chosen_metrics, other_metrics = metrics_b, metrics_a

        if metrics_a.rank == metrics_b.rank:
            reason = (
                "Both candidates passed; their structural metrics tie, so the "
                f"deterministic tie-break selects candidate {selected} "
                f"({selected_model})."
            )
        else:
            reason = (
                f"Both candidates passed; candidate {selected} ({selected_model}) "
                "has the lower "
                f"loop/container heuristic ({chosen_metrics.describe()} vs "
                f"{other_metrics.describe()}). These counts are structural "
                "heuristics, not a proof of asymptotic complexity."
            )
        return self._accept(selected, reason)

    @staticmethod
    def _accept(selected: str, reason: str) -> dict[str, Any]:
        return {
            "decision": "accept",
            "selected_coder": selected,
            "selection_reason": reason,
        }

    def prepare_repair(self, state: SolverState) -> dict[str, Any]:
        prompt_a = self._repair_prompt(
            state["problem"],
            state["candidate_a"],
            state["verification_a"],
            state["spec"],
        )
        prompt_b = self._repair_prompt(
            state["problem"],
            state["candidate_b"],
            state["verification_b"],
            state["spec"],
        )
        return {
            "repair_attempt": state["repair_attempt"] + 1,
            "candidate_prompt_a": prompt_a,
            "candidate_prompt_b": prompt_b,
        }

    @staticmethod
    def _repair_prompt(
        problem: str,
        candidate: str,
        verification: ExecutionResult,
        spec: ProblemSpec,
    ) -> str:
        return (
            f"{problem}\n\n"
            "REPAIR REQUEST:\n"
            "Fix this candidate using the sandbox feedback. Preserve the required "
            "entry point and return one complete Python code block.\n\n"
            f"Previous candidate:\n{candidate}\n\n"
            f"Sandbox feedback:\n{verification.repair_feedback(spec)}"
        )

    def publish_solution(self, state: SolverState) -> dict[str, str]:
        if state["selected_coder"] == "A":
            verification = state["verification_a"]
        else:
            verification = state["verification_b"]
        if not verification.passed or verification.source_code is None:
            raise RuntimeError("cannot publish a candidate that did not pass verification")
        print(
            f"Verified against all {len(state['spec'].tests)} supplied test case(s).",
            file=sys.stderr,
        )
        print(
            f"Selected candidate {state['selected_coder']}: "
            f"{state['selection_reason']}",
            file=sys.stderr,
        )
        return {"final_code": verification.source_code}

    def report_failure(self, state: SolverState) -> dict[str, str]:
        feedback_a = state["verification_a"].repair_feedback(state["spec"])
        feedback_b = state["verification_b"].repair_feedback(state["spec"])
        return {
            "error": (
                f"No verified solution after {state['repair_attempt']} repair attempt(s).\n"
                f"Candidate A feedback: {feedback_a}\n"
                f"Candidate B feedback: {feedback_b}"
            )
        }
