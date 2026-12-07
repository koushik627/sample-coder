from langgraph.graph import END, START, StateGraph

from .nodes import SolverNodes
from .state import SolverState


class SolverOrchestrator:
    def __init__(
        self,
        spec_agent,
        coding_agent_a,
        coding_agent_b,
        sandbox,
        pattern_rag=None,
    ):
        self.nodes = SolverNodes(
            spec_agent,
            coding_agent_a,
            coding_agent_b,
            sandbox,
            pattern_rag,
        )
        self.graph = self._create_graph()

    def run(self, problem: str, max_repair_attempts: int) -> SolverState:
        if not isinstance(problem, str) or not problem.strip():
            return {"error": "A coding problem is required."}
        if (
            not isinstance(max_repair_attempts, int)
            or isinstance(max_repair_attempts, bool)
            or max_repair_attempts < 0
        ):
            return {"error": "MAX_REPAIR_ATTEMPTS must be a non-negative integer."}

        clean_problem = problem.strip()
        return self.graph.invoke(
            {
                "problem": clean_problem,
                "max_repair_attempts": max_repair_attempts,
                "repair_attempt": 0,
                "candidate_prompt_a": clean_problem,
                "candidate_prompt_b": clean_problem,
            }
        )

    def _create_graph(self):
        graph = StateGraph(SolverState)

        graph.add_node("extract_spec", self.nodes.extract_spec)
        graph.add_node("validate_spec", self.nodes.validate_spec)
        graph.add_node("retrieve_patterns", self.nodes.retrieve_patterns)
        graph.add_node("generate_candidate_a", self.nodes.generate_candidate_a)
        graph.add_node("generate_candidate_b", self.nodes.generate_candidate_b)
        graph.add_node("verify_candidates", self.nodes.verify_candidates)
        graph.add_node("select_candidate", self.nodes.select_candidate)
        graph.add_node("prepare_repair", self.nodes.prepare_repair)
        graph.add_node("publish_solution", self.nodes.publish_solution)
        graph.add_node("report_failure", self.nodes.report_failure)

        graph.add_edge(START, "extract_spec")
        graph.add_edge("extract_spec", "validate_spec")
        graph.add_conditional_edges(
            "validate_spec",
            lambda state: "valid" if state["spec_valid"] else "invalid",
            {"valid": "retrieve_patterns", "invalid": END},
        )
        graph.add_edge("retrieve_patterns", "generate_candidate_a")
        graph.add_edge("retrieve_patterns", "generate_candidate_b")
        graph.add_edge(
            ["generate_candidate_a", "generate_candidate_b"],
            "verify_candidates",
        )
        graph.add_edge("verify_candidates", "select_candidate")
        graph.add_conditional_edges(
            "select_candidate",
            lambda state: state["decision"],
            {
                "accept": "publish_solution",
                "repair": "prepare_repair",
                "fail": "report_failure",
            },
        )
        graph.add_edge("prepare_repair", "generate_candidate_a")
        graph.add_edge("prepare_repair", "generate_candidate_b")
        graph.add_edge("publish_solution", END)
        graph.add_edge("report_failure", END)

        return graph.compile()
