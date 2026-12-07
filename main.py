import os
import sys

from dotenv import load_dotenv

import system_prompt
from agents import CodingAgent, ProblemSpecAgent
from rag import PatternRAG
from rag.embeddings import DEFAULT_EMBEDDING_MODEL
from sandbox import SandboxExecutor, SandboxUnavailableError
from workflow import SolverOrchestrator

load_dotenv()


def main():
    try:
        max_repair_attempts = int(os.getenv("MAX_REPAIR_ATTEMPTS"))
        if max_repair_attempts < 0:
            raise ValueError
    except (TypeError, ValueError):
        print("MAX_REPAIR_ATTEMPTS must be a non-negative integer in .env", file=sys.stderr)
        return 1

    translator_model = os.getenv("TRANSLATOR_MODEL_NAME")
    coding_model_a = os.getenv("CODING_MODEL_NAME")
    coding_model_b = os.getenv("CODING_MODEL_B_NAME")
    if not translator_model or not coding_model_a or not coding_model_b:
        print(
            "TRANSLATOR_MODEL_NAME, CODING_MODEL_NAME, and "
            "CODING_MODEL_B_NAME must be set in .env",
            file=sys.stderr,
        )
        return 1
    if coding_model_a == coding_model_b:
        print("The two coding model names must be different.", file=sys.stderr)
        return 1

    try:
        sandbox = SandboxExecutor()
    except SandboxUnavailableError as error:
        print(f"Sandbox is unavailable: {error}", file=sys.stderr)
        return 1

    pattern_rag = PatternRAG(
        embedding_model=os.getenv("RAG_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
    )
    coding_agent_a = CodingAgent(
        model_name=coding_model_a,
        system_prompt=system_prompt.CODING_PROMPT,
        num_ctx=4096,
        num_predict=6000,
        think=False,
        pattern_rag=pattern_rag,
    )
    coding_agent_b = CodingAgent(
        model_name=coding_model_b,
        system_prompt=system_prompt.CODING_PROMPT,
        num_ctx=4096,
        num_predict=6000,
        think=False,
        pattern_rag=pattern_rag,
    )
    spec_agent = ProblemSpecAgent(
        model_name=translator_model,
        system_prompt=system_prompt.PROBLEM_SPEC_PROMPT,
        num_ctx=4096,
        num_predict=1500,
        temperature=0,
        think=False,
    )

    print("Paste the full problem, then press Ctrl+D:", file=sys.stderr)
    problem = sys.stdin.read().strip()
    if not problem:
        print("A coding problem is required.", file=sys.stderr)
        return 1

    print(f"Problem length: {len(problem)} characters.", file=sys.stderr)

    orchestrator = SolverOrchestrator(
        spec_agent=spec_agent,
        coding_agent_a=coding_agent_a,
        coding_agent_b=coding_agent_b,
        sandbox=sandbox,
        pattern_rag=pattern_rag,
    )
    final_state = orchestrator.run(problem, max_repair_attempts)

    if "final_code" in final_state:
        print(final_state["final_code"])
        return 0
    if "error" in final_state:
        print(final_state["error"], file=sys.stderr)
        return 1

    raise RuntimeError("solver workflow ended without a solution or an error")


if __name__ == "__main__":
    main()
