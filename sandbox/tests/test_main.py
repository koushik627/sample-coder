import json
import os
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from threading import Barrier
from unittest.mock import Mock, patch

import main
from sandbox import ExecutionResult
from sandbox.models import CaseOutcome


SPEC_JSON = json.dumps(
    {
        "entry_point": {
            "class_name": "Solution",
            "method_name": "run",
            "parameters": [],
        },
        "tests": [
            {"args": [], "expected": 1, "comparison": "exact"},
            {"args": [], "expected": 1, "comparison": "exact"},
        ],
        "extraction_error": None,
    }
)


class MainLoopTests(unittest.TestCase):
    def run_main_with_mocks(
        self,
        attempts,
        responses_a,
        responses_b,
        executions,
        spec_response=SPEC_JSON,
    ):
        coding_agent_a = Mock(model_name="coder-a")
        coding_agent_a.generate_coding_solution.side_effect = responses_a
        coding_agent_b = Mock(model_name="coder-b")
        coding_agent_b.generate_coding_solution.side_effect = responses_b
        spec_agent = Mock()
        spec_agent.extract_problem_spec.return_value = spec_response
        sandbox = Mock()
        sandbox.evaluate.side_effect = executions

        stdout = StringIO()
        stderr = StringIO()
        environment = {
            "MAX_REPAIR_ATTEMPTS": str(attempts),
            "TRANSLATOR_MODEL_NAME": "translator",
            "CODING_MODEL_NAME": "coder-a",
            "CODING_MODEL_B_NAME": "coder-b",
        }
        with (
            patch.dict(os.environ, environment, clear=False),
            patch("main.load_dotenv"),
            patch("main.CodingAgent", side_effect=[coding_agent_a, coding_agent_b]),
            patch("main.ProblemSpecAgent", return_value=spec_agent),
            patch("main.PatternRAG"),
            patch("main.SandboxExecutor", return_value=sandbox),
            patch("main.sys.stdin", StringIO("sample problem")),
            redirect_stdout(stdout),
            redirect_stderr(stderr),
        ):
            exit_code = main.main()

        return (
            exit_code,
            stdout.getvalue(),
            stderr.getvalue(),
            coding_agent_a,
            coding_agent_b,
            sandbox,
        )

    def test_repairs_up_to_env_limit_then_prints_only_verified_code(self):
        solution = "class Solution:\n    def run(self):\n        return 1\n"
        failed_a = ExecutionResult(source_code=None, error="candidate A is invalid")
        failed_b = ExecutionResult(source_code=None, error="candidate B is invalid")
        passed = ExecutionResult(
            source_code=solution,
            outcomes=(
                CaseOutcome(test_number=1, passed=True),
                CaseOutcome(test_number=2, passed=True),
            ),
        )

        (
            exit_code,
            stdout,
            _,
            coding_agent_a,
            coding_agent_b,
            sandbox,
        ) = self.run_main_with_mocks(
            attempts=1,
            responses_a=["initial candidate A", "repaired candidate A"],
            responses_b=["initial candidate B", "repaired candidate B"],
            executions=[failed_a, failed_b, passed, failed_b],
        )

        self.assertEqual(exit_code, 0)
        self.assertEqual(stdout, solution + "\n")
        self.assertEqual(coding_agent_a.generate_coding_solution.call_count, 2)
        self.assertEqual(coding_agent_b.generate_coding_solution.call_count, 2)
        self.assertEqual(sandbox.evaluate.call_count, 4)
        first_prompt = coding_agent_a.generate_coding_solution.call_args_list[0].args[0]
        self.assertEqual(first_prompt, "sample problem")
        repair_prompt_a = coding_agent_a.generate_coding_solution.call_args_list[1].args[0]
        repair_prompt_b = coding_agent_b.generate_coding_solution.call_args_list[1].args[0]
        self.assertIn("initial candidate A", repair_prompt_a)
        self.assertIn("initial candidate B", repair_prompt_b)

    def test_does_not_print_candidate_when_no_repairs_are_configured(self):
        failed_a = ExecutionResult(source_code=None, error="candidate A is invalid")
        failed_b = ExecutionResult(source_code=None, error="candidate B is invalid")
        exit_code, stdout, stderr, coding_agent_a, coding_agent_b, _ = self.run_main_with_mocks(
            attempts=0,
            responses_a=["bad candidate A"],
            responses_b=["bad candidate B"],
            executions=[failed_a, failed_b],
        )

        self.assertEqual(exit_code, 1)
        self.assertEqual(stdout, "")
        self.assertEqual(coding_agent_a.generate_coding_solution.call_count, 1)
        self.assertEqual(coding_agent_b.generate_coding_solution.call_count, 1)
        self.assertIn("No verified solution", stderr)

    def test_selects_better_structural_metrics_when_both_candidates_pass(self):
        source_a = (
            "class Solution:\n"
            "    def run(self):\n"
            "        for value in range(1):\n"
            "            pass\n"
            "        return 1\n"
        )
        source_b = "class Solution:\n    def run(self):\n        return 1\n"
        passed_a = ExecutionResult(
            source_code=source_a,
            outcomes=(
                CaseOutcome(test_number=1, passed=True),
                CaseOutcome(test_number=2, passed=True),
            ),
        )
        passed_b = ExecutionResult(
            source_code=source_b,
            outcomes=(
                CaseOutcome(test_number=1, passed=True),
                CaseOutcome(test_number=2, passed=True),
            ),
        )

        exit_code, stdout, stderr, _, _, _ = self.run_main_with_mocks(
            attempts=0,
            responses_a=[source_a],
            responses_b=[source_b],
            executions=[passed_a, passed_b],
        )

        self.assertEqual(exit_code, 0)
        self.assertEqual(stdout, source_b + "\n")
        self.assertIn("Both candidates passed", stderr)
        self.assertIn("Selected candidate B", stderr)
        self.assertIn("lower loop/container heuristic", stderr)

    def test_coder_nodes_run_concurrently(self):
        source = "class Solution:\n    def run(self):\n        return 1\n"
        barrier = Barrier(2)

        def generate_at_same_time(*args, **kwargs):
            barrier.wait(timeout=3)
            return source

        passed = ExecutionResult(
            source_code=source,
            outcomes=(
                CaseOutcome(test_number=1, passed=True),
                CaseOutcome(test_number=2, passed=True),
            ),
        )
        exit_code, stdout, stderr, _, _, _ = self.run_main_with_mocks(
            attempts=0,
            responses_a=generate_at_same_time,
            responses_b=generate_at_same_time,
            executions=[passed, passed],
        )

        self.assertEqual(exit_code, 0, stderr)
        self.assertEqual(stdout, source + "\n")

    def test_invalid_problem_spec_stops_before_candidate_generation(self):
        (
            exit_code,
            stdout,
            stderr,
            coding_agent_a,
            coding_agent_b,
            sandbox,
        ) = self.run_main_with_mocks(
            attempts=1,
            responses_a=[],
            responses_b=[],
            executions=[],
            spec_response="not valid JSON",
        )

        self.assertEqual(exit_code, 1)
        self.assertEqual(stdout, "")
        self.assertIn("Cannot safely test a solution", stderr)
        coding_agent_a.generate_coding_solution.assert_not_called()
        coding_agent_b.generate_coding_solution.assert_not_called()
        sandbox.evaluate.assert_not_called()

    def test_rejects_negative_attempt_count(self):
        with (
            patch.dict(os.environ, {"MAX_REPAIR_ATTEMPTS": "-1"}),
            patch("main.load_dotenv"),
            redirect_stderr(StringIO()) as stderr,
        ):
            exit_code = main.main()

        self.assertEqual(exit_code, 1)
        self.assertIn("non-negative integer", stderr.getvalue())

    def test_n_queens_problem_passes_both_examples_in_the_real_sandbox(self):
        question = (
            "N-Queens II: Given an integer n, return the number of distinct solutions. "
            "Example 1: n = 4, output = 2. Example 2: n = 1, output = 1."
        )
        spec_json = json.dumps(
            {
                "entry_point": {
                    "class_name": "Solution",
                    "method_name": "totalNQueens",
                    "parameters": ["n"],
                },
                "tests": [
                    {"args": [4], "expected": 2, "comparison": "exact"},
                    {"args": [1], "expected": 1, "comparison": "exact"},
                ],
                "extraction_error": None,
            }
        )
        solution = (
            "class Solution:\n"
            "    def totalNQueens(self, n):\n"
            "        limit = (1 << n) - 1\n"
            "        available = [0] * n\n"
            "        columns = [0] * n\n"
            "        left_diagonals = [0] * n\n"
            "        right_diagonals = [0] * n\n"
            "        available[0] = limit\n"
            "        row = 0\n"
            "        count = 0\n"
            "        while row >= 0:\n"
            "            if available[row]:\n"
            "                queen = available[row] & -available[row]\n"
            "                available[row] -= queen\n"
            "                if row == n - 1:\n"
            "                    count += 1\n"
            "                else:\n"
            "                    columns[row + 1] = columns[row] | queen\n"
            "                    left_diagonals[row + 1] = ((left_diagonals[row] | queen) << 1) & limit\n"
            "                    right_diagonals[row + 1] = (right_diagonals[row] | queen) >> 1\n"
            "                    row += 1\n"
            "                    available[row] = limit & ~(columns[row] | left_diagonals[row] | right_diagonals[row])\n"
            "            else:\n"
            "                row -= 1\n"
            "        return count\n"
        )
        nested_solution = (
            "class Solution:\n"
            "    def totalNQueens(self, n):\n"
            "        def count_solutions(row, columns, diag1, diag2):\n"
            "            if row == n:\n"
            "                return 1\n"
            "            total = 0\n"
            "            for col in range(n):\n"
            "                if col not in columns and row - col not in diag1 and row + col not in diag2:\n"
            "                    total += count_solutions(row + 1, columns | {col}, diag1 | {row - col}, diag2 | {row + col})\n"
            "            return total\n"
            "        return count_solutions(0, set(), set(), set())\n"
        )
        coding_agent_a = Mock(model_name="coder-a")
        coding_agent_a.generate_coding_solution.side_effect = [
            f"```python\n{nested_solution}```",
            f"```python\n{solution}```",
        ]
        coding_agent_b = Mock(model_name="coder-b")
        coding_agent_b.generate_coding_solution.side_effect = [
            f"```python\n{nested_solution}```",
            f"```python\n{nested_solution}```",
        ]
        spec_agent = Mock()
        spec_agent.extract_problem_spec.return_value = spec_json
        stdout = StringIO()
        stderr = StringIO()

        with (
            patch.dict(
                os.environ,
                {
                    "MAX_REPAIR_ATTEMPTS": "1",
                    "TRANSLATOR_MODEL_NAME": "translator",
                    "CODING_MODEL_NAME": "coder-a",
                    "CODING_MODEL_B_NAME": "coder-b",
                },
                clear=False,
            ),
            patch("main.load_dotenv"),
            patch("main.CodingAgent", side_effect=[coding_agent_a, coding_agent_b]),
            patch("main.ProblemSpecAgent", return_value=spec_agent),
            patch("main.PatternRAG"),
            patch("main.sys.stdin", StringIO(question)),
            redirect_stdout(stdout),
            redirect_stderr(stderr),
        ):
            exit_code = main.main()

        self.assertEqual(exit_code, 0, stderr.getvalue())
        self.assertEqual(stdout.getvalue(), solution.rstrip() + "\n")
        self.assertIn("Verified against all 2 supplied test case(s)", stderr.getvalue())
        self.assertEqual(coding_agent_a.generate_coding_solution.call_count, 2)
        self.assertEqual(coding_agent_b.generate_coding_solution.call_count, 2)
        repair_prompt = coding_agent_a.generate_coding_solution.call_args_list[1].args[0]
        self.assertIn("nested helper functions are not allowed", repair_prompt)
        self.assertIn("Selected candidate A", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
