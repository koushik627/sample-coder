import json
import unittest

from sandbox import ProblemSpec, ProblemSpecError, SandboxExecutor
from sandbox.code_parser import CandidateFormatError, extract_python_code, validate_entry_point


def make_spec():
    return ProblemSpec.from_json(
        json.dumps(
            {
                "entry_point": {
                    "class_name": "Solution",
                    "method_name": "add",
                    "parameters": ["left", "right"],
                },
                "tests": [
                    {"args": [2, 3], "expected": 5, "comparison": "exact"},
                    {"args": [-1, 1], "expected": 0, "comparison": "exact"},
                ],
                "extraction_error": None,
            }
        )
    )


class ProblemSpecTests(unittest.TestCase):
    def test_accepts_median_of_two_sorted_arrays_interface_and_examples(self):
        spec = ProblemSpec.from_json(
            json.dumps(
                {
                    "entry_point": {
                        "class_name": "Solution",
                        "method_name": "findMedianSortedArrays",
                        "parameters": ["nums1", "nums2"],
                    },
                    "tests": [
                        {
                            "args": [[1, 3], [2]],
                            "expected": 2.0,
                            "comparison": "exact",
                        },
                        {
                            "args": [[1, 2], [3, 4]],
                            "expected": 2.5,
                            "comparison": "exact",
                        },
                    ],
                    "extraction_error": None,
                }
            )
        )

        self.assertEqual(spec.parameters, ("nums1", "nums2"))
        self.assertEqual(spec.tests[0].args, [[1, 3], [2]])
        self.assertEqual(spec.tests[1].expected, 2.5)

    def test_reports_invalid_parameter_names(self):
        data = {
            "entry_point": {
                "class_name": "Solution",
                "method_name": "findMedianSortedArrays",
                "parameters": ["nums1: List[int]", "nums2: List[int]"],
            },
            "tests": [
                {"args": [[1, 3], [2]], "expected": 2.0, "comparison": "exact"},
                {"args": [[1, 2], [3, 4]], "expected": 2.5, "comparison": "exact"},
            ],
            "extraction_error": None,
        }

        with self.assertRaisesRegex(ProblemSpecError, "nums1: List"):
            ProblemSpec.from_json(json.dumps(data))

    def test_rejects_missing_test_cases(self):
        data = {
            "entry_point": {
                "class_name": "Solution",
                "method_name": "add",
                "parameters": [],
            },
            "tests": [],
            "extraction_error": None,
        }
        with self.assertRaisesRegex(ProblemSpecError, "exactly two"):
            ProblemSpec.from_json(json.dumps(data))

    def test_rejects_sample_argument_count_mismatch(self):
        data = {
            "entry_point": {
                "class_name": "Solution",
                "method_name": "add",
                "parameters": ["left", "right"],
            },
            "tests": [
                {"args": [2], "expected": 2, "comparison": "exact"},
                {"args": [3, 4], "expected": 7, "comparison": "exact"},
            ],
            "extraction_error": None,
        }
        with self.assertRaisesRegex(ProblemSpecError, "has 1 arguments"):
            ProblemSpec.from_json(json.dumps(data))

    def test_requires_exactly_two_test_cases(self):
        data = {
            "entry_point": {
                "class_name": "Solution",
                "method_name": "add",
                "parameters": [],
            },
            "tests": [{"args": [], "expected": 2, "comparison": "exact"}],
        }
        with self.assertRaisesRegex(ProblemSpecError, "exactly two"):
            ProblemSpec.from_json(json.dumps(data))


class CandidateParserTests(unittest.TestCase):
    def test_extracts_single_python_block(self):
        code = extract_python_code("```python\nclass Solution:\n    pass\n```")
        self.assertIn("class Solution", code)

    def test_rejects_multiple_code_blocks(self):
        with self.assertRaisesRegex(CandidateFormatError, "exactly one"):
            extract_python_code("```python\npass\n```\n```python\npass\n```")

    def test_validates_required_method_arity(self):
        spec = make_spec()
        source = "class Solution:\n    def add(self, left, right):\n        return left + right\n"
        validate_entry_point(source, spec)
        with self.assertRaisesRegex(CandidateFormatError, "accepts 1 positional"):
            validate_entry_point(
                "class Solution:\n    def add(self, left):\n        return left\n",
                spec,
            )

    def test_accepts_type_annotations_in_the_method_signature(self):
        source = (
            "class Solution:\n"
            "    def add(self, left: int, right: int) -> int:\n"
            "        return left + right\n"
        )
        validate_entry_point(source, make_spec())

    def test_accepts_is_match_signature_with_annotations(self):
        source = (
            "class Solution:\n"
            "    def isMatch(self, s: str, p: str) -> bool:\n"
            "        return s == p\n"
        )
        spec = ProblemSpec.from_json(
            json.dumps(
                {
                    "entry_point": {
                        "class_name": "Solution",
                        "method_name": "isMatch",
                        "parameters": ["s", "p"],
                    },
                    "tests": [
                        {"args": ["a", "a"], "expected": True, "comparison": "exact"},
                        {"args": ["a", "b"], "expected": False, "comparison": "exact"},
                    ],
                    "extraction_error": None,
                }
            )
        )
        validate_entry_point(source, spec)

    def test_rejects_nested_helper_functions(self):
        source = (
            "class Solution:\n"
            "    def add(self, left, right):\n"
            "        def calculate():\n"
            "            return left + right\n"
            "        return calculate()\n"
        )
        with self.assertRaisesRegex(CandidateFormatError, "nested helper functions"):
            validate_entry_point(source, make_spec())

    def test_rejects_extra_helper_functions_and_methods(self):
        with self.assertRaisesRegex(CandidateFormatError, "top-level helper functions"):
            validate_entry_point(
                "def helper():\n    return 1\n"
                "class Solution:\n"
                "    def add(self, left, right):\n"
                "        return left + right\n",
                make_spec(),
            )

        with self.assertRaisesRegex(CandidateFormatError, "extra methods"):
            validate_entry_point(
                "class Solution:\n"
                "    def add(self, left, right):\n"
                "        return left + right\n"
                "    def helper(self):\n"
                "        return 1\n",
                make_spec(),
            )

    def test_rejects_recursive_entry_point(self):
        source = (
            "class Solution:\n"
            "    def add(self, left, right):\n"
            "        if left:\n"
            "            return self.add(left - 1, right + 1)\n"
            "        return right\n"
        )
        with self.assertRaisesRegex(CandidateFormatError, "recursive calls are not allowed"):
            validate_entry_point(source, make_spec())


class SandboxExecutionTests(unittest.TestCase):
    def test_executes_all_supplied_tests_in_isolation(self):
        executor = SandboxExecutor(timeout_seconds=5)
        candidate = (
            "```python\n"
            "class Solution:\n"
            "    def add(self, left, right):\n"
            "        print('debug output is suppressed')\n"
            "        return left + right\n"
            "```"
        )
        result = executor.evaluate(candidate, make_spec())
        self.assertTrue(result.passed, result.repair_feedback(make_spec()))
        self.assertEqual(len(result.outcomes), 2)

    def test_returns_failed_test_feedback_without_marking_candidate_passed(self):
        executor = SandboxExecutor(timeout_seconds=5)
        candidate = "class Solution:\n    def add(self, left, right):\n        return 0\n"
        spec = make_spec()
        result = executor.evaluate(candidate, spec)
        self.assertFalse(result.passed)
        self.assertIn('"test_number": 1', result.repair_feedback(spec))

    def test_unordered_comparison_accepts_a_different_collection_order(self):
        spec = ProblemSpec.from_json(
            json.dumps(
                {
                    "entry_point": {
                        "class_name": "Solution",
                        "method_name": "values",
                        "parameters": ["items"],
                    },
                    "tests": [
                        {
                            "args": [[1, 2]],
                            "expected": [1, 2],
                            "comparison": "unordered",
                        },
                        {
                            "args": [[4, 5]],
                            "expected": [4, 5],
                            "comparison": "unordered",
                        },
                    ],
                    "extraction_error": None,
                }
            )
        )
        candidate = "class Solution:\n    def values(self, items):\n        return items[::-1]\n"

        result = SandboxExecutor(timeout_seconds=5).evaluate(candidate, spec)

        self.assertTrue(result.passed, result.repair_feedback(spec))

    def test_runs_two_example_calls_independently(self):
        spec = ProblemSpec.from_json(
            json.dumps(
                {
                    "entry_point": {
                        "class_name": "Solution",
                        "method_name": "double",
                        "parameters": ["value"],
                    },
                    "tests": [
                        {"args": [3], "expected": 6, "comparison": "exact"},
                        {"args": [5], "expected": 10, "comparison": "exact"},
                    ],
                    "extraction_error": None,
                }
            )
        )
        candidate = "class Solution:\n    def double(self, value):\n        return value * 2\n"

        result = SandboxExecutor(timeout_seconds=5).evaluate(candidate, spec)

        self.assertTrue(result.passed, result.repair_feedback(spec))
        self.assertEqual(len(result.outcomes), 2)


if __name__ == "__main__":
    unittest.main()
