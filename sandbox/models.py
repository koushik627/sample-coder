import json
import keyword
from dataclasses import dataclass
from typing import Any


class ProblemSpecError(ValueError):
    pass


def _is_identifier(value: Any) -> bool:
    return isinstance(value, str) and value.isidentifier() and not keyword.iskeyword(value)


@dataclass(frozen=True)
class TestCase:
    args: list[Any]
    expected: Any
    comparison: str = "exact"


@dataclass(frozen=True)
class ProblemSpec:
    class_name: str
    method_name: str
    parameters: tuple[str, ...]
    tests: tuple[TestCase, ...]

    @classmethod
    def from_json(cls, content: str) -> "ProblemSpec":
        try:
            data = json.loads(content)
        except json.JSONDecodeError as error:
            raise ProblemSpecError(f"specification was not valid JSON: {error}") from error

        if not isinstance(data, dict):
            raise ProblemSpecError("specification must be a JSON object")
        extraction_error = data.get("extraction_error")
        if extraction_error:
            raise ProblemSpecError(str(extraction_error))

        entry_point = data.get("entry_point")
        if not isinstance(entry_point, dict):
            raise ProblemSpecError("specification is missing the entry_point object")

        class_name = entry_point.get("class_name")
        if not _is_identifier(class_name):
            raise ProblemSpecError("entry_point.class_name must be a Python class name")

        method_name = entry_point.get("method_name")
        if not _is_identifier(method_name):
            raise ProblemSpecError("entry_point.method_name must be a Python identifier")

        parameters = entry_point.get("parameters")
        if not isinstance(parameters, list):
            raise ProblemSpecError("entry_point.parameters must be a JSON array of argument names")
        invalid_parameters = [
            parameter for parameter in parameters if not _is_identifier(parameter)
        ]
        if invalid_parameters:
            raise ProblemSpecError(
                "entry_point.parameters must contain bare Python identifiers; "
                f"invalid value(s): {invalid_parameters!r}"
            )
        if len(set(parameters)) != len(parameters):
            raise ProblemSpecError("entry_point.parameters must not contain duplicate names")

        raw_tests = data.get("tests")
        if not isinstance(raw_tests, list) or len(raw_tests) != 2:
            raise ProblemSpecError("exactly two runnable LeetCode test cases are required")

        tests = []
        for index, raw_test in enumerate(raw_tests, start=1):
            if not isinstance(raw_test, dict):
                raise ProblemSpecError(f"test {index} must be a JSON object")
            args = raw_test.get("args")
            if not isinstance(args, list):
                raise ProblemSpecError(f"test {index}.args must be a JSON array")
            if len(args) != len(parameters):
                raise ProblemSpecError(
                    f"test {index} has {len(args)} arguments but the entry point has "
                    f"{len(parameters)} parameters"
                )
            if "expected" not in raw_test:
                raise ProblemSpecError(f"test {index} is missing its expected result")
            if "comparison" not in raw_test:
                raise ProblemSpecError(f"test {index} is missing its comparison mode")
            comparison = raw_test["comparison"]
            if comparison not in ("exact", "unordered"):
                raise ProblemSpecError(
                    f"test {index}.comparison must be 'exact' or 'unordered'"
                )
            tests.append(TestCase(args=args, expected=raw_test["expected"], comparison=comparison))

        return cls(
            class_name=class_name,
            method_name=method_name,
            parameters=tuple(parameters),
            tests=tuple(tests),
        )

    def to_json(self) -> str:
        return json.dumps(
            {
                "entry_point": {
                    "class_name": self.class_name,
                    "method_name": self.method_name,
                    "parameters": list(self.parameters),
                },
                "tests": [
                    {
                        "args": test.args,
                        "expected": test.expected,
                        "comparison": test.comparison,
                    }
                    for test in self.tests
                ],
            },
            ensure_ascii=False,
            indent=2,
        )


@dataclass(frozen=True)
class CaseOutcome:
    test_number: int
    passed: bool
    actual: str | None = None
    error: str | None = None


@dataclass(frozen=True)
class ExecutionResult:
    source_code: str | None
    outcomes: tuple[CaseOutcome, ...] = ()
    error: str | None = None

    @property
    def passed(self) -> bool:
        return (
            self.source_code is not None
            and self.error is None
            and len(self.outcomes) > 0
            and all(outcome.passed for outcome in self.outcomes)
        )

    def repair_feedback(self, spec: ProblemSpec) -> str:
        failures = []
        for outcome in self.outcomes:
            if outcome.passed:
                continue
            test = spec.tests[outcome.test_number - 1]
            failures.append(
                {
                    "test_number": outcome.test_number,
                    "args": test.args,
                    "expected": test.expected,
                    "actual": outcome.actual,
                    "error": outcome.error,
                }
            )
        return json.dumps(
            {"execution_error": self.error, "failed_tests": failures},
            ensure_ascii=False,
            indent=2,
        )
