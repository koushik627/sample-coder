import ast
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen

from dotenv import load_dotenv

import system_prompt
from agents import CodingAgent, ProblemSpecAgent
from rag import PatternRAG
from rag.embeddings import DEFAULT_EMBEDDING_MODEL
from sandbox import ProblemSpec, SandboxExecutor
from sandbox.code_parser import CandidateFormatError, extract_python_code, validate_entry_point
from sandbox.models import TestCase
from workflow import SolverOrchestrator


DATASET = "newfacade/LeetCodeDataset"
SPLIT = "test"
PAGE_SIZE = 100
SELECTED_PROBLEMS = (
    "shortest-distance-after-road-addition-queries-ii",
    "find-the-count-of-monotonic-pairs-i",
    "count-substrings-that-satisfy-k-constraint-ii",
    "count-almost-equal-pairs-ii",
    "select-cells-in-grid-with-maximum-score",
    "maximum-xor-score-subarray-queries",
    "maximum-total-area-occupied-by-pistons",
    "find-the-maximum-sequence-value-of-array",
    "length-of-the-longest-increasing-path",
    "sum-of-consecutive-subsequences",
)
SAMPLE_DIR = Path("sample_codes")
RESULTS_FILE = Path("results.md")
SUITE_TIMEOUT_SECONDS = 15
SUITE_CPU_SECONDS = 10
SUITE_MEMORY_MB = 2048


class RecordingCodingAgent(CodingAgent):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.pipeline_records = []
        self.record_pipeline = False
        self._record_lock = threading.Lock()
        self._call_number = 0

    def generate_coding_solution(self, user_prompt, retrieved_patterns=None):
        if self.record_pipeline:
            with self._record_lock:
                self._call_number += 1
                call_number = self._call_number
        started = time.perf_counter()
        try:
            response = super().generate_coding_solution(
                user_prompt,
                retrieved_patterns=retrieved_patterns,
            )
        except Exception as error:
            if self.record_pipeline:
                self.pipeline_records.append(
                    {
                        "model": self.model_name,
                        "call_number": call_number,
                        "duration_seconds": time.perf_counter() - started,
                        "error": f"{type(error).__name__}: {error}",
                        "response": "",
                    }
                )
            raise
        if self.record_pipeline:
            self.pipeline_records.append(
                {
                    "model": self.model_name,
                    "call_number": call_number,
                    "duration_seconds": time.perf_counter() - started,
                    "error": None,
                    "response": response,
                }
            )
        return response


def fetch_selected_problems() -> list[dict]:
    selected = set(SELECTED_PROBLEMS)
    records = {}
    offset = 0
    while selected - records.keys():
        query = urlencode(
            {
                "dataset": DATASET,
                "config": "default",
                "split": SPLIT,
                "offset": offset,
                "length": PAGE_SIZE,
            }
        )
        url = f"https://datasets-server.huggingface.co/rows?{query}"
        for attempt in range(4):
            try:
                with urlopen(url, timeout=120) as response:
                    rows = json.load(response)["rows"]
                break
            except (HTTPError, URLError, TimeoutError):
                if attempt == 3:
                    raise
                time.sleep(2)
        if not rows:
            break
        for item in rows:
            row = item["row"]
            if row.get("task_id") in selected:
                records[row["task_id"]] = row
        offset += len(rows)

    missing = selected - records.keys()
    if missing:
        raise RuntimeError(f"Dataset is missing selected problem(s): {sorted(missing)}")
    ordered = [records[problem_id] for problem_id in SELECTED_PROBLEMS]
    for row in ordered:
        if row.get("difficulty") != "Hard":
            raise RuntimeError(f"{row['task_id']} is not marked Hard in the dataset")
        if len(re.findall(r"(?im)^\s*Example\s+\d+\s*:", row["problem_description"])) != 2:
            raise RuntimeError(f"{row['task_id']} does not have exactly two examples")
        if not isinstance(row.get("test"), str) or "def check(candidate)" not in row["test"]:
            raise RuntimeError(f"{row['task_id']} has no supported dataset test harness")
        ast.parse(row["test"])
    return ordered


def get_interface(row: dict) -> tuple[str, str, tuple[str, ...]]:
    match = re.fullmatch(
        r"([A-Za-z_]\w*)\(\)\.([A-Za-z_]\w*)",
        row["entry_point"],
    )
    if not match:
        raise ValueError(f"Unsupported dataset entry point: {row['entry_point']!r}")
    class_name, method_name = match.groups()

    starter_source = row["starter_code"]
    try:
        starter = ast.parse(starter_source)
    except IndentationError:
        starter = ast.parse(starter_source.rstrip() + "\n        pass\n")
    class_node = next(
        node for node in starter.body
        if isinstance(node, ast.ClassDef) and node.name == class_name
    )
    method = next(
        node for node in class_node.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        and node.name == method_name
    )
    arguments = method.args.posonlyargs + method.args.args
    if arguments and arguments[0].arg in ("self", "cls"):
        arguments = arguments[1:]
    return class_name, method_name, tuple(argument.arg for argument in arguments)


def make_problem_prompt(row: dict) -> str:
    title = row["task_id"].replace("-", " ").title()
    return (
        f"Problem: {title}\n\n"
        f"{row['problem_description']}\n\n"
        "LeetCode starter code and required method signature:\n"
        f"{row['starter_code']}"
    )


def make_interface_spec(row: dict) -> ProblemSpec:
    class_name, method_name, parameters = get_interface(row)
    placeholder = TestCase(args=[None] * len(parameters), expected=None)
    return ProblemSpec(
        class_name=class_name,
        method_name=method_name,
        parameters=parameters,
        tests=(placeholder, placeholder),
    )


def _dataset_worker_source() -> str:
    return f'''import ast
import contextlib
import io
import json
import resource
import sys
import typing

def set_limit(resource_id, requested):
    _, hard = resource.getrlimit(resource_id)
    limit = requested if hard == resource.RLIM_INFINITY else min(requested, hard)
    resource.setrlimit(resource_id, (limit, limit))

set_limit(resource.RLIMIT_CPU, {SUITE_CPU_SECONDS})
set_limit(resource.RLIMIT_AS, {SUITE_MEMORY_MB} * 1024 * 1024)
set_limit(resource.RLIMIT_FSIZE, 1024 * 1024)
set_limit(resource.RLIMIT_NPROC, 32)
set_limit(resource.RLIMIT_NOFILE, 64)
set_limit(resource.RLIMIT_CORE, 0)

with open("/work/metadata.json", encoding="utf-8") as file:
    metadata = json.load(file)
namespace = {{
    "__name__": "__solution__",
    **{{key: value for key, value in vars(typing).items() if not key.startswith("_")}},
}}
assertions = []

def record_assertion(expression, passed, error):
    assertions.append({{
        "expression": expression,
        "passed": passed,
        "error": error,
    }})

class AssertionRecorder(ast.NodeTransformer):
    def visit_Assert(self, node):
        expression = ast.unparse(node.test)
        handler = ast.ExceptHandler(
            type=ast.Name(id="Exception", ctx=ast.Load()),
            name="_benchmark_error",
            body=[ast.Expr(value=ast.Call(
                func=ast.Name(id="record_assertion", ctx=ast.Load()),
                args=[
                    ast.Constant(value=expression),
                    ast.Constant(value=False),
                    ast.Call(
                        func=ast.Name(id="str", ctx=ast.Load()),
                        args=[ast.Name(id="_benchmark_error", ctx=ast.Load())],
                        keywords=[],
                    ),
                ],
                keywords=[],
            ))],
        )
        result = ast.Try(
            body=[node],
            handlers=[handler],
            orelse=[ast.Expr(value=ast.Call(
                func=ast.Name(id="record_assertion", ctx=ast.Load()),
                args=[
                    ast.Constant(value=expression),
                    ast.Constant(value=True),
                    ast.Constant(value=""),
                ],
                keywords=[],
            ))],
            finalbody=[],
        )
        return ast.copy_location(result, node)

error = None
with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
    try:
        with open("/work/solution.py", encoding="utf-8") as file:
            source = file.read()
        exec(compile(source, "/work/solution.py", "exec"), namespace)

        def candidate(*args, **kwargs):
            solution = namespace[metadata["class_name"]]()
            return getattr(solution, metadata["method_name"])(*args, **kwargs)

        namespace["record_assertion"] = record_assertion
        with open("/work/tests.py", encoding="utf-8") as file:
            test_tree = ast.parse(file.read(), filename="/work/tests.py")
        test_tree = AssertionRecorder().visit(test_tree)
        ast.fix_missing_locations(test_tree)
        exec(compile(test_tree, "/work/tests.py", "exec"), namespace)
        namespace["check"](candidate)
    except Exception as exception:
        error = f"{{type(exception).__name__}}: {{exception}}"

print(json.dumps({{"assertions": assertions, "error": error}}))
'''


def evaluate_dataset_suite(
    response: str,
    row: dict,
    spec: ProblemSpec,
    sandbox: SandboxExecutor,
) -> dict:
    try:
        source = extract_python_code(response)
        validate_entry_point(source, spec)
    except CandidateFormatError as error:
        return {
            "passed": 0,
            "total": 0,
            "error": f"format: {error}",
            "failures": [],
            "duration_seconds": 0.0,
        }

    class_name, method_name, _ = get_interface(row)
    metadata = {"class_name": class_name, "method_name": method_name}
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="leetcode-dataset-suite-") as directory:
        work = Path(directory)
        (work / "solution.py").write_text(source, encoding="utf-8")
        (work / "tests.py").write_text(row["test"], encoding="utf-8")
        (work / "metadata.json").write_text(
            json.dumps(metadata),
            encoding="utf-8",
        )
        (work / "worker.py").write_text(_dataset_worker_source(), encoding="utf-8")
        command = sandbox._base_command() + [
            "--dir", "/work",
            "--ro-bind", str(work), "/work",
            "--chdir", "/work",
            "--",
            sandbox.python,
            "-I",
            "-S",
            "/work/worker.py",
        ]
        try:
            process = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=SUITE_TIMEOUT_SECONDS,
                env={"PATH": "/usr/bin", "HOME": "/tmp", "PYTHONIOENCODING": "utf-8"},
                check=False,
            )
        except subprocess.TimeoutExpired:
            return {
                "passed": 0,
                "total": 0,
                "error": f"dataset suite exceeded {SUITE_TIMEOUT_SECONDS}s",
                "failures": [],
                "duration_seconds": time.perf_counter() - started,
            }

    if process.returncode:
        detail = (process.stderr or process.stdout).strip()
        return {
            "passed": 0,
            "total": 0,
            "error": f"sandbox exited {process.returncode}: {detail[:300]}",
            "failures": [],
            "duration_seconds": time.perf_counter() - started,
        }
    try:
        outcome = json.loads(process.stdout)
    except json.JSONDecodeError as error:
        return {
            "passed": 0,
            "total": 0,
            "error": f"invalid dataset worker output: {error}",
            "failures": [],
            "duration_seconds": time.perf_counter() - started,
        }

    assertions = outcome["assertions"]
    failures = [item for item in assertions if not item["passed"]]
    error = outcome.get("error")
    if error:
        failures.append({"expression": "test harness", "error": error})
    return {
        "passed": sum(item["passed"] for item in assertions),
        "total": len(assertions),
        "error": error,
        "failures": failures[:5],
        "duration_seconds": time.perf_counter() - started,
    }


def format_suite(result: dict | None) -> str:
    if result is None:
        return "Not run"
    if result["error"] and result["total"] == 0:
        return f"ERROR ({result['error']})"
    status = "PASS" if result["passed"] == result["total"] and not result["error"] else "FAIL"
    return f"{status} ({result['passed']}/{result['total']})"


def compact(value: object, limit: int = 240) -> str:
    return " ".join(str(value).split())[:limit]


def write_problem_codes(
    row: dict,
    records: list[dict],
    selected_code: str | None,
    direct_results: dict[str, dict],
) -> None:
    task_id = row["task_id"]
    SAMPLE_DIR.mkdir(exist_ok=True)
    sections = [f"# Agentic candidates for {task_id}\n"]
    for record in sorted(records, key=lambda item: (item["model"], item["call_number"])):
        sections.append(
            f"\n# Candidate {record['call_number']} from {record['model']}\n"
            f"# Dataset edge-case suite: {format_suite(record.get('dataset_suite'))}\n"
        )
        sections.append(record.get("response") or f"# Generation error: {record['error']}\n")
    if selected_code:
        sections.append("\n# Final code selected by the deterministic orchestrator\n")
        sections.append(selected_code)
    (SAMPLE_DIR / f"{task_id}.txt").write_text(
        "\n".join(sections),
        encoding="utf-8",
    )

    for model, result in direct_results.items():
        filename = re.sub(r"[^A-Za-z0-9._-]+", "-", model)
        content = result.get("response") or f"# Generation error: {result.get('error')}\n"
        (SAMPLE_DIR / f"{task_id}--{filename}-direct.txt").write_text(
            content,
            encoding="utf-8",
        )


def _markdown_suite(result: dict | None) -> str:
    return format_suite(result).replace("|", "\\|")


def write_results(
    rows: list[dict],
    results: dict[str, dict],
    model_a: str,
    model_b: str,
    translator: str,
    max_repairs: int,
    complete: bool,
) -> None:
    status = "Complete" if complete else f"In progress ({len(results)}/{len(rows)} problems finished)"
    lines = [
        "# Hard LeetCode Dataset Benchmark",
        "",
        f"**Run status:** {status}",
        "",
        f"- Dataset: [{DATASET}](https://huggingface.co/datasets/{DATASET}), `default/{SPLIT}` split.",
        "- Selection: ten distinct hard tasks chosen before generation; all have exactly two examples and an executable `check(candidate)` test suite.",
        f"- Pipeline models: translator `{translator}`; coders `{model_a}` and `{model_b}`; repairs per problem: {max_repairs}.",
        "- Direct baselines: one-shot model calls with the same coding prompt, without RAG or repair. The agentic pipeline uses the configured RAG, spec extraction, parallel coding, deterministic selection, and repairs.",
        f"- Independent correctness suite: dataset-provided assertions executed in Bubblewrap; {SUITE_CPU_SECONDS}s CPU, {SUITE_MEMORY_MB} MiB memory, {SUITE_TIMEOUT_SECONDS}s wall limit per candidate.",
        "- Timing note: pipeline time includes spec extraction, RAG, candidate calls, repairs, and the pipeline's two-example checks; direct time is one-shot generation. Independent dataset-suite rechecks are excluded.",
        "- The dataset assertion suite is not LeetCode's hidden test suite. No LeetCode submissions were made; official verdicts are unavailable and marked **Not submitted**.",
        "",
        "## Summary",
        "",
    ]
    for label, get_result in (
        ("Agentic pipeline", lambda result: result["pipeline"].get("selected_suite")),
        ("Direct " + model_a, lambda result: result["direct"].get(model_a, {}).get("dataset_suite")),
        ("Direct " + model_b, lambda result: result["direct"].get(model_b, {}).get("dataset_suite")),
    ):
        solved = sum(
            suite is not None
            and suite["total"] > 0
            and suite["passed"] == suite["total"]
            and not suite["error"]
            for result in results.values()
            for suite in (get_result(result),)
        )
        lines.append(f"- Full dataset-suite solves: **{solved}/{len(rows)}** for {label}.")

    completed = list(results.values())
    if completed:
        selected_count = sum(
            result["pipeline"].get("selected_suite") is not None
            for result in completed
        )
        mean_pipeline = sum(
            result["pipeline"]["duration_seconds"] for result in completed
        ) / len(completed)
        mean_a = sum(
            result["direct"][model_a]["duration_seconds"] for result in completed
        ) / len(completed)
        mean_b = sum(
            result["direct"][model_b]["duration_seconds"] for result in completed
        ) / len(completed)
        lines.extend(
            [
                f"- The pipeline returned selected code for **{selected_count}/{len(rows)}** problems.",
                f"- Mean wall time: pipeline **{mean_pipeline:.1f}s**, direct {model_a} **{mean_a:.1f}s**, direct {model_b} **{mean_b:.1f}s**.",
                f"- Dataset assertion statements across the selected set: **{sum(sum(isinstance(node, ast.Assert) for node in ast.walk(ast.parse(row['test']))) for row in rows)}**.",
            ]
        )
    lines.extend(
        [
            "",
        "| Problem | Difficulty | Agentic selected code (dataset tests) | Direct " + model_a + " | Direct " + model_b + " | Agentic wall | Direct " + model_a + " time | Direct " + model_b + " time | LeetCode verdict |",
        "|---|---|---|---|---|---:|---:|---:|---|",
        ]
    )
    for row in rows:
        result = results.get(row["task_id"])
        if result is None:
            lines.append(
                f"| {row['task_id']} | Hard | Not run | Not run | Not run | — | — | — | Not submitted |"
            )
            continue
        direct_a = result["direct"].get(model_a, {})
        direct_b = result["direct"].get(model_b, {})
        pipeline = result.get("pipeline", {})
        selected_suite = pipeline.get("selected_suite")
        lines.append(
            "| "
            + " | ".join(
                (
                    row["task_id"],
                    "Hard",
                    _markdown_suite(selected_suite),
                    _markdown_suite(direct_a.get("dataset_suite")),
                    _markdown_suite(direct_b.get("dataset_suite")),
                    f"{pipeline.get('duration_seconds', 0):.1f}s",
                    f"{direct_a.get('duration_seconds', 0):.1f}s",
                    f"{direct_b.get('duration_seconds', 0):.1f}s",
                    "Not submitted",
                )
            )
            + " |"
        )

    lines.extend(["", "## Per-problem details", ""])
    for row in rows:
        result = results.get(row["task_id"])
        if result is None:
            continue
        pipeline = result.get("pipeline", {})
        candidates = pipeline.get("candidates", [])
        candidate_summary = ", ".join(
            f"{item['model']} call {item['call_number']}: "
            f"{format_suite(item.get('dataset_suite'))}"
            for item in candidates
        ) or "No candidate response captured."
        if (pipeline.get("error") or "").startswith("No verified solution after"):
            pipeline_status = (
                f"No candidate passed the pipeline's example-test gate after "
                f"{pipeline.get('repair_attempt', 0)} repair round(s)."
            )
        else:
            pipeline_status = compact(
                pipeline.get("error")
                or pipeline.get("selection_reason")
                or "no final selection"
            )
        lines.extend(
            [
                f"### {row['task_id']} (question {row['question_id']})",
                "",
                f"- Tags: {', '.join(row.get('tags') or [])}",
                f"- Orchestrator: {pipeline.get('selected_coder', 'none selected')}; "
                f"repairs used: {pipeline.get('repair_attempt', 0)}; "
                f"candidates evaluated independently: {candidate_summary}",
                f"- Pipeline status: {pipeline_status}",
                f"- Direct {model_a}: {_markdown_suite(result['direct'].get(model_a, {}).get('dataset_suite'))}; "
                f"{compact(result['direct'].get(model_a, {}).get('error') or 'no generation error')}.",
                f"- Direct {model_b}: {_markdown_suite(result['direct'].get(model_b, {}).get('dataset_suite'))}; "
                f"{compact(result['direct'].get(model_b, {}).get('error') or 'no generation error')}.",
                "",
            ]
        )
    RESULTS_FILE.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    load_dotenv()
    translator = os.getenv("TRANSLATOR_MODEL_NAME")
    model_a = os.getenv("CODING_MODEL_NAME")
    model_b = os.getenv("CODING_MODEL_B_NAME")
    try:
        max_repairs = int(os.getenv("MAX_REPAIR_ATTEMPTS", "0"))
        if max_repairs < 0:
            raise ValueError
    except ValueError:
        raise RuntimeError("MAX_REPAIR_ATTEMPTS must be a non-negative integer")
    if not translator or not model_a or not model_b or model_a == model_b:
        raise RuntimeError("Set distinct coding models and a translator in .env")

    print("Fetching the selected LeetCode dataset test-split rows.", flush=True)
    rows = fetch_selected_problems()
    SAMPLE_DIR.mkdir(exist_ok=True)
    results = {}
    write_results(rows, results, model_a, model_b, translator, max_repairs, False)

    sandbox = SandboxExecutor()
    rag = PatternRAG(
        embedding_model=os.getenv("RAG_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
    )
    coding_agent_a = RecordingCodingAgent(
        model_name=model_a,
        system_prompt=system_prompt.CODING_PROMPT,
        num_ctx=4096,
        num_predict=6000,
        think=False,
        pattern_rag=rag,
    )
    coding_agent_b = RecordingCodingAgent(
        model_name=model_b,
        system_prompt=system_prompt.CODING_PROMPT,
        num_ctx=4096,
        num_predict=6000,
        think=False,
        pattern_rag=rag,
    )
    spec_agent = ProblemSpecAgent(
        model_name=translator,
        system_prompt=system_prompt.PROBLEM_SPEC_PROMPT,
        num_ctx=4096,
        num_predict=1500,
        temperature=0,
        think=False,
    )
    orchestrator = SolverOrchestrator(
        spec_agent=spec_agent,
        coding_agent_a=coding_agent_a,
        coding_agent_b=coding_agent_b,
        sandbox=sandbox,
        pattern_rag=rag,
    )

    for index, row in enumerate(rows, start=1):
        task_id = row["task_id"]
        prompt = make_problem_prompt(row)
        interface_spec = make_interface_spec(row)
        print(f"[{index}/{len(rows)}] {task_id}: direct {model_a}", flush=True)
        direct_results = {}
        for model, agent in ((model_a, coding_agent_a), (model_b, coding_agent_b)):
            started = time.perf_counter()
            try:
                response = agent.generate_coding_solution(prompt, retrieved_patterns=[])
                error = None
            except Exception as exception:
                response = ""
                error = f"{type(exception).__name__}: {exception}"
            elapsed = time.perf_counter() - started
            suite = (
                evaluate_dataset_suite(response, row, interface_spec, sandbox)
                if response
                else None
            )
            direct_results[model] = {
                "response": response,
                "error": error,
                "duration_seconds": elapsed,
                "dataset_suite": suite,
            }
            print(
                f"  {model}: {format_suite(suite)} in {elapsed:.1f}s",
                flush=True,
            )

        coding_agent_a.pipeline_records.clear()
        coding_agent_b.pipeline_records.clear()
        coding_agent_a._call_number = 0
        coding_agent_b._call_number = 0
        coding_agent_a.record_pipeline = True
        coding_agent_b.record_pipeline = True
        started = time.perf_counter()
        try:
            state = orchestrator.run(prompt, max_repairs)
            pipeline_error = state.get("error")
        except Exception as exception:
            state = {}
            pipeline_error = f"{type(exception).__name__}: {exception}"
        finally:
            coding_agent_a.record_pipeline = False
            coding_agent_b.record_pipeline = False
        pipeline_elapsed = time.perf_counter() - started
        candidates = (
            coding_agent_a.pipeline_records + coding_agent_b.pipeline_records
        )
        for candidate in candidates:
            candidate["dataset_suite"] = (
                evaluate_dataset_suite(
                    candidate["response"],
                    row,
                    interface_spec,
                    sandbox,
                )
                if candidate["response"]
                else None
            )

        selected_code = state.get("final_code")
        selected_suite = (
            evaluate_dataset_suite(selected_code, row, interface_spec, sandbox)
            if selected_code
            else None
        )
        pipeline_result = {
            "duration_seconds": pipeline_elapsed,
            "repair_attempt": state.get("repair_attempt", 0),
            "selected_coder": state.get("selected_coder"),
            "selection_reason": state.get("selection_reason"),
            "error": pipeline_error,
            "selected_suite": selected_suite,
            "candidates": candidates,
        }
        write_problem_codes(row, candidates, selected_code, direct_results)
        results[task_id] = {
            "direct": direct_results,
            "pipeline": pipeline_result,
        }
        write_results(
            rows,
            results,
            model_a,
            model_b,
            translator,
            max_repairs,
            index == len(rows),
        )
        print(
            f"  pipeline: {format_suite(selected_suite)} "
            f"(selected {state.get('selected_coder', 'none')}) in "
            f"{pipeline_elapsed:.1f}s",
            flush=True,
        )

    print(f"Benchmark complete. Results: {RESULTS_FILE}; code: {SAMPLE_DIR}/", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
