import json
import platform
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from .code_parser import CandidateFormatError, extract_python_code, validate_entry_point
from .models import CaseOutcome, ExecutionResult, ProblemSpec


class SandboxUnavailableError(RuntimeError):
    pass


class SandboxExecutor:
    def __init__(self, timeout_seconds: int = 8, memory_limit_mb: int = 1024):
        if platform.system() != "Linux":
            raise SandboxUnavailableError("the Bubblewrap sandbox is currently supported on Linux only")
        self.bwrap = shutil.which("bwrap")
        if self.bwrap is None:
            raise SandboxUnavailableError("Bubblewrap (bwrap) is required but was not found on PATH")
        if timeout_seconds <= 0 or memory_limit_mb <= 0:
            raise ValueError("sandbox timeout and memory limits must be positive")
        self.python = str(Path(sys.executable).resolve())
        self.worker = Path(__file__).with_name("worker.py")
        self.timeout_seconds = timeout_seconds
        self.memory_limit_bytes = memory_limit_mb * 1024 * 1024
        self._check_sandbox()

    def _base_command(self) -> list[str]:
        command = [
            self.bwrap,
            "--unshare-all",
            "--die-with-parent",
            "--ro-bind", "/usr", "/usr",
        ]
        for library_path in ("/lib", "/lib64"):
            if Path(library_path).exists():
                command.extend(["--ro-bind", library_path, library_path])
        command.extend(
            [
                "--proc", "/proc",
                "--dev", "/dev",
                "--size", str(64 * 1024 * 1024),
                "--tmpfs", "/tmp",
            ]
        )
        return command

    def _check_sandbox(self) -> None:
        command = self._base_command() + [
            "--",
            self.python,
            "-I",
            "-S",
            "-c",
            "pass",
        ]
        try:
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                timeout=5,
                env={"PATH": "/usr/bin", "HOME": "/tmp"},
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            raise SandboxUnavailableError(f"could not start Bubblewrap: {error}") from error
        if result.returncode != 0:
            detail = (result.stderr or result.stdout).strip()
            raise SandboxUnavailableError(
                f"Bubblewrap could not create an isolated sandbox: {detail or result.returncode}"
            )

    def evaluate(self, response: str, spec: ProblemSpec) -> ExecutionResult:
        try:
            source_code = extract_python_code(response)
            validate_entry_point(source_code, spec)
        except CandidateFormatError as error:
            return ExecutionResult(source_code=None, error=str(error))

        with tempfile.TemporaryDirectory(prefix="leetcode-sandbox-") as temp_dir:
            work_dir = Path(temp_dir)
            (work_dir / "solution.py").write_text(source_code, encoding="utf-8")
            (work_dir / "spec.json").write_text(spec.to_json(), encoding="utf-8")
            command = self._base_command() + [
                "--dir", "/work",
                "--ro-bind", str(work_dir), "/work",
                "--ro-bind", str(self.worker), "/worker.py",
                "--chdir", "/work",
                "--",
                self.python,
                "-I",
                "-S",
                "/worker.py",
                str(self.memory_limit_bytes),
                str(self.timeout_seconds),
            ]
            with (
                tempfile.TemporaryFile(mode="w+t", encoding="utf-8") as stdout_file,
                tempfile.TemporaryFile(mode="w+t", encoding="utf-8") as stderr_file,
            ):
                try:
                    process = subprocess.run(
                        command,
                        stdout=stdout_file,
                        stderr=stderr_file,
                        text=True,
                        timeout=self.timeout_seconds,
                        env={"PATH": "/usr/bin", "HOME": "/tmp", "PYTHONIOENCODING": "utf-8"},
                        check=False,
                    )
                except subprocess.TimeoutExpired:
                    return ExecutionResult(
                        source_code=source_code,
                        error=f"sandbox execution exceeded {self.timeout_seconds} seconds",
                    )
                except OSError as error:
                    raise SandboxUnavailableError(
                        f"could not start the sandbox worker: {error}"
                    ) from error
                stdout_file.seek(0)
                stderr_file.seek(0)
                stdout = stdout_file.read()
                stderr = stderr_file.read()

        if process.returncode != 0:
            detail = (stderr or stdout).strip()
            return ExecutionResult(
                source_code=source_code,
                error=f"sandbox worker exited with status {process.returncode}: "
                f"{detail or 'no diagnostic output'}",
            )
        try:
            output = json.loads(stdout)
        except json.JSONDecodeError as error:
            return ExecutionResult(
                source_code=source_code,
                error=f"sandbox returned invalid test output: {error}; "
                f"stderr={stderr.strip()[:500]!r}",
            )

        if not isinstance(output, dict):
            return ExecutionResult(
                source_code=source_code,
                error="sandbox returned a non-object JSON result",
            )
        if "load_error" in output:
            return ExecutionResult(source_code=source_code, error=output["load_error"])
        raw_results = output.get("results")
        if not isinstance(raw_results, list) or len(raw_results) != len(spec.tests):
            return ExecutionResult(
                source_code=source_code,
                error="sandbox returned an unexpected number of test results",
            )
        if any(
            not isinstance(item, dict)
            or type(item.get("test_number")) is not int
            or type(item.get("passed")) is not bool
            for item in raw_results
        ):
            return ExecutionResult(
                source_code=source_code,
                error="sandbox returned malformed test results",
            )

        outcomes = tuple(
            CaseOutcome(
                test_number=item["test_number"],
                passed=item["passed"],
                actual=item.get("actual"),
                error=item.get("error"),
            )
            for item in raw_results
        )
        return ExecutionResult(source_code=source_code, outcomes=outcomes)
