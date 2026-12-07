import ast
import re

from .models import ProblemSpec


class CandidateFormatError(ValueError):
    pass


_PYTHON_BLOCK = re.compile(r"```(?:python|py)\s*(.*?)```", re.IGNORECASE | re.DOTALL)


def extract_python_code(response: str) -> str:
    blocks = _PYTHON_BLOCK.findall(response)
    if len(blocks) > 1:
        raise CandidateFormatError("candidate must contain exactly one Python code block")
    if blocks:
        source = blocks[0].strip()
    elif "```" in response:
        raise CandidateFormatError("candidate contains a code fence that is not labeled Python")
    else:
        source = response.strip()

    if not source:
        raise CandidateFormatError("candidate contains no Python source code")
    return source


def validate_entry_point(source: str, spec: ProblemSpec) -> None:
    try:
        module = ast.parse(source)
    except SyntaxError as error:
        raise CandidateFormatError(f"candidate has a Python syntax error: {error}") from error

    class_node = None
    for node in module.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            raise CandidateFormatError(
                "top-level helper functions are not allowed; include only the LeetCode class"
            )
        if isinstance(node, ast.ClassDef):
            if node.name != spec.class_name:
                raise CandidateFormatError(
                    "extra classes are not allowed; include only the required LeetCode class"
                )
            if class_node is not None:
                raise CandidateFormatError(
                    f"candidate must define {spec.class_name} exactly once"
                )
            class_node = node
    if class_node is None:
        raise CandidateFormatError(
            f"candidate is missing the required class {spec.class_name}"
        )

    method = None
    for node in class_node.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name != spec.method_name:
                raise CandidateFormatError(
                    "extra methods are not allowed; put the solution in the required method"
                )
            if method is not None:
                raise CandidateFormatError(
                    f"candidate must define {spec.method_name} exactly once"
                )
            method = node
    if method is None:
        raise CandidateFormatError(
            f"candidate is missing the required method "
            f"{spec.class_name}.{spec.method_name}"
        )

    if any(
        isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        for node in ast.walk(method)
        if node is not method
    ):
        raise CandidateFormatError(
            "nested helper functions are not allowed; implement the logic directly in "
            "the entry-point method using loops"
        )
    if any(
        isinstance(node, ast.Lambda)
        or (
            isinstance(node, ast.Call)
            and (
                isinstance(node.func, ast.Name)
                and node.func.id == spec.method_name
                or isinstance(node.func, ast.Attribute)
                and node.func.attr == spec.method_name
            )
        )
        for node in ast.walk(method)
    ):
        raise CandidateFormatError(
            "lambdas and recursive calls are not allowed; implement the logic iteratively "
            "using loops"
        )

    arguments = method.args.posonlyargs + method.args.args
    is_static_method = any(
        isinstance(decorator, ast.Name) and decorator.id == "staticmethod"
        for decorator in method.decorator_list
    )
    if arguments and arguments[0].arg in ("self", "cls") and not is_static_method:
        arguments = arguments[1:]

    if len(arguments) != len(spec.parameters):
        raise CandidateFormatError(
            f"entry point accepts {len(arguments)} positional arguments, "
            f"but the problem specifies {len(spec.parameters)}"
        )
