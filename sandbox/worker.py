import contextlib
import io
import json
import resource
import sys


def _set_limit(resource_id, requested):
    _, hard_limit = resource.getrlimit(resource_id)
    limit = requested if hard_limit == resource.RLIM_INFINITY else min(requested, hard_limit)
    resource.setrlimit(resource_id, (limit, limit))


def _set_resource_limits(memory_limit_bytes, cpu_seconds):
    _set_limit(resource.RLIMIT_CPU, cpu_seconds)
    _set_limit(resource.RLIMIT_AS, memory_limit_bytes)
    _set_limit(resource.RLIMIT_FSIZE, 1024 * 1024)
    _set_limit(resource.RLIMIT_NPROC, 32)
    _set_limit(resource.RLIMIT_NOFILE, 64)
    _set_limit(resource.RLIMIT_CORE, 0)


def _matches(actual, expected, comparison):
    if comparison == "exact":
        if type(actual) is not type(expected):
            return False
        if isinstance(actual, list):
            return len(actual) == len(expected) and all(
                _matches(left, right, "exact") for left, right in zip(actual, expected)
            )
        if isinstance(actual, dict):
            return (
                actual.keys() == expected.keys()
                and all(_matches(actual[key], expected[key], "exact") for key in actual)
            )
        return actual == expected
    if comparison == "unordered":
        try:
            return (
                isinstance(actual, (list, tuple))
                and isinstance(expected, list)
                and sorted(json.dumps(item, sort_keys=True) for item in actual)
                == sorted(json.dumps(item, sort_keys=True) for item in expected)
            )
        except TypeError:
            return False
    return False


def main():
    _set_resource_limits(int(sys.argv[1]), int(sys.argv[2]))
    with open("/work/spec.json", encoding="utf-8") as spec_file:
        spec = json.load(spec_file)
    with open("/work/solution.py", encoding="utf-8") as source_file:
        source = source_file.read()

    namespace = {"__name__": "__solution__"}
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            exec(compile(source, "/work/solution.py", "exec"), namespace)
    except BaseException as error:
        print(json.dumps({"load_error": f"{type(error).__name__}: {error}"}))
        return

    results = []
    for index, test in enumerate(spec["tests"], start=1):
        try:
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                solution_class = namespace[spec["entry_point"]["class_name"]]
                callable_object = getattr(solution_class(), spec["entry_point"]["method_name"])
                actual = callable_object(*test["args"])
            passed = _matches(actual, test["expected"], test["comparison"])
            results.append(
                {
                    "test_number": index,
                    "passed": passed,
                    "actual": repr(actual)[:1000],
                    "error": None if passed else "result did not match expected value",
                }
            )
        except BaseException as error:
            results.append(
                {
                    "test_number": index,
                    "passed": False,
                    "actual": None,
                    "error": f"{type(error).__name__}: {error}",
                }
            )

    print(json.dumps({"results": results}))


if __name__ == "__main__":
    main()
