import ast
from dataclasses import dataclass


LOOP_TYPES = (ast.For, ast.AsyncFor, ast.While)
COMPREHENSION_TYPES = (
    ast.ListComp,
    ast.SetComp,
    ast.DictComp,
    ast.GeneratorExp,
)
CONTAINER_TYPES = (ast.List, ast.Set, ast.Dict, ast.Tuple)
CONTAINER_FACTORIES = {"list", "set", "dict", "tuple", "deque"}


@dataclass(frozen=True)
class CodeMetrics:
    loop_count: int
    max_loop_nesting: int
    comprehension_count: int
    container_allocations: int

    @property
    def rank(self) -> tuple[int, int, int, int]:
        return (
            self.max_loop_nesting,
            self.loop_count,
            self.container_allocations,
            self.comprehension_count,
        )

    def describe(self) -> str:
        return (
            f"{self.loop_count} loops, max nesting {self.max_loop_nesting}, "
            f"{self.comprehension_count} comprehensions, "
            f"{self.container_allocations} container constructions"
        )


class CodeMetricsAnalyzer:
    def analyze(self, source: str) -> CodeMetrics:
        tree = ast.parse(source)
        nodes = list(ast.walk(tree))
        loops = [node for node in nodes if isinstance(node, LOOP_TYPES)]
        comprehensions = [
            node for node in nodes if isinstance(node, COMPREHENSION_TYPES)
        ]

        loop_count = len(loops) + sum(
            len(node.generators) for node in comprehensions
        )
        container_allocations = sum(
            isinstance(node, CONTAINER_TYPES)
            or isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp))
            or self._is_container_factory(node)
            for node in nodes
        )

        return CodeMetrics(
            loop_count=loop_count,
            max_loop_nesting=self._max_loop_nesting(tree),
            comprehension_count=len(comprehensions),
            container_allocations=container_allocations,
        )

    def _max_loop_nesting(self, node: ast.AST, depth: int = 0) -> int:
        if isinstance(node, LOOP_TYPES):
            depth += 1
        elif isinstance(node, COMPREHENSION_TYPES):
            depth += len(node.generators)

        max_depth = depth
        for child in ast.iter_child_nodes(node):
            max_depth = max(max_depth, self._max_loop_nesting(child, depth))
        return max_depth

    @staticmethod
    def _is_container_factory(node: ast.AST) -> bool:
        if not isinstance(node, ast.Call):
            return False
        if isinstance(node.func, ast.Name):
            return node.func.id in CONTAINER_FACTORIES
        return isinstance(node.func, ast.Attribute) and node.func.attr == "deque"


def measure_code(source: str) -> CodeMetrics:
    return CodeMetricsAnalyzer().analyze(source)
