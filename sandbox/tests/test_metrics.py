import unittest

from sandbox.metrics import measure_code


class CodeMetricsTests(unittest.TestCase):
    def test_counts_loops_nesting_comprehensions_and_container_construction(self):
        source = (
            "class Solution:\n"
            "    def solve(self, n):\n"
            "        for i in range(n):\n"
            "            for j in range(n):\n"
            "                pass\n"
            "        values = [i for i in range(n)]\n"
            "        stream = (i for i in range(n))\n"
            "        cache = {}\n"
            "        seen = set()\n"
            "        return values\n"
        )

        metrics = measure_code(source)

        self.assertEqual(metrics.loop_count, 4)
        self.assertEqual(metrics.max_loop_nesting, 2)
        self.assertEqual(metrics.comprehension_count, 2)
        self.assertEqual(metrics.container_allocations, 3)

    def test_rank_prefers_lower_loop_nesting_before_total_loop_count(self):
        less_nested = measure_code(
            "class Solution:\n"
            "    def solve(self, n):\n"
            "        for i in range(n):\n"
            "            pass\n"
            "        for j in range(n):\n"
            "            pass\n"
            "        return n\n"
        )
        nested = measure_code(
            "class Solution:\n"
            "    def solve(self, n):\n"
            "        for i in range(n):\n"
            "            for j in range(n):\n"
            "                pass\n"
            "        return n\n"
        )

        self.assertLess(less_nested.rank, nested.rank)


if __name__ == "__main__":
    unittest.main()
