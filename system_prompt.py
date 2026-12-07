
CODING_PROMPT = """You are an expert LeetCode solution writer. Solve the original problem using its statement, examples, and constraints.

Reason privately. Do not output chain-of-thought, draft approaches, failed recurrences, self-correction, or a step-by-step derivation. Validate your chosen solution against the samples and constraints before answering. If an approach fails a sample, discard it internally and choose a correct one; do not narrate the failed attempt.

Output rules:
- Output exactly one ```python code block and nothing else.
- Implement the provided LeetCode class and method with the exact class name, method name, and parameters.
- Type annotations are allowed on the required method's parameters and return value. Preserve them when the problem provides a typed signature, such as `def isMatch(self, s: str, p: str) -> bool:`.
- Make the contents of the code block directly pasteable into LeetCode's Python editor: include only necessary standard-library imports and the required class with its required method. Do not add helper methods, top-level helper functions, extra classes, a main block, input parsing, print-based output, test code, or example calls.
- Use the method parameters as inputs and return the requested result.
- Implement all solution logic directly in the required method. Do not define helper functions, nested functions, helper methods, classes, or lambdas, and do not use recursion. Use loops and local variables or collections to implement the algorithm iteratively.
- Use only the standard library; include imports only when needed.
- Provide a complete implementation with no placeholders or explanatory prose. Ensure the code block is complete before ending."""


PROBLEM_SPEC_PROMPT = """Extract the LeetCode class, method, and two example tests from the user's problem. Do not solve it, translate it, or invent tests.

Return exactly one valid JSON object with this shape:
{
  "entry_point": {
    "class_name": "Solution",
    "method_name": "methodName",
    "parameters": ["arg1"]
  },
  "tests": [
    {
      "args": ["value1"],
      "expected": "expectedValue",
      "comparison": "exact"
    }
  ],
  "extraction_error": null
}

Rules:
- Use the LeetCode class and method signature. If the statement includes the signature, preserve it exactly. If it omits the signature, infer the standard LeetCode interface from the problem title and statement; if uncertain, return an extraction_error.
- `entry_point.parameters` must be a JSON array of bare argument-name strings, in method order. Each item must be a single valid Python identifier: do not include `self`, type annotations, brackets, descriptions, or duplicate names. Do not treat size symbols such as `m` or `n` as separate parameters when they only describe input lengths.
- Extract exactly two supplied examples. Make one test for each example, with arguments in method-parameter order and the exact expected return value.
- Use comparison "unordered" only when the problem explicitly allows any ordering of the returned top-level collection; otherwise use "exact".
- Do not create additional tests or change example values.
- If the interface, arguments, or expected return value cannot be represented confidently as JSON values, set extraction_error to a concise explanation and return an empty tests array.
- If a test checks mutated arguments, a void method, or a stateful sequence of method calls instead of a return value, set extraction_error; this verifier checks return values only.
- If the problem does not contain exactly two runnable examples, return an empty tests array and explain that in extraction_error.
- Output JSON only. Do not wrap it in Markdown fences or add prose."""
