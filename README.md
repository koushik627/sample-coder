# LeetCode Coding Agent

This project uses Ollama models to help solve LeetCode problems. The pipeline
retrieves relevant coding patterns, asks two coding models for solutions, checks
their code against the examples in the problem, and chooses a candidate. If a
candidate fails the checks, the models can try to repair it.

The checks and candidate selection are handled by the program, not another
model. They help catch issues, but they cannot guarantee that a solution will
pass LeetCode's hidden tests.

## What you need

- Python
- [Ollama](https://ollama.com/) installed and running
- Linux with `bwrap` (Bubblewrap) on your `PATH` to run code in the sandbox

## Set up

From the project directory, install the Python packages:

```sh
pip install -r requirements.txt
```

Create your local settings file and download the default models:

```sh
cp .env.example .env
ollama pull gemma3:4b
ollama pull qwen2.5-coder:3b
ollama pull nomic-embed-text
```

Edit `.env` to choose different models or change the number of repair attempts.
The available settings are documented in `.env.example`. The `.env` file is
for your local setup and is not committed to Git.

## Solve a problem

Run the program from the project directory:

```sh
python main.py
```

Paste the full problem statement, then press Ctrl+D when you are done. The
solver expects a LeetCode-style class and method, along with two examples it
can parse and run.

## Run the benchmark

```sh
python benchmark_hard.py
```

The benchmark compares the configured models on ten hard problems. It checks
their code against the dataset's tests and writes the results to `results.md`;
the generated code is saved in `sample_codes/`. It does not submit anything to
LeetCode, so it cannot report official LeetCode verdicts.

## Current limitations

- The verifier supports straightforward inputs and outputs that can be
  represented as JSON. It does not currently handle custom data structures,
  stateful calls, or solutions that modify inputs and return no value.
- The solution must be written directly in the required method. Helper
  functions, extra methods or classes, lambdas, and recursion are not accepted.
- Type annotations on the required method are allowed.
- Passing the examples is useful, but it does not prove that the solution is
  correct or efficient for every test case.

For details on how pattern retrieval works, see [rag/README.md](rag/README.md).
