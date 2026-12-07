import time
import ollama

class CodingAgent:
    def __init__(self, model_name, system_prompt, num_ctx=4096,
                 num_predict=6000, think=None, pattern_rag=None, rag_top_k=3):
        self.model_name = model_name
        self.system_prompt = system_prompt
        self.num_ctx = num_ctx
        self.num_predict = num_predict
        self.think = think          # None = model default, True/False to force
        self.pattern_rag = pattern_rag
        self.rag_top_k = rag_top_k
        self.client = ollama.Client(timeout=900)

    def generate_coding_solution(self, user_prompt, retrieved_patterns=None):
        prompt = user_prompt
        patterns = retrieved_patterns
        if patterns is None and self.pattern_rag is not None:
            patterns = self.pattern_rag.retrieve(user_prompt, top_k=self.rag_top_k)
        if patterns and self.pattern_rag is not None:
            prompt = (
                f"{user_prompt}\n\n"
                "RETRIEVED ALGORITHM-PATTERN CONTEXT (reference only; validate against the problem):\n"
                f"{self.pattern_rag.format_context(patterns)}"
            )
        kwargs = dict(
            model=self.model_name,
            system=self.system_prompt,
            prompt=prompt,
            stream=True,
            options={
                "num_ctx": self.num_ctx,
                "num_predict": self.num_predict,
                "temperature": 0.6,
            },
        )
        if self.think is not None:
            kwargs["think"] = self.think    # needs a recent ollama library

        start = time.time()
        text = ""
        try:
            for chunk in self.client.generate(**kwargs):
                text += chunk.get("response", "") or ""
        except Exception as e:
            print(f"Coding call failed after {time.time() - start:.1f}s "
                  f"({len(text)} chars received): {type(e).__name__}: {e}")
            raise
        return text.strip()

    def get_system_prompt(self):
        return self.system_prompt

class ProblemSpecAgent:
    def __init__(self, model_name, system_prompt, num_ctx=4096,
                 num_predict=1500, temperature=0, think=False):
        self.model_name = model_name
        self.system_prompt = system_prompt
        self.num_ctx = num_ctx
        self.num_predict = num_predict
        self.temperature = temperature
        self.think = think          # parsing doesn't need thinking
        self.client = ollama.Client(timeout=900)

    def extract_problem_spec(self, user_prompt):
        kwargs = dict(
            model=self.model_name,
            system=self.system_prompt,
            prompt=user_prompt,
            stream=True,
            format="json",
            options={
                "num_ctx": self.num_ctx,
                "num_predict": self.num_predict,
                "temperature": self.temperature,
            },
        )
        if self.think is not None:
            kwargs["think"] = self.think    # needs a recent ollama library

        start = time.time()
        text = ""
        try:
            for chunk in self.client.generate(**kwargs):
                text += chunk.get("response", "") or ""
        except Exception as e:
            print(f"Problem-spec extraction failed after {time.time() - start:.1f}s "
                  f"({len(text)} chars received): {type(e).__name__}: {e}")
            raise
        return text.strip()

    def get_system_prompt(self):
        return self.system_prompt