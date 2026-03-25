from __future__ import annotations

import os
from dataclasses import dataclass

from openai import OpenAI

from evaluation.metrics import TokenUsage


@dataclass(frozen=True)
class LLMConfig:
    model: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    temperature: float = float(os.getenv("OPENAI_TEMPERATURE", "0.2"))


class OpenAIAnswerer:
    def __init__(self, config: LLMConfig | None = None):
        self.config = config or LLMConfig()
        self.client = OpenAI()

    def answer(self, *, context: str, question: str) -> tuple[str, TokenUsage]:
        prompt = (
            "Context:\n"
            f"{context}\n\n"
            "Question:\n"
            f"{question}\n\n"
            "Answer clearly using the provided context. If the context is insufficient, say what is missing."
        )

        resp = self.client.chat.completions.create(
            model=self.config.model,
            messages=[
                {"role": "system", "content": "You are a helpful assistant that answers using provided context."},
                {"role": "user", "content": prompt},
            ],
            temperature=self.config.temperature,
        )
        text = (resp.choices[0].message.content or "").strip()
        usage = resp.usage
        tokens = TokenUsage(
            prompt_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
            completion_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
            total_tokens=int(getattr(usage, "total_tokens", 0) or 0),
        )
        return text, tokens

