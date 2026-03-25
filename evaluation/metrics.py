from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


@dataclass(frozen=True)
class TokenUsage:
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


@dataclass(frozen=True)
class RunMetrics:
    query: str
    approach: str
    answer: str
    time_taken_s: float
    tokens: TokenUsage


def append_result_csv(csv_path: str | Path, metrics: RunMetrics) -> None:
    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not csv_path.exists()

    with csv_path.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(
                [
                    "query",
                    "approach",
                    "answer",
                    "time_taken_s",
                    "prompt_tokens",
                    "completion_tokens",
                    "total_tokens",
                ]
            )
        w.writerow(
            [
                metrics.query,
                metrics.approach,
                metrics.answer,
                f"{metrics.time_taken_s:.4f}",
                metrics.tokens.prompt_tokens,
                metrics.tokens.completion_tokens,
                metrics.tokens.total_tokens,
            ]
        )

