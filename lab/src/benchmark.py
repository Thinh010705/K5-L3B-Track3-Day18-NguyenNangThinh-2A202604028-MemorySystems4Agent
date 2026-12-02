from __future__ import annotations

from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
import tempfile
from typing import Any
import unicodedata
from unittest.mock import patch

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


def load_conversations(path: Path) -> list[dict[str, Any]]:
    """TODO CP4: read JSON conversations from disk."""

    return json.loads(path.read_text(encoding="utf-8"))


def recall_points(answer: str, expected: list[str]) -> float:
    """TODO CP4: return 0 / 0.5 / 1 depending on how many expected facts appear."""

    expected = [phrase for phrase in expected if phrase.strip()]
    if not expected:
        return 0.0
    normalized_answer = unicodedata.normalize("NFC", answer).casefold()
    matched = sum(
        unicodedata.normalize("NFC", phrase).casefold() in normalized_answer
        for phrase in expected
    )
    return 1.0 if matched == len(expected) else 0.5 if matched else 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Offline heuristic: 0 for empty, otherwise 1 + 4 * string recall (0–5).

    This rewards a readable answer and expected fact coverage, not semantic accuracy.
    """

    return 0.0 if not answer.strip() else 1.0 + 4.0 * recall_points(answer, expected)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """TODO CP4: evaluate one agent over many conversations.

    Pseudocode:
    1. For each conversation: feed its turns, then immediately ask its recall questions.
    2. Track `agent tokens only`.
    3. Track `prompt tokens processed`.
    4. Give EVERY recall question its own fresh thread. Include those turns in token totals.
    5. Compute average recall and quality.
    6. Record memory file growth and compaction count.
    """

    users = {conversation["user_id"] for conversation in conversations}
    size_before = sum(agent.memory_file_size(user) for user in users)
    thread_ids: list[str] = []
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    for conversation_index, conversation in enumerate(conversations):
        user_id = conversation["user_id"]
        training_thread = f"train:{conversation_index}:{conversation['id']}"
        thread_ids.append(training_thread)
        for turn in conversation["turns"]:
            agent.reply(user_id, training_thread, turn)

        for question_index, item in enumerate(conversation["recall_questions"]):
            recall_thread = f"recall:{conversation_index}:{question_index}:{conversation['id']}"
            thread_ids.append(recall_thread)
            answer = agent.reply(user_id, recall_thread, item["question"])["response"]
            expected = item["expected_contains"]
            recall_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))

    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=sum(agent.token_usage(thread_id) for thread_id in thread_ids),
        prompt_tokens_processed=sum(agent.prompt_token_usage(thread_id) for thread_id in thread_ids),
        recall_score=sum(recall_scores) / len(recall_scores) if recall_scores else 0.0,
        response_quality=sum(quality_scores) / len(quality_scores) if quality_scores else 0.0,
        memory_growth_bytes=sum(agent.memory_file_size(user) for user in users) - size_before,
        compactions=sum(agent.compaction_count(thread_id) for thread_id in thread_ids),
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """TODO CP4: print a markdown table or tabulated output."""

    headers = (
        "Agent", "Agent tokens only", "Prompt tokens processed", "Cross-session recall",
        "Response quality", "Memory growth (bytes)", "Compactions",
    )
    data = [
        (
            row.agent_name, str(row.agent_tokens_only), str(row.prompt_tokens_processed),
            f"{row.recall_score:.2f}", f"{row.response_quality:.2f}",
            str(row.memory_growth_bytes), str(row.compactions),
        )
        for row in rows
    ]
    widths = [max(len(str(value)) for value in (header, *(line[index] for line in data)))
              for index, header in enumerate(headers)]
    def line(values: tuple[str, ...]) -> str:
        return "| " + " | ".join(value.ljust(width) for value, width in zip(values, widths)) + " |"
    return "\n".join((line(headers), line(tuple("-" * width for width in widths)), *(line(row) for row in data)))


def main() -> None:
    """TODO CP4: run both benchmark suites.

    Required benchmark sections:
    - Standard benchmark from `lab/raw-data/conversations.json`
    - Long-context stress benchmark from `lab/raw-data/advanced_long_context.json`

    Compare:
    - Baseline
    - Advanced

    Keep the same output columns as listed in README.md:
    - Agent tokens only
    - Prompt tokens processed
    - Cross-session recall
    - Response quality
    - Memory growth (bytes)
    - Compactions
    """

    root = Path(__file__).resolve().parents[2]
    suites = (
        ("Standard", root / "lab/raw-data/conversations.json"),
        ("Long-Context Stress", root / "lab/raw-data/advanced_long_context.json"),
    )
    for suite_name, path in suites:
        conversations = load_conversations(path)
        with tempfile.TemporaryDirectory(prefix="memory-benchmark-") as directory:
            temporary_root = Path(directory)
            with patch.dict(os.environ, {"LAB_STATE_DIR": str(temporary_root / "config")}):
                base_config = load_config(temporary_root)
            base_config = replace(base_config, base_dir=root, data_dir=root / "lab/raw-data")
            rows = []
            for agent_name, agent_class in (("Baseline", BaselineAgent), ("Advanced", AdvancedAgent)):
                config = replace(base_config, state_dir=temporary_root / agent_name.lower())
                agent = agent_class(config, force_offline=True)
                rows.append(run_agent_benchmark(agent_name, agent, conversations, config))
        turns = sum(len(item["turns"]) for item in conversations)
        recalls = sum(len(item["recall_questions"]) for item in conversations)
        conversation_label = "conversation" if len(conversations) == 1 else "conversations"
        print(f"## {suite_name} — {len(conversations)} {conversation_label}, {turns} turns, {recalls} recall questions")
        print(format_rows(rows))
        print()


if __name__ == "__main__":
    main()
