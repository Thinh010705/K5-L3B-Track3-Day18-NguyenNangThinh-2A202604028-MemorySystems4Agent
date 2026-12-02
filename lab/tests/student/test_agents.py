from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore, estimate_tokens, extract_profile_updates


def make_config(tmp_path: Path):
    """Use a fresh state directory and a small compact threshold per test."""

    return replace(
        load_config(tmp_path), state_dir=tmp_path / "student-state",
        compact_threshold_tokens=80, compact_keep_messages=2,
    )


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    """An edit changes one occurrence and does not alter another user's file."""

    store = UserProfileStore(tmp_path / "profiles")
    assert store.read_text("user_a") == ""
    path = store.write_text("user_a", "Huế và Huế")
    store.write_text("user_b", "Nha Trang")
    assert path.name == "User.md" and path.is_relative_to(store.root_dir)
    assert store.edit_text("user_a", "Huế", "Đà Lạt") is True
    assert store.read_text("user_a") == "Đà Lạt và Huế"
    assert store.edit_text("user_a", "không có", "x") is False
    assert store.read_text("user_b") == "Nha Trang"
    assert store.file_size("user_a") == len("Đà Lạt và Huế".encode("utf-8"))
    with pytest.raises(ValueError):
        store.path_for("../../outside")


def test_compact_trigger(tmp_path: Path) -> None:
    """Compaction retains the earliest stable fact and the two newest messages."""

    manager = CompactMemoryManager(threshold_tokens=80, keep_messages=2)
    old = ["Mình tên là Ngọc An."] + ["Bối cảnh kỹ thuật rất dài. " * 20 for _ in range(3)]
    recent = ["Tin mới thứ nhất", "Tin mới thứ hai"]
    for message in old + recent:
        manager.append("long", "user", message)
    context = manager.context("long")
    assert context["messages"] == [{"role": "user", "content": text} for text in recent]
    assert "Ngọc An" in context["summary"]
    assert estimate_tokens(context["summary"]) < sum(estimate_tokens(text) for text in old)
    assert context["compactions"] == manager.compaction_count("long") > 0
    assert manager.context("other")["messages"] == []


def test_cross_session_recall(tmp_path: Path) -> None:
    """A restart keeps corrected facts; a new baseline thread stays empty."""

    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)
    introduction = "Mình tên là Quỳnh Mai. Mình đang sống ở Huế."
    baseline.reply("person", "old", introduction)
    assert "Quỳnh Mai" in baseline.reply("person", "old", "Mình tên gì?")["response"]
    advanced.reply("person", "old", introduction)
    advanced.reply("person", "old", "Mình không còn ở Huế, giờ mình chuyển sang sống ở Đà Lạt.")
    advanced.reply("person", "old", "Nha Trang chỉ là nơi đi họp, mình không sống ở đó.")
    assert "Quỳnh Mai" not in baseline.reply("person", "fresh", "Mình tên gì?")["response"]

    restarted = AdvancedAgent(config, force_offline=True)
    answer = restarted.reply("person", "fresh", "Tên mình và nơi mình đang sống là gì?")["response"]
    assert "Quỳnh Mai" in answer and "Đà Lạt" in answer
    assert "Huế" not in answer and "Nha Trang" not in answer
    assert "Huế" not in restarted.profile_store.read_text("person")


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    """With identical long inputs, compact memory processes less prompt text."""

    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)
    for index in range(24):
        message = ("Một đoạn bối cảnh dài về hệ thống phần mềm. " * 12) + str(index)
        baseline.reply("reader", "long", message)
        advanced.reply("reader", "long", message)
    assert advanced.compaction_count("long") > 0
    assert 0 < advanced.prompt_token_usage("long") < baseline.prompt_token_usage("long")
    assert baseline.token_usage("long") > 0 and advanced.token_usage("long") > 0


def test_alternative_name_and_move_phrasing_survives_restart(tmp_path: Path) -> None:
    """A move is a location correction; a trip is not."""

    assert extract_profile_updates("Tôi tên là Minh Khoa.")["name"] == "Minh Khoa"
    assert extract_profile_updates("Mình vừa chuyển từ Huế đến Đà Lạt.")["location"] == "Đà Lạt"
    assert "location" not in extract_profile_updates("Mình đến Nha Trang du lịch.")

    config = make_config(tmp_path)
    agent = AdvancedAgent(config, force_offline=True)
    agent.reply("person", "old", "Tôi tên là Minh Khoa. Tôi đang sống ở Huế.")
    agent.reply("person", "old", "Mình vừa chuyển từ Huế đến Đà Lạt.")
    agent.reply("person", "old", "Mình đến Nha Trang du lịch.")
    restarted = AdvancedAgent(config, force_offline=True)
    answer = restarted.reply("person", "fresh", "Tên mình và nơi mình đang sống là gì?")["response"]
    assert "Minh Khoa" in answer and "Đà Lạt" in answer
    assert "Huế" not in answer and "Nha Trang" not in answer
