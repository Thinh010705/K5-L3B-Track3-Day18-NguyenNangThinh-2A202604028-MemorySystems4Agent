"""Optional offline evidence for confidence filtering and turn-based memory decay."""

from dataclasses import replace
from types import SimpleNamespace

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config


def test_confidence_threshold_changes_which_fact_is_persisted(tmp_path):
    tentative = "Có lẽ mình đang sống ở Huế."
    strict_config = replace(
        load_config(tmp_path), state_dir=tmp_path / "strict", confidence_threshold=0.7
    )
    strict = AdvancedAgent(strict_config, force_offline=True)
    strict.reply("person", "one", tentative)
    assert strict.profile_store.read_text("person") == ""

    strict.reply("person", "one", "Mình đang sống ở Huế.")
    assert "Huế" in strict.profile_store.read_text("person")

    permissive_config = replace(strict_config, state_dir=tmp_path / "permissive", confidence_threshold=0.3)
    permissive = AdvancedAgent(permissive_config, force_offline=True)
    permissive.reply("person", "one", tentative)
    assert "Huế" in permissive.profile_store.read_text("person")


def test_memory_decay_expires_idle_fact_across_restart(tmp_path, monkeypatch):
    monkeypatch.setenv("MEMORY_DECAY_TURNS", "2")
    config = replace(load_config(tmp_path), state_dir=tmp_path / "decay")
    first = AdvancedAgent(config, force_offline=True)
    first.reply("person", "old", "Mình tên là Quỳnh Mai.")
    first.reply("person", "old", "Hôm nay đọc tài liệu kỹ thuật.")
    assert "Quỳnh Mai" in first.profile_store.read_text("person")

    restarted = AdvancedAgent(config, force_offline=True)
    restarted.reply("person", "old", "Ngày mai xem lại ghi chú.")
    assert "Quỳnh Mai" not in restarted.profile_store.read_text("person")
    answer = restarted.reply("person", "fresh", "Mình tên gì?")["response"]
    assert "Quỳnh Mai" not in answer

    monkeypatch.delenv("MEMORY_DECAY_TURNS")
    control_config = replace(config, state_dir=tmp_path / "no-decay")
    control = AdvancedAgent(control_config, force_offline=True)
    control.reply("person", "old", "Mình tên là Quỳnh Mai.")
    control.reply("person", "old", "Hôm nay đọc tài liệu kỹ thuật.")
    control.reply("person", "old", "Ngày mai xem lại ghi chú.")
    assert "Quỳnh Mai" in control.profile_store.read_text("person")


def test_reasserting_fact_refreshes_decay_clock(tmp_path, monkeypatch):
    monkeypatch.setenv("MEMORY_DECAY_TURNS", "2")
    config = replace(load_config(tmp_path), state_dir=tmp_path / "refresh")
    agent = AdvancedAgent(config, force_offline=True)
    agent.reply("person", "one", "Mình tên là Quỳnh Mai.")
    agent.reply("person", "one", "Đọc tài liệu hôm nay.")
    agent.reply("person", "one", "Mình tên là Quỳnh Mai.")
    agent.reply("person", "one", "Đọc tài liệu ngày mai.")
    assert "Quỳnh Mai" in agent.profile_store.read_text("person")
    agent.reply("person", "one", "Xem lại ghi chú.")
    assert "Quỳnh Mai" not in agent.profile_store.read_text("person")


def test_live_route_sends_thread_history_and_profile_to_model(tmp_path):
    class FakeModel:
        def __init__(self):
            self.calls = []

        def invoke(self, messages):
            self.calls.append(messages)
            return SimpleNamespace(content="Đã trả lời qua model.")

    config = replace(load_config(tmp_path), state_dir=tmp_path / "live-fake")
    baseline = BaselineAgent(config, force_offline=False)
    baseline.langchain_agent = FakeModel()
    baseline.reply("person", "one", "Lượt đầu")
    baseline.reply("person", "one", "Lượt hai")
    assert len(baseline.langchain_agent.calls) == 2
    assert any("Lượt đầu" in text for _, text in baseline.langchain_agent.calls[-1])

    advanced = AdvancedAgent(config, force_offline=False)
    advanced.langchain_agent = FakeModel()
    advanced.reply("person", "learn", "Mình tên là Quỳnh Mai.")
    answer = advanced.reply("person", "fresh", "Mình tên gì?")["response"]
    assert answer == "Đã trả lời qua model."
    assert any("Quỳnh Mai" in text for _, text in advanced.langchain_agent.calls[-1])
    assert advanced.prompt_token_usage("fresh") > 0

    offline = AdvancedAgent(config, force_offline=True)
    offline.langchain_agent = FakeModel()
    assert "Quỳnh Mai" in offline.reply("person", "offline", "Mình tên gì?")["response"]
    assert not offline.langchain_agent.calls
