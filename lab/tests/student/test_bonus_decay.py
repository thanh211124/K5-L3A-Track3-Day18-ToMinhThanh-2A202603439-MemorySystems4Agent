"""Bonus B2 — memory decay có kiểm soát: thời gian/tần suất xác định, tác động recall, nguy cơ quên fact đúng."""
from __future__ import annotations

import unicodedata
from dataclasses import replace
from pathlib import Path

import pytest

from agent_advanced import AdvancedAgent
from config import load_config
from memory_store import DecayPolicy, UserProfileStore, record_and_decay

FILLER = "Hôm nay mình review pull request và viết tài liệu."


def norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def make_agent(tmp_path: Path, policy: DecayPolicy | None) -> AdvancedAgent:
    agent = AdvancedAgent(replace(load_config(tmp_path), state_dir=tmp_path / "state"), force_offline=True)
    agent.decay_policy = policy
    return agent


def ask(agent: AdvancedAgent, user: str, question: str, thread: str = "q") -> str:
    return norm(agent.reply(user, thread, question)["response"])


def test_strength_formula_is_deterministic_and_frequency_aware() -> None:
    policy = DecayPolicy(half_life={"interests": 10})
    assert policy.strength("interests", 0, 1) == 1.0
    assert policy.strength("interests", 10, 1) == pytest.approx(0.5)
    assert policy.strength("interests", 20, 1) == pytest.approx(0.25)
    # nhắc 2 lần → horizon gấp đôi → cùng tuổi nhưng mạnh hơn; boost bị chặn ở max_boost
    assert policy.strength("interests", 20, 2) == pytest.approx(0.5)
    assert policy.strength("interests", 80, 99) == policy.strength("interests", 80, 4)
    # field ghim hoặc không có half-life không bao giờ yếu đi
    assert policy.strength("name", 10_000, 1) == 1.0
    assert policy.strength("unknown", 10_000, 1) == 1.0


def test_frequency_once_mentioned_item_forgotten_reconfirmed_item_kept(tmp_path: Path) -> None:
    agent = make_agent(tmp_path, DecayPolicy(half_life={"interests": 5}))
    agent.reply("yen", "t0", "Mình thích Rust.")
    agent.reply("yen", "t1", "Mình thích Python.")
    for i in range(12):  # Python được khẳng định lại sau mỗi 4 lượt, Rust thì không
        agent.reply("yen", f"f{i}", "Mình vẫn thích Python." if i % 4 == 3 else FILLER)
    profile = agent.profile_store.facts("yen")
    assert "Python" in profile["interests"] and "Rust" not in profile["interests"]
    meta = agent.profile_store.read_meta("yen")
    assert any(item["key"] == "interests" and item["value"] == "Rust" for item in meta["forgotten"])
    answer = ask(agent, "yen", "Mối quan tâm kỹ thuật của mình là gì?")
    assert "python" in answer and "rust" not in answer


def test_time_based_decay_with_injected_clock_and_reconfirmation(tmp_path: Path) -> None:
    # Đồng hồ tuỳ chỉnh theo "ngày": half-life nơi ở 30 ngày → quên sau 60 ngày không nhắc.
    agent = make_agent(tmp_path, DecayPolicy(half_life={"location": 30}))
    day = {"now": 0.0}
    agent.decay_clock = lambda: day["now"]
    agent.reply("yen", "d0", "Mình tên là Hoàng Yến. Mình sống ở Cần Thơ.")

    day["now"] = 59
    assert "cần thơ" in ask(agent, "yen", "Mình sống ở đâu?", "d59")

    # Khẳng định lại ở ngày 59 → count = 2, horizon 60 ngày → ngày 150 (tuổi 91) vẫn còn
    agent.reply("yen", "d59b", "Mình vẫn sống ở Cần Thơ.")
    day["now"] = 150
    assert "cần thơ" in ask(agent, "yen", "Mình sống ở đâu?", "d150")

    # Im lặng quá lâu (tuổi 121 > 2 × 60) → fact ĐÚNG cũng bị quên: đây là rủi ro của decay.
    day["now"] = 181
    answer = ask(agent, "yen", "Mình tên gì và sống ở đâu?", "d181")
    assert "cần thơ" not in answer and "chưa có thông tin" in answer
    assert "hoàng yến" in answer  # tên được ghim
    assert "location" not in agent.profile_store.facts("yen")


def test_correction_resets_count_of_single_value_fact(tmp_path: Path) -> None:
    store = UserProfileStore(tmp_path / "profiles")
    policy = DecayPolicy(half_life={"location": 10})
    for t in (1, 2, 3):
        store.upsert_facts("u", {"location": "Huế"})
        record_and_decay(store, "u", {"location": "Huế"}, policy, now=t)
    assert store.read_meta("u")["facts"]["location"]["Huế"]["count"] == 3
    store.upsert_facts("u", {"location": "Đà Lạt"})
    record_and_decay(store, "u", {"location": "Đà Lạt"}, policy, now=4)
    entries = store.read_meta("u")["facts"]["location"]
    assert entries == {"Đà Lạt": {"last": 4.0, "count": 1}}


def test_decay_is_off_by_default_and_changes_nothing(tmp_path: Path) -> None:
    agent = AdvancedAgent(replace(load_config(tmp_path), state_dir=tmp_path / "state"), force_offline=True)
    assert agent.decay_policy is None
    agent.reply("yen", "t0", "Mình thích Rust.")
    for i in range(200):
        agent.reply("yen", f"f{i}", FILLER)
    assert "Rust" in agent.profile_store.facts("yen")["interests"]
    assert not agent.profile_store.meta_path("yen").exists()
