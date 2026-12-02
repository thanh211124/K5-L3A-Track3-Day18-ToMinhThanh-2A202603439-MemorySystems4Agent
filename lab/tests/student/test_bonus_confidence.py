"""Bonus B1 — confidence threshold có tác dụng: case tin cậy thấp/cao, so trước/sau."""
from __future__ import annotations

import unicodedata
from dataclasses import replace
from pathlib import Path

from agent_advanced import AdvancedAgent
from config import load_config
from memory_store import extract_profile_candidates, extract_profile_updates, split_by_confidence


def norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def make_config(tmp_path: Path, threshold: float):
    return replace(load_config(tmp_path), state_dir=tmp_path / f"state-{threshold}", confidence_threshold=threshold)


LEARN = "Mình tên là Hoàng Yến. Mình sống ở Cần Thơ và làm data engineer."
HEDGED = ["Có lẽ tháng sau mình sẽ chuyển sang sống ở Đà Lạt.", "Hình như sang năm mình sẽ làm product manager."]
QUESTION = "Hiện tại mình ở đâu và làm nghề gì?"


def run(tmp_path: Path, threshold: float, turns: list[str]) -> tuple[str, AdvancedAgent]:
    agent = AdvancedAgent(make_config(tmp_path, threshold), force_offline=True)
    for i, turn in enumerate([LEARN, *turns]):
        agent.reply("yen", f"learn-{i}", turn)
    return norm(agent.reply("yen", "recall", QUESTION)["response"]), agent


def test_confidence_scores_low_for_hedged_and_high_for_firm_statements() -> None:
    firm = extract_profile_candidates("Mình sống ở Cần Thơ và làm data engineer.")
    hedged = extract_profile_candidates("Có lẽ tháng sau mình sẽ chuyển sang sống ở Đà Lạt.")
    assert firm["location"][1] >= 0.7 and firm["profession"][1] >= 0.7
    assert hedged["location"][0] == "Đà Lạt" and hedged["location"][1] < 0.7
    accepted, rejected = split_by_confidence(hedged, 0.7)
    assert "location" not in accepted and "location" in rejected
    # Hàm theo hợp đồng vẫn trả mọi ứng viên; agent mới là nơi lọc theo ngưỡng.
    assert extract_profile_updates("Có lẽ mình sẽ chuyển sang sống ở Đà Lạt.") == {"location": "Đà Lạt"}


def test_hedged_fact_does_not_override_firm_fact_in_same_message() -> None:
    candidates = extract_profile_candidates("Mình sống ở Cần Thơ. Có lẽ sau này mình sẽ chuyển sang sống ở Đà Lạt.")
    assert candidates["location"][0] == "Cần Thơ"


def test_threshold_before_after_on_hedged_statements(tmp_path: Path) -> None:
    # Trước (threshold 0): lời phỏng đoán ghi đè fact thật → trả lời sai.
    before, before_agent = run(tmp_path, 0.0, HEDGED)
    assert "đà lạt" in before and "product manager" in before
    # Sau (threshold mặc định 0.7): fact thật được giữ, giá trị phỏng đoán không xuất hiện.
    after, after_agent = run(tmp_path, 0.7, HEDGED)
    assert "cần thơ" in after and "data engineer" in after
    assert "đà lạt" not in after and "product manager" not in after
    profile = norm(after_agent.profile_store.read_text("yen"))
    assert "đà lạt" not in profile and "product manager" not in profile
    assert after_agent.memory_file_size("yen") < before_agent.memory_file_size("yen") + 50


def test_threshold_still_accepts_firm_correction(tmp_path: Path) -> None:
    answer, agent = run(tmp_path, 0.7, ["Mình đã chuyển sang sống ở Đà Lạt rồi."])
    assert "đà lạt" in answer and "cần thơ" not in answer
    result = agent.reply("yen", "learn-x", "Có lẽ mình sẽ chuyển sang sống ở Huế.")
    assert "location" in result["rejected_low_confidence"]
    assert "chưa lưu" in norm(result["response"])


def test_overly_strict_threshold_loses_true_facts(tmp_path: Path) -> None:
    # Rủi ro: ngưỡng quá cao bỏ cả fact đúng → recall giảm.
    answer, agent = run(tmp_path, 0.95, [])
    assert "cần thơ" not in answer and "data engineer" not in answer
    assert "location" not in agent.profile_store.facts("yen")
