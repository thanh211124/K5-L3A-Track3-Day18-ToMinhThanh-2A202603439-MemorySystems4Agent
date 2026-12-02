from __future__ import annotations

import unicodedata
from dataclasses import replace
from pathlib import Path

import pytest

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import CompactMemoryManager, UserProfileStore, estimate_tokens, extract_profile_updates


def norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold()


def make_config(tmp_path: Path):
    """Config cô lập: state trong tmp_path, ngưỡng compact nhỏ để compact xảy ra nhanh."""

    config = load_config(tmp_path)
    return replace(
        config,
        state_dir=tmp_path / "state",
        compact_threshold_tokens=80,
        compact_keep_messages=2,
        live_mode=False,
    )


def ask(agent, user: str, thread: str, message: str) -> str:
    result = agent.reply(user, thread, message)
    assert isinstance(result, dict) and isinstance(result["response"], str)
    return norm(result["response"])


# ---------------------------------------------------------------------------
# Bốn test cốt lõi (CP5)
# ---------------------------------------------------------------------------


def test_user_markdown_read_write_edit(tmp_path: Path) -> None:
    store = UserProfileStore(tmp_path / "profiles")
    assert store.read_text("hoang_yen") == ""
    assert store.file_size("hoang_yen") == 0

    path = store.write_text("hoang_yen", "# User Profile\n\n- location: Cần Thơ\n")
    assert path.name == "User.md" and path.exists()
    assert path.resolve().is_relative_to((tmp_path / "profiles").resolve())

    # edit thay đúng một lần, không thấy chuỗi thì False và không đổi file
    assert store.edit_text("hoang_yen", "Cần Thơ", "Vũng Tàu") is True
    assert store.read_text("hoang_yen") == "# User Profile\n\n- location: Vũng Tàu\n"
    assert store.edit_text("hoang_yen", "Cần Thơ", "Huế") is False
    assert store.file_size("hoang_yen") == len(store.read_text("hoang_yen").encode("utf-8"))

    # upsert có cấu trúc: correction thay giá trị cũ, không nhân đôi dòng
    store.upsert_facts("hoang_yen", {"location": "Đà Lạt", "name": "Hoàng Yến"})
    facts = store.facts("hoang_yen")
    assert facts["location"] == "Đà Lạt" and facts["name"] == "Hoàng Yến"
    assert store.read_text("hoang_yen").count("location") == 1

    # ID chỉ khác hoa/thường hoặc chứa ký tự nguy hiểm không dùng chung / thoát thư mục
    assert store.path_for("Hoang_Yen") != store.path_for("hoang_yen")
    for bad in ("../escape", "..\\escape", "/etc/passwd", "C:/x"):
        assert store.path_for(bad).resolve().is_relative_to(store.root_dir.resolve())


def test_compact_trigger(tmp_path: Path) -> None:
    manager = CompactMemoryManager(threshold_tokens=80, keep_messages=2)
    manager.append("t", "user", "Mình tên là Hoàng Yến. Mình sống ở Cần Thơ.")
    assert manager.compaction_count("t") == 0  # dưới ngưỡng thì chưa compact

    filler = ["Log hệ thống dài về pipeline dữ liệu và kiểm thử. " * 8 + str(i) for i in range(6)]
    for text in filler:
        manager.append("t", "user", text)

    ctx = manager.context("t")
    assert manager.compaction_count("t") >= 2
    assert ctx["compactions"] == manager.compaction_count("t")
    # recent giữ nguyên văn, đúng số lượng
    assert ctx["messages"] == [{"role": "user", "content": t} for t in filler[-2:]]
    # summary kế thừa fact từ message đầu tiên dù đã compact nhiều lần
    summary = norm(ctx["summary"])
    assert "hoàng yến" in summary and "cần thơ" in summary
    # summary ngắn hơn phần lịch sử đã thay thế
    replaced = "Mình tên là Hoàng Yến. Mình sống ở Cần Thơ." + "".join(filler[:-2])
    assert estimate_tokens(ctx["summary"]) < estimate_tokens(replaced)
    # thread khác không dùng chung state
    assert manager.compaction_count("other") == 0 and manager.context("other")["messages"] == []


def test_cross_session_recall(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    advanced = AdvancedAgent(config, force_offline=True)
    baseline = BaselineAgent(config, force_offline=True)
    learn = "Mình tên là Hoàng Yến. Mình sống ở Cần Thơ và làm data engineer."
    advanced.reply("yen", "a-learn", learn)
    baseline.reply("yen", "b-learn", learn)

    # Baseline nhớ trong thread nhưng quên ở thread mới
    assert "hoàng yến" in ask(baseline, "yen", "b-learn", "Mình tên gì?")
    assert "hoàng yến" not in ask(baseline, "yen", "b-fresh", "Mình tên gì?")

    # Advanced: instance mới + thread mới vẫn nhớ từ User.md
    restarted = AdvancedAgent(config, force_offline=True)
    answer = ask(restarted, "yen", "a-fresh", "Mình tên gì, sống ở đâu và làm nghề gì?")
    assert "hoàng yến" in answer and "cần thơ" in answer and "data engineer" in answer

    # Correction + nhiễu + câu hỏi chứa giá trị cũ (ngoài dataset)
    restarted.reply("yen", "a-learn2", "Mình không còn ở Cần Thơ nữa, giờ mình chuyển về sống ở Vũng Tàu.")
    restarted.reply("yen", "a-learn2", "Đà Lạt chỉ là nơi đi công tác tuần này thôi.")
    restarted.reply("yen", "a-learn2", "Mình có còn ở Cần Thơ không?")
    answer = ask(AdvancedAgent(config, force_offline=True), "yen", "a-fresh2", "Hiện tại mình ở đâu?")
    assert "vũng tàu" in answer
    assert "cần thơ" not in answer and "đà lạt" not in answer


def test_compact_reduces_prompt_load_on_long_thread(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    baseline = BaselineAgent(config, force_offline=True)
    advanced = AdvancedAgent(config, force_offline=True)
    first = "Mình tên là Hoàng Yến."
    baseline.reply("yen", "long", first)
    advanced.reply("yen", "long", first)
    for i in range(30):
        text = "Ghi chú về sự cố production và cách khắc phục từng bước. " * 6 + str(i)
        baseline.reply("yen", "long", text)
        advanced.reply("yen", "long", text)

    assert advanced.compaction_count("long") > 0 and baseline.compaction_count("long") == 0
    assert 0 < advanced.prompt_token_usage("long") < baseline.prompt_token_usage("long") / 2
    # Nén không làm mất fact: vẫn trả lời đúng trong chính thread dài
    assert "hoàng yến" in ask(advanced, "yen", "long", "Mình tên gì?")
    # Agent tokens (user + assistant) không tính lịch sử lặp lại nên hai agent gần bằng nhau
    assert abs(advanced.token_usage("long") - baseline.token_usage("long")) < baseline.token_usage("long") * 0.2


# ---------------------------------------------------------------------------
# Ca bổ sung ngoài dataset
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "message",
    [
        "Mình có làm product manager không?",
        "Nếu sau này mình nhắc Hà Nội thì đừng coi đó là nơi ở nhé.",
        "Hôm qua mình đùa là sẽ chuyển sang làm designer.",
        "Team mình có 3 data engineer.",
    ],
)
def test_extraction_ignores_questions_jokes_and_third_parties(message: str) -> None:
    updates = extract_profile_updates(message)
    assert "location" not in updates and "profession" not in updates


def test_users_do_not_share_profile_or_thread(tmp_path: Path) -> None:
    config = make_config(tmp_path)
    agent = AdvancedAgent(config, force_offline=True)
    agent.reply("u1", "same-thread", "Mình tên là Quốc Bảo. Mình ở Hải Phòng.")
    agent.reply("u2", "same-thread", "Mình tên là Thu Hà. Mình ở Quy Nhơn.")
    answer = ask(agent, "u1", "fresh-u1", "Mình tên gì và ở đâu?")
    assert "quốc bảo" in answer and "hải phòng" in answer
    assert "thu hà" not in answer and "quy nhơn" not in answer
    # cùng tên thread nhưng lịch sử tách theo user
    ctx_u1 = agent.context("u1", "same-thread")["messages"]
    assert all("Thu Hà" not in m["content"] for m in ctx_u1)
    assert agent.profile_store.path_for("u1") != agent.profile_store.path_for("u2")
