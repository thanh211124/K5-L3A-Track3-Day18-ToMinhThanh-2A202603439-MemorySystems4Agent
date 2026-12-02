from __future__ import annotations

import json
import tempfile
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from agent_advanced import AdvancedAgent
from agent_baseline import BaselineAgent
from config import load_config
from memory_store import estimate_tokens


@dataclass
class BenchmarkRow:
    agent_name: str
    agent_tokens_only: int
    prompt_tokens_processed: int
    recall_score: float
    response_quality: float
    memory_growth_bytes: int
    compactions: int


COLUMNS = (
    "Agent",
    "Agent tokens only",
    "Prompt tokens processed",
    "Cross-session recall",
    "Response quality",
    "Memory growth (bytes)",
    "Compactions",
)

# Câu trả lời "ngắn gọn" theo heuristic quality (token ước lượng).
CONCISE_TOKEN_LIMIT = 80
_UNKNOWN_MARKERS = ("chưa có thông tin", "không biết", "không nhớ")


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text or "").casefold()


def load_conversations(path: Path) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, list):
        raise ValueError(f"{path} must contain a list of conversations")
    return data


def _hit_ratio(answer: str, expected: list[str]) -> float:
    if not expected:
        return 0.0
    normalized = _norm(answer)
    return sum(1 for item in expected if _norm(item) in normalized) / len(expected)


def recall_points(answer: str, expected: list[str]) -> float:
    """1 nếu có đủ mọi chuỗi kỳ vọng, 0.5 nếu có một phần, 0 nếu không có (hoặc expected rỗng)."""

    ratio = _hit_ratio(answer, expected)
    if ratio == 1.0:
        return 1.0
    return 0.5 if ratio > 0 else 0.0


def heuristic_quality(answer: str, expected: list[str]) -> float:
    """Quality 0–5 (heuristic offline, không phải đánh giá ngữ nghĩa của model thật).

    quality = 3 × tỉ lệ chuỗi kỳ vọng xuất hiện
            + 1 nếu câu trả lời gọn (0 < token ≤ 80, khớp preference "ngắn gọn")
            + 1 nếu không có phần "chưa có thông tin / không biết"
    Câu trả lời rỗng = 0.
    """

    if not (answer or "").strip():
        return 0.0
    score = 3.0 * _hit_ratio(answer, expected)
    if 0 < estimate_tokens(answer) <= CONCISE_TOKEN_LIMIT:
        score += 1.0
    if not any(marker in _norm(answer) for marker in _UNKNOWN_MARKERS):
        score += 1.0
    return round(max(0.0, min(5.0, score)), 2)


def run_agent_benchmark(agent_name: str, agent, conversations: list[dict[str, Any]], config) -> BenchmarkRow:
    """Chạy một agent qua toàn bộ conversation theo giao thức thống nhất.

    - Turns của mỗi conversation vào một training thread riêng.
    - Ngay sau conversation, mỗi câu recall dùng một thread mới chưa có message.
    - Token/prompt/compact cộng trên mọi thread (training + recall).
    - Memory growth = tổng kích thước hồ sơ của các user trong suite (sau − trước).
    - `expected_contains` chỉ dùng cho hàm chấm, không đưa vào agent.
    """

    users = sorted({str(conv["user_id"]) for conv in conversations})
    size_before = sum(agent.memory_file_size(user) for user in users)
    threads: list[str] = []
    recall_scores: list[float] = []
    quality_scores: list[float] = []

    for conv_index, conv in enumerate(conversations):
        user_id = str(conv["user_id"])
        conv_id = str(conv.get("id", conv_index))
        train_thread = f"{agent_name}:{conv_index:03d}:{conv_id}:train"
        threads.append(train_thread)
        for turn in conv.get("turns", []):
            agent.reply(user_id, train_thread, turn)

        for q_index, item in enumerate(conv.get("recall_questions", [])):
            recall_thread = f"{agent_name}:{conv_index:03d}:{conv_id}:recall:{q_index:02d}"
            threads.append(recall_thread)
            result = agent.reply(user_id, recall_thread, item["question"])
            answer = result.get("response", "") if isinstance(result, dict) else ""
            expected = list(item.get("expected_contains", []))
            recall_scores.append(recall_points(answer, expected))
            quality_scores.append(heuristic_quality(answer, expected))

    size_after = sum(agent.memory_file_size(user) for user in users)
    return BenchmarkRow(
        agent_name=agent_name,
        agent_tokens_only=sum(agent.token_usage(t) for t in threads),
        prompt_tokens_processed=sum(agent.prompt_token_usage(t) for t in threads),
        recall_score=round(sum(recall_scores) / len(recall_scores), 3) if recall_scores else 0.0,
        response_quality=round(sum(quality_scores) / len(quality_scores), 2) if quality_scores else 0.0,
        memory_growth_bytes=size_after - size_before,
        compactions=sum(agent.compaction_count(t) for t in threads),
    )


def format_rows(rows: list[BenchmarkRow]) -> str:
    """Bảng markdown với đủ 6 chỉ số."""

    lines = [
        "| " + " | ".join(COLUMNS) + " |",
        "|---|" + "---:|" * (len(COLUMNS) - 1),
    ]
    for row in rows:
        lines.append(
            f"| {row.agent_name} | {row.agent_tokens_only} | {row.prompt_tokens_processed} | "
            f"{row.recall_score:.3f} | {row.response_quality:.2f} | {row.memory_growth_bytes} | {row.compactions} |"
        )
    return "\n".join(lines)


def _dataset_stats(conversations: list[dict[str, Any]]) -> str:
    turns = sum(len(c.get("turns", [])) for c in conversations)
    recalls = sum(len(c.get("recall_questions", [])) for c in conversations)
    return f"{len(conversations)} conversation(s), {turns} turns, {recalls} recall questions"


def run_suite(title: str, conversations: list[dict[str, Any]], base_config) -> list[BenchmarkRow]:
    """Mỗi suite và mỗi agent dùng một thư mục state tạm mới, tự dọn khi xong."""

    rows: list[BenchmarkRow] = []
    with tempfile.TemporaryDirectory(prefix=f"day18-{title.lower()}-") as tmp:
        for name, cls in (("Baseline", BaselineAgent), ("Advanced", AdvancedAgent)):
            state_dir = Path(tmp) / name.lower()
            state_dir.mkdir(parents=True, exist_ok=True)
            config = replace(base_config, state_dir=state_dir)
            agent = cls(config, force_offline=True)
            rows.append(run_agent_benchmark(name, agent, conversations, config))
    return rows


# ---------------------------------------------------------------------------
# Bonus B1 — so sánh trước/sau confidence threshold
# ---------------------------------------------------------------------------

# Kịch bản ngoài dataset (không dùng câu chữ của raw-data).
HEDGE_SCENARIO = {
    "user_id": "ablation_hedge",
    "turns": [
        "Mình tên là Hoàng Yến. Mình sống ở Cần Thơ và làm data engineer.",
        "Có lẽ tháng sau mình sẽ chuyển sang sống ở Đà Lạt.",
        "Hình như sang năm mình sẽ làm product manager.",
    ],
    "question": "Hiện tại mình ở đâu và làm nghề gì?",
    "expected": ["Cần Thơ", "data engineer"],
    "forbidden": ["Đà Lạt", "product manager"],
}
FIRM_SCENARIO = {
    "user_id": "ablation_firm",
    "turns": [
        "Mình tên là Hoàng Yến. Mình sống ở Cần Thơ và làm data engineer.",
        "Mình đã chuyển sang sống ở Đà Lạt rồi.",
        "Mình ở Đà Lạt.",
    ],
    "question": "Hiện tại mình ở đâu và làm nghề gì?",
    "expected": ["Đà Lạt", "data engineer"],
    "forbidden": ["Cần Thơ"],
}
ABLATION_THRESHOLDS = (0.0, 0.7, 0.95)


def _run_scenario(scenario: dict[str, Any], config) -> tuple[float, bool, str]:
    agent = AdvancedAgent(config, force_offline=True)
    for index, turn in enumerate(scenario["turns"]):
        agent.reply(scenario["user_id"], f"learn-{index}", turn)
    answer = agent.reply(scenario["user_id"], "recall", scenario["question"])["response"]
    wrong = any(_norm(item) in _norm(answer) for item in scenario["forbidden"])
    return recall_points(answer, scenario["expected"]), wrong, answer.replace("\n", " ")


def confidence_ablation(base_config, root: Path) -> str:
    """Chạy cùng input với nhiều ngưỡng confidence, mỗi lần một state tạm mới."""

    standard = load_conversations(root / "lab/raw-data/conversations.json")
    stress = load_conversations(root / "lab/raw-data/advanced_long_context.json")
    lines = [
        "## Bonus B1 — confidence threshold ablation (Advanced, offline)",
        "",
        "| Threshold | Hedge: recall | Hedge: giá trị sai | Firm: recall | Firm: giá trị cũ | Standard recall | Stress recall | Standard memory (bytes) |",
        "|---:|---:|---|---:|---|---:|---:|---:|",
    ]
    answers: list[str] = []
    for threshold in ABLATION_THRESHOLDS:
        with tempfile.TemporaryDirectory(prefix="day18-b1-") as tmp:
            cfg = lambda name: replace(base_config, state_dir=Path(tmp) / name, confidence_threshold=threshold)  # noqa: E731
            hedge_recall, hedge_wrong, hedge_answer = _run_scenario(HEDGE_SCENARIO, cfg("hedge"))
            firm_recall, firm_wrong, firm_answer = _run_scenario(FIRM_SCENARIO, cfg("firm"))
            std = run_agent_benchmark("Advanced", AdvancedAgent(cfg("std"), force_offline=True), standard, cfg("std"))
            st = run_agent_benchmark("Advanced", AdvancedAgent(cfg("stress"), force_offline=True), stress, cfg("stress"))
        lines.append(
            f"| {threshold:.2f} | {hedge_recall:.1f} | {'có' if hedge_wrong else 'không'} | {firm_recall:.1f} | "
            f"{'có' if firm_wrong else 'không'} | {std.recall_score:.3f} | {st.recall_score:.3f} | {std.memory_growth_bytes} |"
        )
        answers.append(f"- threshold {threshold:.2f} — hedge: `{hedge_answer}` · firm: `{firm_answer}`")
    lines += ["", "Câu trả lời recall:", *answers]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Bonus B2 — so sánh memory decay tắt / mặc định / gắt
# ---------------------------------------------------------------------------

DECAY_FILLER = "Hôm nay mình review pull request và viết tài liệu cho team."
DECAY_REFRESH = "Mình vẫn thích Python."


def _decay_policies():
    from memory_store import DecayPolicy

    return (("off", None), ("default", DecayPolicy()), ("aggressive ×0.25", DecayPolicy().scaled(0.25)))


def _run_decay_scenario(config, policy) -> dict[str, Any]:
    """Kịch bản ngoài dataset: fact nói 1 lần rồi im lặng 100 lượt; Python được nhắc lại mỗi 10 lượt."""

    agent = AdvancedAgent(config, force_offline=True)
    agent.decay_policy = policy
    user = "ablation_decay"
    agent.reply(user, "t-0", "Mình tên là Hoàng Yến. Mình sống ở Cần Thơ.")
    agent.reply(user, "t-1", "Mình thích Rust.")
    for index in range(100):
        agent.reply(user, f"t-{index + 2}", DECAY_REFRESH if index % 10 == 9 else DECAY_FILLER)
    interests = _norm(agent.reply(user, "q-1", "Mối quan tâm kỹ thuật của mình là gì?")["response"])
    identity = _norm(agent.reply(user, "q-2", "Mình tên gì và sống ở đâu?")["response"])
    return {
        "rust": "rust" in interests,
        "python": "python" in interests,
        "name": "hoàng yến" in identity,
        "location": "cần thơ" in identity,
        "profile": agent.memory_file_size(user),
        "meta": agent.profile_store.meta_size(user),
    }


def decay_ablation(base_config, root: Path) -> str:
    standard = load_conversations(root / "lab/raw-data/conversations.json")
    stress = load_conversations(root / "lab/raw-data/advanced_long_context.json")
    yes = lambda flag: "còn" if flag else "quên"  # noqa: E731
    lines = [
        "## Bonus B2 — memory decay ablation (Advanced, offline, clock = số lượt user)",
        "",
        "Kịch bản: lượt 1 tên + nơi ở (nói 1 lần), lượt 2 'thích Rust' (1 lần), 100 lượt không liên quan, "
        "'thích Python' nhắc lại mỗi 10 lượt.",
        "",
        "| Policy | Rust (cũ, 1 lần) | Python (nhắc lại) | Tên (ghim) | Nơi ở (đúng, im lặng) | User.md (bytes) | meta (bytes) | Standard recall | Stress recall | Standard prompt | Standard User.md (bytes) |",
        "|---|---|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, policy in _decay_policies():
        with tempfile.TemporaryDirectory(prefix="day18-b2-") as tmp:
            cfg = lambda name: replace(base_config, state_dir=Path(tmp) / name)  # noqa: E731
            scenario = _run_decay_scenario(cfg("scenario"), policy)
            rows = []
            for name, data in (("std", standard), ("stress", stress)):
                agent = AdvancedAgent(cfg(name), force_offline=True)
                agent.decay_policy = policy
                rows.append(run_agent_benchmark("Advanced", agent, data, cfg(name)))
        std, st = rows
        lines.append(
            f"| {label} | {yes(scenario['rust'])} | {yes(scenario['python'])} | {yes(scenario['name'])} | "
            f"{yes(scenario['location'])} | {scenario['profile']} | {scenario['meta']} | {std.recall_score:.3f} | "
            f"{st.recall_score:.3f} | {std.prompt_tokens_processed} | {std.memory_growth_bytes} |"
        )
    return "\n".join(lines)


def main() -> None:
    import sys

    root = Path(__file__).resolve().parents[2]
    config = load_config(root)
    if "--confidence-ablation" in sys.argv[1:]:
        print(confidence_ablation(config, root))
        return
    if "--decay-ablation" in sys.argv[1:]:
        print(decay_ablation(config, root))
        return
    suites = (
        ("Standard", root / "lab/raw-data/conversations.json"),
        ("Stress", root / "lab/raw-data/advanced_long_context.json"),
    )
    print("Day18 Track3 — Memory benchmark (offline, deterministic)")
    print(
        f"compact_threshold_tokens={config.compact_threshold_tokens}, "
        f"compact_keep_messages={config.compact_keep_messages}, estimator=ceil(len(text.strip())/4)"
    )
    for title, path in suites:
        conversations = load_conversations(path)
        rows = run_suite(title, conversations, config)
        print()
        print(f"## {title} benchmark — {path.name} ({_dataset_stats(conversations)})")
        print()
        print(format_rows(rows))


if __name__ == "__main__":
    main()
