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


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    config = load_config(root)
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
