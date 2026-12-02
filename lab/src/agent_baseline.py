from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import LabConfig, load_config
from memory_store import (
    LIST_FIELDS,
    build_offline_answer,
    estimate_tokens,
    extract_profile_candidates,
    merge_list_values,
    split_by_confidence,
)
from model_provider import build_chat_model


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """Agent A: chỉ có within-session memory.

    - Mỗi `thread_id` có lịch sử riêng; thread mới bắt đầu trống dù cùng user.
    - Không có `User.md`, không compact: mỗi lượt xử lý lại toàn bộ lịch sử của thread.
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}

        # Live mode là bonus, không triển khai trong bài này: luôn dùng đường offline xác định.
        self.langchain_agent = None

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """Trả về dict có `response` (str) cùng số token của lượt."""

        if self.langchain_agent is not None:  # pragma: no cover - live mode không bật
            raise NotImplementedError("Live mode is not implemented for this submission.")
        return self._reply_offline(thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.token_usage if session else 0

    def prompt_token_usage(self, thread_id: str) -> int:
        session = self.sessions.get(thread_id)
        return session.prompt_tokens_processed if session else 0

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _session_facts(self, messages: list[dict[str, str]]) -> dict[str, str]:
        """Fact chỉ lấy từ lịch sử của chính thread này (within-session memory).

        Dùng cùng confidence threshold với Advanced để so sánh công bằng.
        """

        facts: dict[str, str] = {}
        for msg in messages:
            if msg["role"] != "user":
                continue
            accepted, _ = split_by_confidence(extract_profile_candidates(msg["content"]), self.config.confidence_threshold)
            for key, value in accepted.items():
                facts[key] = merge_list_values(key, facts[key], value) if key in LIST_FIELDS and key in facts else value
        return facts

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})

        # Prompt = toàn bộ lịch sử thread, gồm message hiện tại đúng một lần.
        prompt_tokens = sum(estimate_tokens(m["content"]) for m in session.messages)
        response = build_offline_answer(self._session_facts(session.messages), message)
        session.messages.append({"role": "assistant", "content": response})

        turn_tokens = estimate_tokens(message) + estimate_tokens(response)
        session.token_usage += turn_tokens
        session.prompt_tokens_processed += prompt_tokens
        return {"response": response, "mode": "offline", "prompt_tokens": prompt_tokens, "turn_tokens": turn_tokens}

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — không triển khai trong bài này."""

        raise NotImplementedError
