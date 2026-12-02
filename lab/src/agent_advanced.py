from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Callable

from config import LabConfig, load_config
from memory_store import (
    CompactMemoryManager,
    DecayPolicy,
    UserProfileStore,
    record_and_decay,
    build_offline_answer,
    estimate_tokens,
    extract_profile_candidates,
    parse_profile_facts,
    split_by_confidence,
)
from model_provider import build_chat_model


def _truthy(value: str | None) -> bool:
    return (value or "").strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class AgentContext:
    user_id: str
    memory_path: str


class AdvancedAgent:
    """Agent B: ba lớp memory.

    1. within-session: recent messages của thread (trong `CompactMemoryManager`)
    2. persistent: `User.md` riêng từng user (`UserProfileStore`), đọc lại được sau khi tạo instance mới
    3. compact: phần lịch sử cũ của thread dài được nén thành summary
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.profile_store = UserProfileStore(self.config.state_dir / "profiles")
        self.compact_memory = CompactMemoryManager(
            threshold_tokens=self.config.compact_threshold_tokens,
            keep_messages=self.config.compact_keep_messages,
            min_confidence=self.config.confidence_threshold,
        )
        self.thread_tokens: dict[str, int] = {}
        self.thread_prompt_tokens: dict[str, int] = {}
        # thread_id -> các khoá nội bộ (user, thread) để hai user trùng tên thread không dùng chung lịch sử.
        self._thread_keys: dict[str, set[str]] = {}
        self._last_learned: list[str] | None = None
        self._last_skipped: list[str] | None = None

        # Bonus B2: memory decay, mặc định TẮT để kết quả core không đổi; bật bằng MEMORY_DECAY=1
        # hoặc gán `agent.decay_policy = DecayPolicy(...)`. `decay_clock` (tuỳ chọn) trả về thời gian
        # hiện tại theo đơn vị bất kỳ (vd. ngày); None → đếm theo số lượt user.
        self.decay_policy: DecayPolicy | None = DecayPolicy() if _truthy(os.getenv("MEMORY_DECAY")) else None
        self.decay_clock: Callable[[], float] | None = None

        # Live mode là bonus, không triển khai trong bài này: luôn dùng đường offline xác định.
        self.langchain_agent = None

    @staticmethod
    def _key(user_id: str, thread_id: str) -> str:
        return f"{user_id}\x1f{thread_id}"

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        if self.langchain_agent is not None:  # pragma: no cover - live mode không bật
            raise NotImplementedError("Live mode is not implemented for this submission.")
        return self._reply_offline(user_id, thread_id, message)

    def token_usage(self, thread_id: str) -> int:
        return self.thread_tokens.get(thread_id, 0)

    def prompt_token_usage(self, thread_id: str) -> int:
        return self.thread_prompt_tokens.get(thread_id, 0)

    def memory_file_size(self, user_id: str) -> int:
        return self.profile_store.file_size(user_id)

    def compaction_count(self, thread_id: str) -> int:
        return sum(self.compact_memory.compaction_count(k) for k in self._thread_keys.get(thread_id, ()))

    def context(self, user_id: str, thread_id: str) -> dict[str, object]:
        """Xem context compact của một (user, thread) — tiện cho test/debug."""

        return self.compact_memory.context(self._key(user_id, thread_id))

    def _reply_offline(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        key = self._key(user_id, thread_id)
        self._thread_keys.setdefault(thread_id, set()).add(key)

        # 1-2. Trích fact kèm confidence; chỉ fact >= confidence_threshold được ghi vào User.md
        #      (bonus B1). Correction chắc chắn thay fact cũ; lời rào đón/dự định bị bỏ.
        candidates = extract_profile_candidates(message)
        updates, rejected = split_by_confidence(candidates, self.config.confidence_threshold)
        self.profile_store.upsert_facts(user_id, updates)
        self._last_learned, self._last_skipped = list(updates), list(rejected)

        # 2b. Bonus B2: ghi nhận lần khẳng định + gỡ fact đã yếu (chỉ khi bật decay).
        forgotten: list[dict] = []
        if self.decay_policy is not None:
            now = self.decay_clock() if self.decay_clock is not None else None
            forgotten = record_and_decay(self.profile_store, user_id, updates, self.decay_policy, now)

        # 3. Append user message vào compact memory (có thể kích hoạt compact).
        self.compact_memory.append(key, "user", message)

        # 4. Đo prompt: User.md + summary + recent (message hiện tại nằm trong recent, đếm 1 lần).
        prompt_tokens = self._estimate_prompt_context_tokens(user_id, thread_id)

        # 5. Sinh response từ hồ sơ bền vững.
        response = self._offline_response(user_id, thread_id, message)

        # 6. Append assistant và cộng counter.
        self.compact_memory.append(key, "assistant", response)
        turn_tokens = estimate_tokens(message) + estimate_tokens(response)
        self.thread_tokens[thread_id] = self.thread_tokens.get(thread_id, 0) + turn_tokens
        self.thread_prompt_tokens[thread_id] = self.thread_prompt_tokens.get(thread_id, 0) + prompt_tokens
        return {
            "response": response,
            "mode": "offline",
            "prompt_tokens": prompt_tokens,
            "turn_tokens": turn_tokens,
            "profile_updates": updates,
            "rejected_low_confidence": rejected,
            "forgotten": forgotten,
        }

    def _estimate_prompt_context_tokens(self, user_id: str, thread_id: str) -> int:
        ctx = self.compact_memory.context(self._key(user_id, thread_id))
        profile = self.profile_store.read_text(user_id)
        return (
            estimate_tokens(profile)
            + estimate_tokens(str(ctx["summary"]))
            + sum(estimate_tokens(m["content"]) for m in ctx["messages"])  # type: ignore[union-attr]
        )

    def _offline_response(self, user_id: str, thread_id: str, message: str) -> str:
        facts = parse_profile_facts(self.profile_store.read_text(user_id))
        return build_offline_answer(
            facts,
            message,
            learned=self._last_learned,
            skipped=self._last_skipped,
        )

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — không triển khai trong bài này."""

        raise NotImplementedError
