from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

from vi_text import find_known_locations, normalize_text, split_sentences

# Schema gợi ý (CHO SẴN): các field mà câu hỏi recall trong `lab/raw-data/` cần tới.
# Không bắt buộc lưu đúng dạng key-value này (lưu câu khẳng định nguyên văn rồi truy xuất
# theo từ khoá cũng được); tách fact thành field có cấu trúc là hướng bonus "Entity extraction".
PROFILE_FIELDS = {
    "name": "Tên",
    "location": "Nơi ở hiện tại",
    "profession": "Nghề nghiệp hiện tại",
    "response_style": "Style trả lời mong muốn",
    "interests": "Mối quan tâm kỹ thuật",
    "favorite_drink": "Đồ uống yêu thích",
    "favorite_food": "Món ăn yêu thích",
    "pet": "Thú cưng",
}

# Field dạng danh sách: giá trị mới được gộp (không ghi đè) với giá trị cũ.
LIST_FIELDS = {"interests", "response_style"}
MAX_LIST_ITEMS = 8


# ---------------------------------------------------------------------------
# Token estimator (dùng chung cho mọi agent và benchmark)
# ---------------------------------------------------------------------------


def estimate_tokens(text: str) -> int:
    """Ước lượng token ~ 4 ký tự / token, làm tròn lên.

    Chuỗi rỗng hoặc chỉ có khoảng trắng → 0; chuỗi có nội dung → số nguyên dương.
    Đây là ước lượng xác định, không phải tokenizer của một model cụ thể.
    """

    stripped = (text or "").strip()
    if not stripped:
        return 0
    return max(1, math.ceil(len(stripped) / 4))


# ---------------------------------------------------------------------------
# Persistent profile: một User.md cho mỗi user
# ---------------------------------------------------------------------------

_SAFE_ID = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_FACT_LINE = re.compile(r"^- (?P<key>[a-z_]+)(?: \([^)]*\))?: (?P<value>.*)$")
PROFILE_HEADER = "# User Profile\n\n"


def _safe_user_dir(user_id: str) -> str:
    """Chuẩn hoá user id thành tên thư mục an toàn.

    ID "sạch" (chữ thường, số, `_`, `-`) giữ nguyên. ID khác được slugify và gắn thêm hash
    của ID gốc, nên hai ID khác nhau (kể cả chỉ khác hoa/thường) không bao giờ dùng chung file
    và ký tự như `..`, `/`, `\\`, `:` không thể thoát khỏi thư mục profile.
    """

    if not isinstance(user_id, str) or not user_id.strip():
        raise ValueError("user_id must be a non-empty string")
    if _SAFE_ID.match(user_id):
        return user_id
    slug = re.sub(r"[^a-z0-9_-]+", "_", user_id.lower()).strip("_-")[:40] or "user"
    digest = hashlib.sha256(user_id.encode("utf-8")).hexdigest()[:12]
    return f"{slug}-{digest}"


def parse_profile_facts(text: str) -> dict[str, str]:
    """Đọc các dòng `- key (Nhãn): value` trong User.md thành dict."""

    facts: dict[str, str] = {}
    for line in (text or "").splitlines():
        match = _FACT_LINE.match(line.strip())
        if match:
            facts[match.group("key")] = match.group("value").strip()
    return facts


def format_fact_line(key: str, value: str) -> str:
    label = PROFILE_FIELDS.get(key)
    return f"- {key} ({label}): {value}" if label else f"- {key}: {value}"


def _split_list(value: str) -> list[str]:
    return [item.strip() for item in (value or "").split(",") if item.strip()]


def merge_list_values(key: str, old: str, new: str) -> str:
    """Gộp field dạng danh sách, bỏ trùng (không phân biệt hoa/thường), giữ thứ tự xuất hiện.

    Với `response_style`, một chỉ định `N bullet` mới thay chỉ định bullet cũ.
    """

    items = _split_list(old)
    for item in _split_list(new):
        if key == "response_style" and "bullet" in item.casefold():
            has_old = any("bullet" in x.casefold() for x in items)
            if not any(ch.isdigit() for ch in item) and has_old:
                continue  # "bullet" chung chung không xoá chỉ định "3 bullet" cụ thể hơn
            items = [x for x in items if "bullet" not in x.casefold()]
        if item.casefold() not in {x.casefold() for x in items}:
            items.append(item)
    return ", ".join(items[-MAX_LIST_ITEMS:])


@dataclass
class UserProfileStore:
    """Persistent storage for `User.md` (một file riêng cho mỗi user dưới `root_dir`)."""

    root_dir: Path

    def __post_init__(self) -> None:
        self.root_dir = Path(self.root_dir)

    def path_for(self, user_id: str) -> Path:
        root = self.root_dir.resolve()
        path = (root / _safe_user_dir(user_id) / "User.md").resolve()
        if not path.is_relative_to(root):  # phòng thủ thêm một lớp
            raise ValueError(f"Unsafe user id: {user_id!r}")
        return path

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        if not path.exists():
            return ""
        return path.read_text(encoding="utf-8")

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        # newline="" để số byte trên đĩa giống nhau trên Windows/Linux.
        path.write_text(content, encoding="utf-8", newline="")
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        if not search_text:
            return False
        current = self.read_text(user_id)
        if search_text not in current:
            return False
        self.write_text(user_id, current.replace(search_text, replacement, 1))
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        return path.stat().st_size if path.exists() else 0

    # -- helper có cấu trúc -------------------------------------------------

    def facts(self, user_id: str) -> dict[str, str]:
        return parse_profile_facts(self.read_text(user_id))

    def upsert_facts(self, user_id: str, updates: dict[str, str]) -> bool:
        """Ghi/cập nhật fact vào User.md. Fact đơn trị bị thay (correction), field danh sách được gộp.

        Trả về True nếu file thay đổi. Không tạo file khi không có fact nào.
        """

        updates = {k: v.strip() for k, v in (updates or {}).items() if v and v.strip()}
        if not updates:
            return False
        text = self.read_text(user_id)
        existing = parse_profile_facts(text)
        if not text:
            text = PROFILE_HEADER
            self.write_text(user_id, text)
        changed = False
        for key, value in updates.items():
            if key in existing:
                new_value = merge_list_values(key, existing[key], value) if key in LIST_FIELDS else value
                if new_value == existing[key]:
                    continue
                old_line = self._find_line(self.read_text(user_id), key)
                if old_line is not None and self.edit_text(user_id, old_line, format_fact_line(key, new_value)):
                    changed = True
            else:
                current = self.read_text(user_id)
                sep = "" if current.endswith("\n") or not current else "\n"
                self.write_text(user_id, current + sep + format_fact_line(key, value) + "\n")
                changed = True
        return changed

    @staticmethod
    def _find_line(text: str, key: str) -> str | None:
        for line in text.splitlines():
            match = _FACT_LINE.match(line.strip())
            if match and match.group("key") == key:
                return line
        return None

    def set_fact(self, user_id: str, key: str, value: str) -> bool:
        """Đặt đúng giá trị (không gộp) cho một field đã có; dùng khi decay bỏ bớt mục danh sách."""

        line = self._find_line(self.read_text(user_id), key)
        return line is not None and self.edit_text(user_id, line, format_fact_line(key, value))

    def remove_fact(self, user_id: str, key: str) -> bool:
        text = self.read_text(user_id)
        line = self._find_line(text, key)
        if line is None:
            return False
        return self.edit_text(user_id, line + "\n", "") or self.edit_text(user_id, line, "")

    # -- metadata cho memory decay (bonus B2), file riêng cạnh User.md ------

    def meta_path(self, user_id: str) -> Path:
        return self.path_for(user_id).parent / "memory_meta.json"

    def read_meta(self, user_id: str) -> dict:
        path = self.meta_path(user_id)
        if not path.exists():
            return {"clock": 0, "facts": {}, "forgotten": []}
        return json.loads(path.read_text(encoding="utf-8"))

    def write_meta(self, user_id: str, meta: dict) -> None:
        path = self.meta_path(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(meta, ensure_ascii=False, sort_keys=True, indent=1), encoding="utf-8", newline="")

    def meta_size(self, user_id: str) -> int:
        path = self.meta_path(user_id)
        return path.stat().st_size if path.exists() else 0


# ---------------------------------------------------------------------------
# Fact extraction (heuristic, tiếng Việt)
# ---------------------------------------------------------------------------

_QUESTION_MARKERS = (
    "là gì", "tên gì", "nghề gì", "làm gì", "con gì", "ở đâu", "như thế nào", "thế nào",
    "có biết", "phải không", "đúng không", "hay không", "được không",
)
_CLAUSE_SPLIT = re.compile(r"[,;:]|\b(?:nhưng|chứ|dù|mặc dù|tuy nhiên)\b", re.IGNORECASE)
_NEGATION = ("không còn", "không phải", "không sống", "không làm", "không ở", "đừng", "trước đó",
             "lúc đầu", "trước đây", "từng", "hồi trước", "thông tin cũ")
_NOISE = ("đùa", "đi họp", "ra họp", "bay ra", "công tác", "du lịch", "đi chơi", "giả sử", "hay là",
          "chỉ là nơi", "ví dụ cũ")
_LOC_POSITIVE = re.compile(
    r"(?:\bở|\btại|\bsang|chuyển (?:về|đến|tới)|dọn (?:về|đến|tới)|nơi ở(?: hiện tại)?(?: của mình)?(?: là)?)\s*$",
    re.IGNORECASE,
)
_LOC_NEGATIVE_PREFIX = re.compile(r"\btừ\s*$", re.IGNORECASE)
_JOB_HEADS = r"engineer|developer|manager|scientist|designer|analyst|researcher|architect|consultant|tester|lead|intern"
_JOB_EN = re.compile(rf"\b((?:[A-Za-z][\w+/.-]*\s+){{0,3}}(?:{_JOB_HEADS}))\b")
_JOB_VI = ("giáo viên", "giảng viên", "bác sĩ", "y tá", "kỹ sư phần mềm", "kỹ sư", "sinh viên",
           "kế toán", "luật sư", "nhà thiết kế", "lập trình viên", "nhà nghiên cứu")
_JOB_STOPWORDS = {"sang", "la", "lam", "cho", "con", "va", "nay", "the", "a", "an", "as", "to", "at", "in"}
_JOB_VERB = re.compile(r"(?:\blàm|\blà|\bsang|\bnghề(?: nghiệp)?)(?:\s+(?:một|vị trí|công việc))?\s*$", re.IGNORECASE)
_SELF = re.compile(r"\b(?:mình|tôi|em|nghề)\b", re.IGNORECASE)

KNOWN_DRINKS = ("cà phê sữa đá", "cà phê đen", "bạc xỉu", "trà sữa", "trà đá", "trà xanh", "trà đào",
                "nước cam", "nước dừa", "sinh tố", "matcha latte", "latte", "cappuccino", "cà phê")
TECH_TERMS = ("AI ứng dụng", "AI agent", "async Python", "Python", "JavaScript", "TypeScript", "Rust",
              "Golang", "Java", "SQL", "MLOps", "DevOps", "LLM", "RAG", "evaluation", "machine learning",
              "deep learning", "NLP", "computer vision", "data engineering", "Kubernetes", "Docker",
              "cloud", "React", "AI")
_STYLE_TRIGGERS = ("trả lời", "giải thích", "style", "trình bày")
_STYLE_PATTERNS = (
    (re.compile(r"\bngắn gọn\b|\bngắn\b|\bgọn\b", re.IGNORECASE), "ngắn gọn"),
    (re.compile(r"\brõ ý\b", re.IGNORECASE), "rõ ý"),
    (re.compile(r"\bcó cấu trúc\b", re.IGNORECASE), "có cấu trúc"),
    (re.compile(r"ví dụ thực chiến", re.IGNORECASE), "có ví dụ thực chiến"),
    (re.compile(r"ví dụ thực tế", re.IGNORECASE), "có ví dụ thực tế"),
    (re.compile(r"trade-off", re.IGNORECASE), "nhấn trade-off"),
)


def is_question(sentence: str) -> bool:
    text = normalize_text(sentence).casefold()
    if not text:
        return False
    if text.endswith("?"):
        return True
    return any(marker in text for marker in _QUESTION_MARKERS)


def _clauses(sentence: str) -> list[str]:
    return [c.strip() for c in _CLAUSE_SPLIT.split(sentence) if c and c.strip()]


def _has_any(text: str, words: tuple[str, ...]) -> bool:
    low = text.casefold()
    return any(w in low for w in words)


def _clause_excluded(clause: str) -> bool:
    return _has_any(clause, _NEGATION) or _has_any(clause, _NOISE) or clause.casefold().startswith("nếu")


def _extract_location(sentence: str) -> str | None:
    found = None
    for clause in _clauses(sentence):
        if _clause_excluded(clause):
            continue
        clause_norm = normalize_text(clause)
        for name, start in find_known_locations(clause_norm):
            prefix = clause_norm[:start]
            if _LOC_NEGATIVE_PREFIX.search(prefix):
                continue
            if _LOC_POSITIVE.search(prefix):
                found = name  # vị trí khẳng định sau cùng thắng
    return found


def _extract_profession(sentence: str) -> str | None:
    if not _SELF.search(sentence):
        return None
    found = None
    for clause in _clauses(sentence):
        if _clause_excluded(clause):
            continue
        for match in _JOB_EN.finditer(clause):
            words = match.group(1).split()
            while len(words) > 1 and (not words[0].isascii() or words[0].casefold() in _JOB_STOPWORDS):
                words.pop(0)
            title = " ".join(words)
            prefix = clause[: match.start(1) + match.group(1).find(words[0])]
            if _JOB_VERB.search(prefix):
                found = title
        low = clause.casefold()
        for title in _JOB_VI:
            idx = low.find(title)
            if idx >= 0 and _JOB_VERB.search(clause[:idx]):
                found = clause[idx: idx + len(title)]
                break
    return found


def _extract_name(sentence: str) -> str | None:
    match = re.search(r"(?:\b(?:mình|tôi|em)\s+tên(?:\s+là)?|\btên(?:\s+của)?\s+(?:mình|tôi|em)\s+là)\s+(.+)",
                      sentence, re.IGNORECASE)
    if not match:
        return None
    words: list[str] = []
    for raw in match.group(1).split():
        word = raw.strip(",.;:!?\"'()")
        if not word or not word[0].isupper():
            break
        words.append(word)
        if raw[-1] in ",.;:!?" or len(words) == 4:
            break
    return " ".join(words) or None


def _extract_drink(sentence: str) -> str | None:
    explicit = re.search(r"(?:đồ|thức|nước) uống yêu thích(?: của mình)?(?: vẫn)? là\s+([^,.;!?]+)", sentence, re.IGNORECASE)
    if explicit:
        return explicit.group(1).strip()
    low = sentence.casefold()
    if not re.search(r"\b(?:uống|thích|mê|ghiền)\b", low) or _has_any(low, ("không thích", "không uống", "bỏ uống")):
        return None
    for drink in KNOWN_DRINKS:  # danh sách sắp theo độ dài giảm dần ở các mục cùng gốc
        if drink in low:
            if drink == "cà phê" and not re.search(r"\b(?:uống|thích)\s+cà phê\b", low):
                return None  # "pha cà phê" chỉ là hành động, không phải sở thích
            return drink
    return None


def _extract_food(sentence: str) -> str | None:
    match = re.search(r"món(?: ăn)? (?:yêu thích|ruột|khoái)(?: của mình)?(?: vẫn)? là\s+([^,.;!?]+)", sentence, re.IGNORECASE)
    return match.group(1).strip() if match else None


def _extract_pet(sentence: str) -> str | None:
    match = re.search(r"\bnuôi\s+(?:một|1|hai|2)?\s*(?:bé|con|chú|em|cô)?\s*([^\s,.;!?]+(?:\s+tên(?:\s+là)?\s+[^\s,.;!?]+)?)",
                      sentence, re.IGNORECASE)
    return match.group(1).strip() if match else None


def _extract_interests(sentence: str) -> str | None:
    low = sentence.casefold()
    if not re.search(r"\b(?:thích|quan tâm|đang học|học thêm|mê)\b", low) or "không thích" in low:
        return None
    found: list[str] = []
    remaining = sentence
    for term in TECH_TERMS:  # cụm dài trước, "AI" cuối cùng
        pattern = re.compile(rf"(?<!\w){re.escape(term)}(?!\w)", re.IGNORECASE)
        if pattern.search(remaining):
            found.append(term)
            remaining = pattern.sub(" ", remaining)
    return ", ".join(found) or None


def _extract_style(sentence: str) -> str | None:
    low = sentence.casefold()
    if not _has_any(low, _STYLE_TRIGGERS) or "không trả lời" in low:
        return None
    attrs: list[str] = []
    bullet = re.search(r"(\d+)\s*bullet", low)
    for pattern, label in _STYLE_PATTERNS:
        if pattern.search(sentence) and label not in attrs:
            attrs.append(label)
    if bullet:
        attrs.insert(1 if attrs else 0, f"{bullet.group(1)} bullet")
    elif "bullet" in low or "gạch đầu dòng" in low:
        attrs.append("bullet")
    return ", ".join(attrs) or None


_EXTRACTORS = (
    ("name", _extract_name),
    ("location", _extract_location),
    ("profession", _extract_profession),
    ("favorite_drink", _extract_drink),
    ("favorite_food", _extract_food),
    ("pet", _extract_pet),
    ("interests", _extract_interests),
    ("response_style", _extract_style),
)


# ---------------------------------------------------------------------------
# Bonus B1 — confidence score cho từng fact
# ---------------------------------------------------------------------------

# Độ tin cậy gốc theo field: mẫu câu càng tường minh/ít mơ hồ thì càng cao.
_BASE_CONFIDENCE = {
    "name": 0.95,
    "location": 0.8,
    "profession": 0.85,
    "favorite_drink": 0.75,
    "favorite_food": 0.9,
    "pet": 0.9,
    "interests": 0.8,
    "response_style": 0.85,
}
# Lời nói rào đón / dự định / phỏng đoán: fact chưa chắc đúng ở hiện tại.
_HEDGE = re.compile(
    r"\b(?:có lẽ|có khi|hình như|chắc là|chắc sẽ|không chắc|biết đâu|dự định|định chuyển|định làm|"
    r"định sống|đang tính|đang cân nhắc|nghĩ là|sẽ|sắp|tương lai|năm sau|tháng sau|tuần sau)\b",
    re.IGNORECASE,
)
HEDGE_FACTOR = 0.5
_STRONG_LOCATION = re.compile(r"\b(?:sống|đang ở|hiện ở|chuyển|dọn|nơi ở|vẫn ở)\b", re.IGNORECASE)


def _confidence(key: str, sentence: str) -> float:
    score = _BASE_CONFIDENCE.get(key, 0.8)
    low = sentence.casefold()
    if key == "location" and _STRONG_LOCATION.search(sentence):
        score = 0.9
    elif key == "favorite_drink" and "yêu thích" in low:
        score = 0.95
    elif key == "profession" and re.search(r"\bnghề\b", low):
        score = 0.9
    # Style trả lời là yêu cầu cách làm ("khi có thể"), không phải fact về thế giới → không phạt.
    if key != "response_style" and _HEDGE.search(sentence):
        score *= HEDGE_FACTOR
    return round(score, 3)


def extract_profile_candidates(message: str) -> dict[str, tuple[str, float]]:
    """Như `extract_profile_updates` nhưng kèm confidence (0–1) cho từng field.

    Với field đơn trị, ứng viên sau cùng trong message thắng (correction trong cùng message).
    Field danh sách được gộp, confidence = min của các phần đã gộp.
    """

    candidates: dict[str, tuple[str, float]] = {}
    for sentence in split_sentences(message or ""):
        if is_question(sentence):
            continue
        for key, extractor in _EXTRACTORS:
            value = extractor(sentence)
            if not value:
                continue
            conf = _confidence(key, sentence)
            if key in LIST_FIELDS and key in candidates:
                old_value, old_conf = candidates[key]
                candidates[key] = (merge_list_values(key, old_value, value), min(old_conf, conf))
            elif key in candidates and conf < candidates[key][1] * 0.75:
                continue  # câu rào đón sau không đè fact khẳng định trước đó trong cùng message
            else:
                candidates[key] = (value, conf)
    return candidates


def split_by_confidence(
    candidates: dict[str, tuple[str, float]], threshold: float
) -> tuple[dict[str, str], dict[str, tuple[str, float]]]:
    """Tách ứng viên thành (được ghi: conf >= threshold, bị bỏ: conf < threshold)."""

    accepted = {k: v for k, (v, c) in candidates.items() if c >= threshold}
    rejected = {k: (v, c) for k, (v, c) in candidates.items() if c < threshold}
    return accepted, rejected


def extract_profile_updates(message: str) -> dict[str, str]:
    """Chuyển lời user thành fact ổn định theo `PROFILE_FIELDS`.

    - Bỏ câu hỏi (dấu `?` hoặc cụm hỏi như "là gì", "ở đâu").
    - Tách mệnh đề theo dấu phẩy / "nhưng" / "chứ"; mệnh đề phủ định ("không còn", "đừng",
      "lúc đầu") hoặc nhiễu ("đùa", "đi họp", "công tác") không được ghi nơi ở / nghề.
    - Trong một message, giá trị khẳng định sau cùng thắng → xử lý correction trong cùng câu.
    - Field danh sách (interests, response_style) gộp các giá trị trong message.

    Trả về mọi ứng viên, không lọc confidence; agent lọc bằng `split_by_confidence`.
    """

    return {key: value for key, (value, _conf) in extract_profile_candidates(message).items()}


# ---------------------------------------------------------------------------
# Compact memory
# ---------------------------------------------------------------------------

SNIPPET_CHARS = 90


def _snippet(message: dict[str, str]) -> str:
    content = normalize_text(message.get("content", ""))
    if len(content) > SNIPPET_CHARS:
        content = content[: SNIPPET_CHARS - 1].rstrip() + "…"
    return f"{message.get('role', 'user')}: {content}"


def _facts_from_messages(messages: list[dict[str, str]], min_confidence: float = 0.0) -> dict[str, str]:
    facts: dict[str, str] = {}
    for message in messages:
        if message.get("role") != "user":
            continue
        accepted, _ = split_by_confidence(extract_profile_candidates(message.get("content", "")), min_confidence)
        for key, value in accepted.items():
            facts[key] = merge_list_values(key, facts[key], value) if key in LIST_FIELDS and key in facts else value
    return facts


def _render_summary(facts: dict[str, str], notes: list[str]) -> str:
    lines: list[str] = []
    if facts:
        lines.append("Facts: " + "; ".join(f"{k}={v}" for k, v in facts.items()))
    if notes:
        lines.append("Notes:")
        lines.extend(f"- {note}" for note in notes)
    return "\n".join(lines)


def _parse_summary(summary: str) -> tuple[dict[str, str], list[str]]:
    facts: dict[str, str] = {}
    notes: list[str] = []
    for line in (summary or "").splitlines():
        if line.startswith("Facts: "):
            for pair in line[len("Facts: "):].split("; "):
                if "=" in pair:
                    key, value = pair.split("=", 1)
                    facts[key.strip()] = value.strip()
        elif line.startswith("- "):
            notes.append(line[2:])
    return facts, notes


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6, min_confidence: float = 0.0) -> str:
    """Tóm tắt heuristic: fact ổn định trích từ lời user + vài ghi chú ngắn (đã cắt) của message cũ.

    Độ dài bị chặn (tối đa `max_items` ghi chú × ~90 ký tự + dòng fact), nên summary không phình
    theo độ dài lịch sử như khi nối nguyên văn. Fact dưới `min_confidence` không vào dòng Facts.
    """

    notes = [_snippet(m) for m in messages if m.get("content", "").strip()][-max_items:]
    return _render_summary(_facts_from_messages(messages, min_confidence), notes)


def merge_summary(previous: str, messages: list[dict[str, str]], max_items: int = 6, min_confidence: float = 0.0) -> str:
    """Kế thừa summary cũ: fact cũ được giữ (fact mới cùng key thay thế), ghi chú giữ phần mới nhất."""

    old_facts, old_notes = _parse_summary(previous)
    new_facts, new_notes = _parse_summary(summarize_messages(messages, max_items, min_confidence))
    facts = dict(old_facts)
    for key, value in new_facts.items():
        facts[key] = merge_list_values(key, facts[key], value) if key in LIST_FIELDS and key in facts else value
    return _render_summary(facts, (old_notes + new_notes)[-max_items:])


@dataclass
class CompactMemoryManager:
    """Compact memory cho thread dài: giữ nguyên `keep_messages` message gần nhất, nén phần cũ vào summary."""

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)
    summary_items: int = 6
    min_confidence: float = 0.0  # bonus B1: ngưỡng cho fact đưa vào summary

    def _thread(self, thread_id: str) -> dict[str, object]:
        if thread_id not in self.state:
            self.state[thread_id] = {"messages": [], "summary": "", "compactions": 0}
        return self.state[thread_id]

    def context_tokens(self, thread_id: str) -> int:
        ctx = self.state.get(thread_id)
        if not ctx:
            return 0
        return estimate_tokens(str(ctx["summary"])) + sum(
            estimate_tokens(m["content"]) for m in ctx["messages"]  # type: ignore[index]
        )

    def append(self, thread_id: str, role: str, content: str) -> None:
        thread = self._thread(thread_id)
        messages: list[dict[str, str]] = thread["messages"]  # type: ignore[assignment]
        messages.append({"role": role, "content": content})
        keep = max(0, int(self.keep_messages))
        # Ngưỡng là điều kiện kích hoạt; chỉ compact khi thật sự có message cũ để nén.
        if self.context_tokens(thread_id) > self.threshold_tokens and len(messages) > keep:
            cut = len(messages) - keep
            old, recent = messages[:cut], messages[cut:]
            thread["summary"] = merge_summary(str(thread["summary"]), old, self.summary_items, self.min_confidence)
            thread["messages"] = recent
            thread["compactions"] = int(thread["compactions"]) + 1  # type: ignore[arg-type]

    def context(self, thread_id: str) -> dict[str, object]:
        ctx = self.state.get(thread_id)
        if not ctx:
            return {"messages": [], "summary": "", "compactions": 0}
        return {
            "messages": [dict(m) for m in ctx["messages"]],  # type: ignore[union-attr]
            "summary": str(ctx["summary"]),
            "compactions": int(ctx["compactions"]),  # type: ignore[arg-type]
        }

    def compaction_count(self, thread_id: str) -> int:
        ctx = self.state.get(thread_id)
        return int(ctx["compactions"]) if ctx else 0  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Offline responder dùng chung cho hai agent (chỉ khác nguồn fact)
# ---------------------------------------------------------------------------

_ASK_FIELDS = (
    ("name", ("tên", "là ai")),
    ("profession", ("nghề", "làm gì", "công việc")),
    ("location", ("ở đâu", "nơi ở", "nơi mình", "sống", "còn ở", "đang ở", "thành phố")),
    ("interests", ("quan tâm", "sở thích kỹ thuật")),
    ("favorite_drink", ("đồ uống", "uống gì", "thức uống")),
    ("favorite_food", ("món ăn", "ăn gì", "món")),
    ("pet", ("nuôi", "thú cưng")),
    ("response_style", ("style", "kiểu trả lời", "cách trả lời", "trả lời như thế nào", "thích trả lời")),
)
_RECALL_CUES = ("nhắc lại", "nhớ lại", "tóm tắt", "là ai", "cho mình biết")


def is_recall_request(message: str) -> bool:
    low = normalize_text(message).casefold()
    return is_question(message) or any(cue in low for cue in _RECALL_CUES)


def requested_fields(message: str) -> list[str]:
    low = normalize_text(message).casefold()
    fields = [key for key, cues in _ASK_FIELDS if any(cue in low for cue in cues)]
    if "tóm tắt" in low or "là ai" in low:
        for key in ("name", "profession", "interests"):
            if key not in fields:
                fields.append(key)
    return fields


def build_offline_answer(
    facts: dict[str, str],
    message: str,
    learned: list[str] | None = None,
    skipped: list[str] | None = None,
) -> str:
    """Sinh câu trả lời xác định từ fact; không đọc đáp án benchmark.

    `learned`/`skipped`: field đã ghi / bị bỏ vì confidence thấp (bonus B1). Mặc định suy từ message.
    """

    if not is_recall_request(message):
        if learned is None:
            learned = list(extract_profile_updates(message))
        labels = [PROFILE_FIELDS[k].lower() for k in learned if k in PROFILE_FIELDS]
        reply = "Đã ghi nhận" + (f" ({', '.join(labels)})." if labels else ".")
        skipped_labels = [PROFILE_FIELDS[k].lower() for k in (skipped or []) if k in PROFILE_FIELDS]
        if skipped_labels:
            reply += f" Chưa lưu vì chưa chắc chắn: {', '.join(skipped_labels)}."
        return reply
    fields = requested_fields(message) or [k for k in PROFILE_FIELDS if k in facts]
    if not fields:
        return "Mình chưa có thông tin nào về bạn trong bộ nhớ."
    lines = []
    for key in fields:
        value = facts.get(key)
        lines.append(f"- {PROFILE_FIELDS[key]}: {value if value else 'chưa có thông tin'}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Bonus B2 — memory decay có kiểm soát
# ---------------------------------------------------------------------------

# Half-life tính theo "thời gian logic" = số lượt user nói với agent (theo từng user).
# Fact đơn trị (nơi ở, nghề…) đổi chậm → half-life dài; mục danh sách (interests, style) dễ lỗi thời
# và làm User.md phình → half-life ngắn. `name` được ghim, không bao giờ decay.
DEFAULT_HALF_LIFE = {
    "location": 150,
    "profession": 150,
    "favorite_drink": 150,
    "favorite_food": 150,
    "pet": 150,
    "interests": 40,
    "response_style": 40,
}


@dataclass(frozen=True)
class DecayPolicy:
    """strength = 0.5 ** (age / (half_life × min(count, max_boost))); quên khi strength < forget_below.

    - age: thời gian kể từ lần cuối user khẳng định fact (lượt hoặc đơn vị của clock tuỳ chỉnh).
    - count: số lần fact được khẳng định → nhắc nhiều thì nhớ lâu hơn (tối đa ×max_boost).
    - Với forget_below = 0.25, fact nhắc 1 lần bị quên sau 2 half-life không được nhắc lại.
    """

    half_life: dict[str, float] = field(default_factory=lambda: dict(DEFAULT_HALF_LIFE))
    forget_below: float = 0.25
    max_boost: int = 4
    pinned: frozenset[str] = frozenset({"name"})

    def strength(self, key: str, age: float, count: int) -> float:
        if key in self.pinned or key not in self.half_life:
            return 1.0
        horizon = self.half_life[key] * min(max(int(count), 1), self.max_boost)
        return 0.5 ** (max(0.0, float(age)) / horizon)

    def scaled(self, factor: float) -> "DecayPolicy":
        """Policy với mọi half-life nhân `factor` (dùng cho ablation)."""

        return DecayPolicy({k: v * factor for k, v in self.half_life.items()}, self.forget_below, self.max_boost, self.pinned)


def _find_item(entries: dict, item: str) -> str | None:
    target = item.casefold()
    return next((k for k in entries if k.casefold() == target), None)


def record_and_decay(
    store: UserProfileStore,
    user_id: str,
    updates: dict[str, str],
    policy: DecayPolicy,
    now: float | None = None,
) -> list[dict]:
    """Ghi nhận lần khẳng định fact rồi gỡ khỏi User.md các fact/mục đã yếu.

    Gọi sau `upsert_facts` ở mỗi lượt user. `now=None` → clock logic tăng 1 mỗi lượt.
    Metadata (last, count, nhật ký forgotten) nằm trong `memory_meta.json`, không vào prompt.
    Trả về danh sách mục bị quên ở lượt này.
    """

    meta = store.read_meta(user_id)
    clock = float(now) if now is not None else float(meta.get("clock", 0)) + 1
    meta["clock"] = clock
    facts_meta: dict[str, dict[str, dict]] = meta.setdefault("facts", {})

    # 1. Ghi nhận khẳng định mới: correction của field đơn trị reset count; mục danh sách đếm riêng.
    for key, value in updates.items():
        entries = facts_meta.setdefault(key, {})
        items = _split_list(value) if key in LIST_FIELDS else [value]
        if key not in LIST_FIELDS and _find_item(entries, value) is None:
            entries.clear()
        for item in items:
            existing = _find_item(entries, item)
            if existing is None:
                entries[item] = {"last": clock, "count": 1}
            else:
                entries[existing] = {"last": clock, "count": int(entries[existing]["count"]) + 1}

    # 2. Decay: chỉ áp dụng cho fact có metadata (fact ghi tay không bị đụng tới).
    forgotten: list[dict] = []
    for key, value in store.facts(user_id).items():
        if key in policy.pinned or key not in facts_meta:
            continue
        entries = facts_meta[key]
        items = _split_list(value) if key in LIST_FIELDS else [value]
        keep: list[str] = []
        for item in items:
            found = _find_item(entries, item)
            if found is not None:
                info = entries[found]
                score = policy.strength(key, clock - float(info["last"]), int(info["count"]))
                if score < policy.forget_below:
                    forgotten.append({"key": key, "value": item, "at": clock, "strength": round(score, 3)})
                    del entries[found]
                    continue
            keep.append(item)
        if len(keep) == len(items):
            continue
        if keep:
            store.set_fact(user_id, key, ", ".join(keep))
        else:
            store.remove_fact(user_id, key)

    meta["forgotten"] = (meta.get("forgotten", []) + forgotten)[-50:]
    store.write_meta(user_id, meta)
    return forgotten
