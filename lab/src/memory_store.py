from __future__ import annotations

from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
import re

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


def estimate_tokens(text: str) -> int:
    """TODO CP1: implement a simple token estimator.

    Example idea:
    - Strip whitespace
    - Return 0 for empty text
    - Approximate tokens from character count, e.g. len(text) / 4
    """

    cleaned = text.strip()
    return (len(cleaned) + 3) // 4 if cleaned else 0


@dataclass
class UserProfileStore:
    """Persistent storage for `User.md`.

    TODO CP1:
    - Map each user id to one markdown file
    - Support read / write / edit operations
    - Optionally expose helpers like `facts()` or `upsert_fact()`
    """

    root_dir: Path

    def path_for(self, user_id: str) -> Path:
        # Reject path syntax; include a digest to distinguish IDs on case-insensitive disks.
        if (
            not isinstance(user_id, str)
            or user_id in {"", ".", ".."}
            or not all(char.isalnum() or char in "_-." for char in user_id)
        ):
            raise ValueError("Unsafe user ID")
        digest = sha256(user_id.encode("utf-8")).hexdigest()
        path = self.root_dir / digest / "User.md"
        if not path.resolve().is_relative_to(self.root_dir.resolve()):
            raise ValueError("Profile path escapes root directory")
        return path

    def read_text(self, user_id: str) -> str:
        path = self.path_for(user_id)
        return path.read_text(encoding="utf-8") if path.is_file() else ""

    def write_text(self, user_id: str, content: str) -> Path:
        path = self.path_for(user_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        return path

    def edit_text(self, user_id: str, search_text: str, replacement: str) -> bool:
        original = self.read_text(user_id)
        if not search_text or search_text not in original:
            return False
        self.write_text(user_id, original.replace(search_text, replacement, 1))
        return True

    def file_size(self, user_id: str) -> int:
        path = self.path_for(user_id)
        return path.stat().st_size if path.is_file() else 0


def extract_profile_updates(message: str) -> dict[str, str]:
    """TODO CP1: convert raw user text into stable profile facts.

    Field cần nhớ: xem `PROFILE_FIELDS` ở đầu file.

    Không cần viết regex cho mọi cách nói. Hai hướng đều hợp lệ:
    - đơn giản: giữ các câu khẳng định ổn định (bỏ câu hỏi) làm "ghi chú", recall bằng từ khoá
    - có cấu trúc (bonus): tách thành field theo `PROFILE_FIELDS`

    Có thể dùng helper cho sẵn trong `vi_text.py`: `normalize_text()`, `split_sentences()`,
    `find_known_locations()`.

    Pseudocode:
    1. Tách câu, bỏ câu hỏi.
    2. Lấy fact từ câu khẳng định; cẩn thận với đính chính ("không còn...", "giờ chuyển sang...")
       và nhiễu ("chỉ là câu đùa", "chỉ là nơi đi họp").
    3. Return only the facts that are confidently present in the message.
    """

    updates: dict[str, str] = {}
    for sentence in split_sentences(message):
        if "?" in sentence or re.search(
            r"\b(?:là|con)\s+gì\b|\bở đâu\b|\b(?:phải không|đúng không|không)\s*[.!?]?$",
            sentence, re.I,
        ):
            continue

        name = re.search(
            r"(?:(?:mình|tôi) tên là|tên (?:của )?(?:mình|tôi) là)\s+([^,.!?]+)",
            sentence, re.I,
        )
        if name:
            value = re.split(r"\s+(?:hiện|và|đang)\b", name.group(1), maxsplit=1, flags=re.I)[0]
            updates["name"] = value.strip()

        for location, position in find_known_locations(sentence):
            prefix = sentence[:position].casefold()
            if not re.search(
                r"(?:\bở|\btại|\bsang|nơi ở(?: hiện tại)? là|\bchuyển\b.*\b(?:đến|tới))\s*$",
                prefix,
            ):
                continue
            if re.search(r"(?:không còn|không|chưa)\s+(?:sống\s+)?ở\s*$", prefix):
                continue
            updates["location"] = location

        for job in re.finditer(
            r"\b(?:làm|là|sang)\s+((?:[\w+#-]+\s+){0,2}"
            r"(?:engineer|developer|manager|designer|analyst|giáo viên|bác sĩ))\b",
            sentence, re.I,
        ):
            if re.search(r"(?:không còn|không)\s+$", sentence[:job.start()].casefold()):
                continue
            updates["profession"] = job.group(1).strip()

        for key, pattern in (
            ("favorite_drink", r"đồ uống yêu thích(?: của mình)? là\s+([^,.!?]+)"),
            ("favorite_food", r"món ăn yêu thích(?: của mình)? là\s+([^,.!?]+)"),
            ("pet", r"(?:mình nuôi|nuôi một bé|nuôi con)\s+([^,.!?]+)"),
        ):
            match = re.search(pattern, sentence, re.I)
            if match:
                updates[key] = match.group(1).strip()

        lower = sentence.casefold()
        if "trả lời" in lower and ("ngắn gọn" in lower or "bullet" in lower):
            style = []
            if "ngắn gọn" in lower or "bullet ngắn" in lower:
                style.append("ngắn gọn")
            bullet = re.search(r"\b\d+\s+bullet\b", lower)
            if bullet:
                style.append(bullet.group())
            elif "bullet" in lower:
                style.append("bullet")
            if "ví dụ" in lower:
                style.append("có ví dụ thực tế")
            updates["response_style"] = ", ".join(style)
        if ("mình thích" in lower or "quan tâm" in lower) and re.search(r"\b(?:python|ai|mlops)\b", lower):
            interests = [
                term for term in ("Python", "AI", "MLOps")
                if re.search(rf"\b{term.casefold()}\b", lower)
            ]
            updates["interests"] = ", ".join(interests)
    return updates


def extract_profile_candidates(message: str) -> dict[str, tuple[str, float]]:
    """Attach deterministic confidence to the stable facts found in each sentence.

    A later equally confident correction wins. An uncertain sentence cannot
    replace a clear assertion from the same message.
    """
    candidates: dict[str, tuple[str, float]] = {}
    for sentence in split_sentences(message):
        lower = sentence.casefold()
        uncertain = re.search(r"\b(?:có lẽ|hình như|không chắc|nghe nói|có thể)\b", lower)
        confidence = 0.4 if uncertain else 0.95 if re.search(r"\b(?:mình|tôi|hiện)\b", lower) else 0.8
        for field, value in extract_profile_updates(sentence).items():
            previous = candidates.get(field)
            if previous is None or confidence >= previous[1]:
                candidates[field] = (value, confidence)
    return candidates


def summarize_messages(messages: list[dict[str, str]], max_items: int = 6) -> str:
    """TODO CP1: create a compact summary of older messages.

    This can be heuristic text concatenation first.
    Later, you can replace it with an LLM-based summary if desired.
    """

    facts: dict[str, str] = {}
    notes: list[str] = []
    for message in messages:
        if message.get("role") != "user":
            continue
        content = normalize_text(message.get("content", ""))
        updates = extract_profile_updates(content)
        facts.update(updates)
        if not updates and content and "?" not in content:
            note = content[:120].rstrip()
            if note not in notes:
                notes.append(note)
    lines = [f"{PROFILE_FIELDS.get(key, key)}: {value}" for key, value in facts.items()]
    note_budget = max(0, max_items - len(lines))
    return "\n".join(lines + (notes[-note_budget:] if note_budget else []))


@dataclass
class CompactMemoryManager:
    """TODO CP1: implement compact memory for long threads.

    Goal:
    - Keep recent messages in full
    - When the thread grows too large, move older content into a summary
    - Track how many compactions happened for benchmarking
    """

    threshold_tokens: int
    keep_messages: int
    state: dict[str, dict[str, object]] = field(default_factory=dict)

    def append(self, thread_id: str, role: str, content: str) -> None:
        # TODO CP1:
        # 1. create thread state if missing
        # 2. append the new message
        # 3. trigger compaction if needed
        thread = self.state.setdefault(
            thread_id, {"messages": [], "summary": "", "compactions": 0, "facts": {}, "notes": []}
        )
        messages = thread["messages"]
        messages.append({"role": role, "content": content})
        size = estimate_tokens(thread["summary"]) + sum(
            estimate_tokens(item["content"]) for item in messages
        )
        if size <= self.threshold_tokens or len(messages) <= self.keep_messages:
            return

        old = messages[:-self.keep_messages] if self.keep_messages else messages[:]
        thread["messages"] = messages[-self.keep_messages:] if self.keep_messages else []
        if not old:
            return
        facts = thread["facts"]
        notes = thread["notes"]
        for item in old:
            if item["role"] != "user":
                continue
            updates = extract_profile_updates(item["content"])
            facts.update(updates)
            if not updates and "?" not in item["content"]:
                note = normalize_text(item["content"])[:120].rstrip()
                if note and note not in notes:
                    notes.append(note)
        thread["notes"] = notes[-2:]
        thread["summary"] = "\n".join(
            [f"{PROFILE_FIELDS.get(key, key)}: {value}" for key, value in facts.items()]
            + thread["notes"]
        )
        thread["compactions"] += 1

    def context(self, thread_id: str) -> dict[str, object]:
        thread = self.state.get(thread_id)
        if thread is None:
            return {"messages": [], "summary": "", "compactions": 0}
        return {
            "messages": [item.copy() for item in thread["messages"]],
            "summary": thread["summary"],
            "compactions": thread["compactions"],
        }

    def compaction_count(self, thread_id: str) -> int:
        return self.state.get(thread_id, {}).get("compactions", 0)
