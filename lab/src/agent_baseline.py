from __future__ import annotations

from dataclasses import dataclass, field, replace
import re
from typing import Any

from config import LabConfig, load_config
from memory_store import PROFILE_FIELDS, estimate_tokens, extract_profile_updates
from model_provider import build_chat_model, message_text


@dataclass
class SessionState:
    messages: list[dict[str, str]] = field(default_factory=list)
    token_usage: int = 0
    prompt_tokens_processed: int = 0


class BaselineAgent:
    """TODO CP2: implement Agent A.

    Requirements:
    - Within-session memory only
    - No persistent `User.md`
    - Should forget long-term facts across new threads
    """

    def __init__(self, config: LabConfig | None = None, force_offline: bool = False) -> None:
        self.config = config or load_config()
        self.force_offline = force_offline
        self.sessions: dict[str, SessionState] = {}
        self._thread_names: dict[str, str] = {}

        self.langchain_agent = (
            self._maybe_build_langchain_agent()
            if not force_offline and self.config.live_mode else None
        )

    def reply(self, user_id: str, thread_id: str, message: str) -> dict[str, Any]:
        """TODO CP2: return the agent response and token accounting.

        Pseudocode:
        - If a live agent exists, call the live path.
        - Otherwise use a deterministic offline path.

        Return contract (dùng chung cho benchmark và chấm tự động):
        - trả về `dict` có ít nhất key `"response"` (str): câu trả lời của agent
        - có thể thêm key khác, ví dụ `"prompt_tokens"`, `"mode"`
        """

        session_key = f"{len(user_id)}:{user_id}{thread_id}"
        self._thread_names[session_key] = thread_id
        if self.langchain_agent is not None and not self.force_offline:
            return self._reply_live(session_key, message)
        return self._reply_offline(session_key, message)

    def _reply_live(self, thread_id: str, message: str) -> dict[str, Any]:
        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})
        messages = [
            ("human" if item["role"] == "user" else "ai", item["content"])
            for item in session.messages
        ]
        prompt_tokens = sum(estimate_tokens(content) for _, content in messages)
        response = message_text(self.langchain_agent.invoke(messages))
        session.messages.append({"role": "assistant", "content": response})
        session.token_usage += estimate_tokens(message) + estimate_tokens(response)
        session.prompt_tokens_processed += prompt_tokens
        return {"response": response}

    def token_usage(self, thread_id: str) -> int:
        # TODO CP2: return cumulative agent token count for one thread.
        return sum(
            session.token_usage for key, session in self.sessions.items()
            if self._thread_names[key] == thread_id
        )

    def prompt_token_usage(self, thread_id: str) -> int:
        # TODO CP2: estimate how much prompt context this baseline kept processing.
        return sum(
            session.prompt_tokens_processed for key, session in self.sessions.items()
            if self._thread_names[key] == thread_id
        )

    def compaction_count(self, thread_id: str) -> int:
        # Baseline has no compact memory.
        return 0

    def memory_file_size(self, user_id: str) -> int:
        # Baseline has no persistent memory file, so memory growth is always 0.
        return 0

    def _reply_offline(self, thread_id: str, message: str) -> dict[str, Any]:
        """TODO CP2: implement a simple offline behavior.

        Suggested behavior:
        - Store the new user message in the session
        - Generate a short deterministic reply
        - Update token counts
        - Never remember facts across different thread ids
        """

        session = self.sessions.setdefault(thread_id, SessionState())
        session.messages.append({"role": "user", "content": message})
        prompt_tokens = sum(estimate_tokens(item["content"]) for item in session.messages)

        facts: dict[str, str] = {}
        for item in session.messages:
            if item["role"] == "user":
                facts.update(extract_profile_updates(item["content"]))

        lower = message.casefold()
        asks_recall = "?" in message or re.search(r"\bkhông\s*[.!?]?$", lower) or any(
            phrase in lower for phrase in ("là gì", "ở đâu", "nhắc lại", "tóm tắt", "mình là ai")
        )
        if asks_recall:
            cues = {
                "name": (r"\btên\b", r"mình là ai"),
                "location": (r"\bở đâu\b", r"nơi ở", r"đang sống", r"sống ở", r"còn ở", r"hiện tại mình đang ở"),
                "profession": (r"nghề", r"làm nghề", r"công việc", r"mình làm"),
                "response_style": (r"style", r"kiểu trả lời", r"cách trả lời"),
                "interests": (r"quan tâm", r"thích.*(?:python|ai|kỹ thuật)"),
                "favorite_drink": (r"đồ uống", r"uống gì"),
                "favorite_food": (r"món ăn", r"ăn gì"),
                "pet": (r"nuôi", r"thú cưng"),
            }
            wanted = [
                key for key, patterns in cues.items()
                if any(re.search(pattern, lower) for pattern in patterns)
            ]
            if "tóm tắt" in lower or "mình là ai" in lower:
                wanted = list(PROFILE_FIELDS)
            response = "; ".join(
                f"{PROFILE_FIELDS[key]}: {facts[key]}" for key in wanted if key in facts
            ) or "Mình chưa có thông tin đó trong thread này."
        else:
            response = "Mình đã ghi nhận."

        session.messages.append({"role": "assistant", "content": response})
        session.token_usage += estimate_tokens(message) + estimate_tokens(response)
        session.prompt_tokens_processed += prompt_tokens
        return {"response": response}

    def _maybe_build_langchain_agent(self):
        """TUỲ CHỌN (bonus live mode) — bỏ qua được nếu chỉ làm offline.

        Optionally wire `create_agent` + `InMemorySaver` here.

        Use `build_chat_model(self.config.model)` so the baseline can run with any supported provider.
        """

        model_config = self.config.model
        if model_config.provider == "openai" and model_config.model_name.startswith("gpt-6"):
            model_config = replace(model_config, temperature=None)
        return build_chat_model(model_config)
