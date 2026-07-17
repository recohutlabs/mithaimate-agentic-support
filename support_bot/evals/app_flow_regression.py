"""Chainlit boundary regressions using a lightweight Chainlit test double."""

from __future__ import annotations

import asyncio
import importlib.util
import os
import sys
import tempfile
import types
from pathlib import Path
from typing import Any

from support_bot.schemas.dialogue import DialogueControlDecision

_TEST_DIR = tempfile.TemporaryDirectory(prefix="mithaimate-app-flow-")
os.environ["MITHAIMATE_DATA_DIR"] = _TEST_DIR.name
os.environ["MITHAIMATE_DB_PATH"] = str(Path(_TEST_DIR.name) / "app.db")
os.environ["MITHAIMATE_CHECKPOINT_PATH"] = str(Path(_TEST_DIR.name) / "checkpoints.db")
os.environ["CHECKPOINT_BACKEND"] = "memory"
os.environ["LANGFUSE_ENABLED"] = "false"
os.environ["DEMO_MODE"] = "false"
os.environ["ENABLE_IN_CHAT_REVIEW_COMMANDS"] = "false"


class _UserSession:
    def __init__(self) -> None:
        self.data: dict[str, Any] = {}

    def get(self, key: str, default: Any = None) -> Any:
        return self.data.get(key, default)

    def set(self, key: str, value: Any) -> None:
        self.data[key] = value


class _Message:
    sent: list[str] = []

    def __init__(self, content: str = "", elements: list[Any] | None = None) -> None:
        self.content = content
        self.elements = list(elements or [])

    async def send(self):
        self.__class__.sent.append(self.content)
        return self

    async def update(self):
        self.__class__.sent.append(self.content)
        return self


class _Starter:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs


def _identity_decorator(function=None, **_kwargs):
    if function is not None:
        return function

    def decorator(func):
        return func

    return decorator


fake_chainlit = types.ModuleType("chainlit")
fake_chainlit.user_session = _UserSession()
fake_chainlit.Message = _Message
fake_chainlit.Starter = _Starter
fake_chainlit.set_starters = _identity_decorator
fake_chainlit.on_chat_start = _identity_decorator
fake_chainlit.on_chat_resume = _identity_decorator
fake_chainlit.on_message = _identity_decorator
sys.modules["chainlit"] = fake_chainlit

spec = importlib.util.spec_from_file_location(
    "mithaimate_app_under_test",
    Path(__file__).resolve().parents[2] / "app.py",
)
assert spec and spec.loader
app = importlib.util.module_from_spec(spec)
spec.loader.exec_module(app)


def _decision(intent: str, confidence: float = 0.99) -> DialogueControlDecision:
    return DialogueControlDecision(
        intent=intent,
        confidence=confidence,
        reason="Scripted app-boundary decision.",
        normalized_text=intent,
    )


async def _run() -> None:
    session = fake_chainlit.user_session
    session.set("conversation_id", "app-flow-conversation")
    session.set("pending_case_interrupt", None)
    session.set("open_review_threads", {})
    app.conversation_store.ensure_conversation("app-flow-conversation")

    resumed: list[tuple[str, Any]] = []
    started: list[tuple[str, list[dict[str, Any]]]] = []

    async def fake_resume(thread_id: str, value: Any) -> None:
        resumed.append((thread_id, value))

    async def fake_start(text: str, attachments: list[dict[str, Any]]) -> None:
        started.append((text, attachments))

    app._resume_case = fake_resume
    app._start_new_case = fake_start

    # 1. A generic continuation must not be stored in a pending slot.
    session.set(
        "pending_case_interrupt",
        {
            "thread_id": "case-1",
            "payload": {
                "type": "clarification",
                "question": "Which item is missing?",
                "missing_fields": ["missing_item_name"],
            },
        },
    )
    app.classify_dialogue_control = lambda *_args, **_kwargs: _decision("continue_current_case")
    _Message.sent.clear()
    await app.on_message(_Message("Please help quickly"))
    assert not resumed
    assert any("pending question" in text.lower() for text in _Message.sent)

    # 2. Semantic cancellation resumes the active case with a typed command.
    app.classify_dialogue_control = lambda *_args, **_kwargs: _decision("cancel_current_case")
    await app.on_message(_Message("leave it"))
    assert resumed[-1][0] == "case-1"
    assert resumed[-1][1]["control_intent"] == "cancel_current_case"

    # 3. A topic switch starts a fresh case instead of corrupting the old slot.
    session.set(
        "pending_case_interrupt",
        {
            "thread_id": "case-2",
            "payload": {
                "type": "clarification",
                "question": "Upload damage evidence.",
                "missing_fields": ["damage_evidence"],
            },
        },
    )
    app.classify_dialogue_control = lambda *_args, **_kwargs: _decision("switch_topic")
    await app.on_message(_Message("Refund ka issue hai"))
    assert started[-1][0] == "Refund ka issue hai"

    # 4. Customer chat cannot execute reviewer commands by default.
    session.set("pending_case_interrupt", None)
    _Message.sent.clear()
    await app.on_message(_Message("/review REV-TEST approve"))
    assert any("not available" in text.lower() for text in _Message.sent)

    print("Chainlit boundary and dialogue-routing regressions passed.")


if __name__ == "__main__":
    asyncio.run(_run())
