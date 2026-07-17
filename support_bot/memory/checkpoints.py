from __future__ import annotations

import os
import sqlite3
from functools import lru_cache
from typing import Any

from support_bot.config import get_settings

# Restrict checkpoint deserialization as recommended by the SQLite checkpointer package.
os.environ.setdefault("LANGGRAPH_STRICT_MSGPACK", "true")


@lru_cache(maxsize=1)
def get_checkpointer() -> Any:
    settings = get_settings()

    if settings.checkpoint_backend == "memory":
        from langgraph.checkpoint.memory import InMemorySaver

        return InMemorySaver()

    if settings.checkpoint_backend != "sqlite":
        raise ValueError(
            "This reference implementation supports CHECKPOINT_BACKEND=sqlite or memory. "
            "Use PostgresSaver in a multi-instance production deployment."
        )

    from langgraph.checkpoint.sqlite import SqliteSaver

    settings.checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(
        settings.checkpoint_path,
        check_same_thread=False,
        timeout=30,
    )
    connection.execute("PRAGMA journal_mode = WAL")
    saver = SqliteSaver(connection)
    if hasattr(saver, "setup"):
        saver.setup()
    # Keep a strong reference to the connection for the process lifetime.
    saver._mithaimate_connection = connection
    return saver
