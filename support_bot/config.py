from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional for library-only tests

    def load_dotenv() -> bool:
        return False


load_dotenv()


@dataclass(frozen=True)
class Settings:
    app_name: str
    model: str
    api_key: str
    api_base: str
    model_timeout_seconds: float
    model_max_retries: int
    reasoning_effort: str
    database_path: Path
    checkpoint_path: Path
    policy_path: Path
    checkpoint_backend: str
    demo_mode: bool
    demo_reviewer_mode: bool
    show_reviewer_commands_in_chat: bool
    enable_in_chat_review_commands: bool
    reviewer_ids: tuple[str, ...]
    dialogue_control_threshold: float
    max_analysis_tool_iterations: int
    enforce_order_ownership: bool
    langfuse_enabled: bool


def _as_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "y", "on"}


def _normalize_reasoning_effort(value: str | None) -> str:
    """
    Convert GLM_THINKING values into the values used by model calls.

    Supported examples:
    - enabled, on, true, 1, high -> high
    - medium -> medium
    - low -> low
    - disabled, off, false, 0, none -> none
    """
    normalized = (value or "none").strip().lower()

    if normalized in {"enabled", "on", "true", "1", "high"}:
        return "high"

    if normalized == "medium":
        return "medium"

    if normalized == "low":
        return "low"

    return "none"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    package_root = Path(__file__).resolve().parent
    data_dir = Path(os.getenv("MITHAIMATE_DATA_DIR", "./data")).resolve()
    data_dir.mkdir(parents=True, exist_ok=True)

    return Settings(
        app_name=os.getenv("APP_NAME", "MithaiMate"),
        model=os.getenv("GLM_MODEL", "glm-5.2"),
        api_key=os.getenv("ZAI_API_KEY", ""),
        api_base=os.getenv(
            "ZAI_CODING_API_BASE",
            "https://api.z.ai/api/coding/paas/v4",
        ),
        model_timeout_seconds=max(
            5.0,
            float(os.getenv("MODEL_TIMEOUT_SECONDS", "45")),
        ),
        model_max_retries=max(
            0,
            int(os.getenv("MODEL_MAX_RETRIES", "2")),
        ),
        reasoning_effort=_normalize_reasoning_effort(
            os.getenv("GLM_THINKING")
        ),
        database_path=Path(
            os.getenv(
                "MITHAIMATE_DB_PATH",
                str(data_dir / "mithaimate.db"),
            )
        ).resolve(),
        checkpoint_path=Path(
            os.getenv(
                "MITHAIMATE_CHECKPOINT_PATH",
                str(data_dir / "checkpoints.db"),
            )
        ).resolve(),
        policy_path=Path(
            os.getenv(
                "MITHAIMATE_POLICY_PATH",
                str(package_root / "policy" / "policies.yaml"),
            )
        ).resolve(),
        checkpoint_backend=os.getenv(
            "CHECKPOINT_BACKEND",
            "sqlite",
        ).strip().lower(),
        demo_mode=_as_bool(
            os.getenv("DEMO_MODE"),
            False,
        ),
        demo_reviewer_mode=_as_bool(
            os.getenv("DEMO_REVIEWER_MODE"),
            False,
        ),
        show_reviewer_commands_in_chat=_as_bool(
            os.getenv("SHOW_REVIEWER_COMMANDS_IN_CHAT"),
            False,
        ),
        enable_in_chat_review_commands=_as_bool(
            os.getenv("ENABLE_IN_CHAT_REVIEW_COMMANDS"),
            False,
        ),
        reviewer_ids=tuple(
            item.strip()
            for item in os.getenv("REVIEWER_IDS", "").split(",")
            if item.strip()
        ),
        dialogue_control_threshold=float(
            os.getenv("DIALOGUE_CONTROL_THRESHOLD", "0.70")
        ),
        max_analysis_tool_iterations=max(
            2,
            int(os.getenv("MAX_ANALYSIS_TOOL_ITERATIONS", "6")),
        ),
        enforce_order_ownership=_as_bool(
            os.getenv("ENFORCE_ORDER_OWNERSHIP"),
            False,
        ),
        langfuse_enabled=_as_bool(
            os.getenv("LANGFUSE_ENABLED"),
            True,
        ),
    )