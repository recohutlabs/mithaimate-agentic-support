from __future__ import annotations

from contextlib import contextmanager
from functools import wraps
from typing import Any, Callable, Iterator, TypeVar

F = TypeVar("F", bound=Callable[..., Any])

try:
    from langfuse import get_client as _get_client
    from langfuse import observe as _observe
    from langfuse import propagate_attributes as _propagate_attributes
except Exception:  # pragma: no cover - optional integration
    _get_client = None
    _observe = None
    _propagate_attributes = None


def _enabled() -> bool:
    try:
        from support_bot.config import get_settings

        settings = get_settings()
        return bool(
            settings.langfuse_enabled
            and settings.api_key  # app has at least been configured
            and __import__("os").getenv("LANGFUSE_PUBLIC_KEY")
            and __import__("os").getenv("LANGFUSE_SECRET_KEY")
        )
    except Exception:
        return False


def observe(*args: Any, **kwargs: Any) -> Callable[[F], F]:
    """Use Langfuse only when it is explicitly configured.

    This avoids noisy authentication warnings during tests and local runs where
    Langfuse is installed but credentials are intentionally absent.
    """

    if _observe is not None and _enabled():
        return _observe(*args, **kwargs)

    def decorator(func: F) -> F:
        @wraps(func)
        def wrapper(*f_args: Any, **f_kwargs: Any) -> Any:
            return func(*f_args, **f_kwargs)

        return wrapper  # type: ignore[return-value]

    return decorator


@contextmanager
def trace_attributes(**attributes: Any) -> Iterator[None]:
    if _propagate_attributes is None or not _enabled():
        yield
        return
    with _propagate_attributes(**attributes):
        yield


def flush_langfuse() -> None:
    if _get_client is None or not _enabled():
        return
    try:
        _get_client().flush()
    except Exception:
        return
