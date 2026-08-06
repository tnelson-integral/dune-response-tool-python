"""Network retry utility for intermittent connections."""

from __future__ import annotations

import logging
import time
from typing import Callable, TypeVar

T = TypeVar("T")

logger = logging.getLogger(__name__)


def retry(
    func: Callable[..., T],
    *args: object,
    max_attempts: int = 3,
    delay: float = 5.0,
    backoff: float = 2.0,
    **kwargs: object,
) -> T:
    """Retry a function call with exponential backoff.

    Args:
        func: Function to call.
        max_attempts: Maximum number of attempts.
        delay: Initial delay between retries in seconds.
        backoff: Multiplier applied to delay after each failure.

    Returns:
        The return value of func on success.

    Raises:
        The last exception if all attempts fail.
    """
    last_exception: Exception | None = None
    current_delay = delay

    for attempt in range(1, max_attempts + 1):
        try:
            return func(*args, **kwargs)
        except Exception as e:
            last_exception = e
            if attempt < max_attempts:
                logger.warning(
                    "Attempt %d/%d failed: %s. Retrying in %.1fs...",
                    attempt, max_attempts, e, current_delay,
                )
                time.sleep(current_delay)
                current_delay *= backoff
            else:
                logger.error(
                    "All %d attempts failed. Last error: %s",
                    max_attempts, e,
                )

    raise last_exception  # type: ignore[misc]
