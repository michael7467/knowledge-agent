import logging
import time
from contextlib import contextmanager

import structlog


def configure_logging(level: str = "INFO", json: bool = False) -> None:
    renderers = (
        [structlog.processors.format_exc_info, structlog.processors.JSONRenderer()]
        if json
        else [structlog.dev.ConsoleRenderer()]
    )
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso"),
            *renderers,
        ],
        wrapper_class=structlog.make_filtering_bound_logger(logging.getLevelName(level)),
        cache_logger_on_first_use=True,
    )


@contextmanager
def step(name: str, **fields):
    log = structlog.get_logger()
    result: dict = {}
    start = time.perf_counter()
    log.info(f"{name}.started", **fields)
    try:
        yield result
    except Exception:
        log.exception(f"{name}.failed", duration_ms=round((time.perf_counter() - start) * 1000, 1))
        raise
    log.info(f"{name}.finished", duration_ms=round((time.perf_counter() - start) * 1000, 1), **result)