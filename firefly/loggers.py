"""Training metrics and run events for ff.Trainer."""

from __future__ import annotations

import logging
from importlib import import_module
from typing import TYPE_CHECKING, Literal, Protocol, runtime_checkable

if TYPE_CHECKING:
    from firefly.nn.module import Module


@runtime_checkable
class Logger(Protocol):
    """Implement these hooks to record a Trainer run in a custom logger."""

    def start_run(self, model: Module) -> None: ...

    def log_static(self, key: str, value: object) -> None: ...

    def log_dynamic(self, key: str, value: float, step: int) -> None: ...

    def log_model(self, model: Module) -> None: ...

    def finish_run(self) -> None: ...

    def fail_run(self, error: BaseException) -> None: ...


class ConsoleLogger:
    """Send run events to Python logging, using 'firefly.trainer' by default."""

    _logger: logging.Logger

    def __init__(self, logger: logging.Logger | None = None) -> None:
        self._logger = logger or logging.getLogger("firefly.trainer")

    def start_run(self, model: Module) -> None:
        self._logger.info("Training %s started.", type(model).__name__)

    def log_static(self, key: str, value: object) -> None:
        self._logger.info("%s=%s", key, value)

    def log_dynamic(self, key: str, value: float, step: int) -> None:
        self._logger.info("step=%d %s=%g", step, key, value)

    def log_model(self, model: Module) -> None:
        self._logger.info("Final model: %s.", type(model).__name__)

    def finish_run(self) -> None:
        self._logger.info("Training finished.")

    def fail_run(self, error: BaseException) -> None:
        self._logger.error("Training failed: %s", error)


type LoggerSetting = Logger | Literal["auto"]


def _resolve_logger(logger: LoggerSetting) -> Logger:
    if logger == "auto":
        return _auto_logger()
    if isinstance(logger, str):
        raise ValueError("logger must be 'auto' or implement the Logger protocol")
    if not isinstance(logger, Logger):
        raise TypeError("logger must be 'auto' or implement the Logger protocol")
    return logger


def _auto_logger() -> Logger:
    try:
        integration = import_module("firefly.integrations.luml")
    except ModuleNotFoundError as error:
        missing = error.name or ""
        if missing == "luml" or missing.startswith("firefly.integrations"):
            return ConsoleLogger()
        raise

    logger_type = vars(integration).get("LumlLogger")
    if not callable(logger_type):
        raise TypeError("firefly.integrations.luml.LumlLogger must be callable")
    logger = logger_type()
    if not isinstance(logger, Logger):
        raise TypeError("LumlLogger does not implement the Logger protocol")
    return logger


__all__ = ["ConsoleLogger", "Logger"]
