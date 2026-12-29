import logging
import traceback


def _format_message(message: str, args: tuple) -> str:
    return message % args if args else message


class _LoggerAdapter:
    """Adapt message formatting and exception traces across logger implementations."""

    def __init__(self, logger) -> None:
        self._logger = logger

    def debug(self, message: str, *args) -> None:
        self._logger.debug(_format_message(message, args))

    def info(self, message: str, *args) -> None:
        self._logger.info(_format_message(message, args))

    def warning(self, message: str, *args) -> None:
        # Python/rclpy use warning(); the native Agent RclcppLogger uses warn().
        warning = getattr(self._logger, "warning", None)
        if warning is None:
            warning = self._logger.warn
        warning(_format_message(message, args))

    def error(self, message: str, *args) -> None:
        self._logger.error(_format_message(message, args))

    def exception(self, message: str, *args) -> None:
        self._logger.error(
            f"{_format_message(message, args)}\n{traceback.format_exc()}"
        )


def get_logger(name: str, logger=None):
    """Select a logger while preserving native formatting, filtering and exception handling."""
    if logger is None:
        return logging.getLogger(name)
    if isinstance(logger, (logging.Logger, logging.LoggerAdapter, _LoggerAdapter)):
        return logger
    return _LoggerAdapter(logger)
