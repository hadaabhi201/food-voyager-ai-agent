import logging
import os
import traceback
from datetime import datetime
import colorlog
from typing import Optional

class CustomLogger(logging.Logger):
    """Custom logger that automatically appends a 5-line traceback on errors."""

    def error(self, msg, *args, exc_info=True, tb_lines_count=25, **kwargs):
        if exc_info:
            tb_lines = traceback.format_exc().splitlines()
            if tb_lines and tb_lines[0].startswith("Traceback"):
                header = tb_lines[:1]
                tail = tb_lines[-tb_lines_count:] if len(tb_lines) > tb_lines_count else tb_lines
                short_tb = "\n".join(header + tail)
                msg = f"{msg}\n{short_tb}"
        super().error(msg, *args, **kwargs)


class LoggerSingleton:
    """Singleton wrapper to ensure a single shared logger instance across modules."""

    _instance: Optional[logging.Logger] = None
    _log_file: Optional[str] = None

    @classmethod
    def get_logger(cls, name: str = "voyager", log_dir: str = "logs") -> logging.Logger:
        """Return a shared logger instance."""
        if cls._instance is not None:
            return cls._instance

        os.makedirs(log_dir, exist_ok=True)
        cls._log_file = os.path.join(log_dir, f"voyager_{datetime.now():%Y%m%d_%H%M%S}.log")

        logging.setLoggerClass(CustomLogger)
        logger = logging.getLogger(name)
        logger.setLevel(logging.INFO)

        if not logger.handlers:
            # Console handler with color
            console_handler = colorlog.StreamHandler()
            console_formatter = colorlog.ColoredFormatter(
                fmt="%(log_color)s%(asctime)s [%(levelname)s] %(message)s",
                datefmt="%H:%M:%S",
                log_colors={
                    "DEBUG": "cyan",
                    "INFO": "green",
                    "WARNING": "yellow",
                    "ERROR": "red",
                    "CRITICAL": "bold_red",
                },
            )
            console_handler.setFormatter(console_formatter)
            logger.addHandler(console_handler)

            # File handler (shared log)
            file_handler = logging.FileHandler(cls._log_file, mode="a", encoding="utf-8")
            file_formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
            file_handler.setFormatter(file_formatter)
            logger.addHandler(file_handler)

            logger.info(f"Logging to file: {cls._log_file}")

        cls._instance = logger
        return cls._instance


# Public entry point for consistency with previous usage
def get_logger(name: str = "voyager", log_dir: str = "logs") -> logging.Logger:
    """Proxy to singleton instance."""
    return LoggerSingleton.get_logger(name=name, log_dir=log_dir)
