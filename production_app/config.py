"""Application settings, read from environment variables (optionally via ``.env``).

No runtime choice is hardcoded elsewhere in the package: every module receives a
``Settings`` object. Defaults below mirror ``.env.example`` so the project runs
out of the box, and every value can be overridden per environment.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

_VALID_LOG_LEVELS = frozenset(logging.getLevelNamesMapping())


class ConfigError(ValueError):
    """Raised when an environment variable holds an invalid value."""


@dataclass(frozen=True)
class Settings:
    """Validated, immutable runtime configuration."""

    app_env: str
    log_level: str
    model_path: Path
    test_size: float
    random_state: int
    model_max_iter: int


def _read_str(name: str, default: str) -> str:
    """Return the stripped value of ``name`` or ``default`` when unset/empty."""
    value = os.getenv(name, "").strip()
    return value or default


def _read_int(name: str, default: int) -> int:
    """Return ``name`` parsed as an int, with a clear error if it is not one."""
    raw = _read_str(name, str(default))
    try:
        return int(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be an integer, got {raw!r}") from exc


def _read_float(name: str, default: float) -> float:
    """Return ``name`` parsed as a float, with a clear error if it is not one."""
    raw = _read_str(name, str(default))
    try:
        return float(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be a number, got {raw!r}") from exc


def _resolve_path(raw: str) -> Path:
    """Resolve relative paths against the project root, not the current directory."""
    path = Path(raw).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def _validate(settings: Settings) -> None:
    """Reject values that would make a run silently wrong."""
    if settings.log_level not in _VALID_LOG_LEVELS:
        raise ConfigError(
            f"LOG_LEVEL must be one of {sorted(_VALID_LOG_LEVELS)}, "
            f"got {settings.log_level!r}"
        )
    if not 0.0 < settings.test_size < 1.0:
        raise ConfigError(
            f"TEST_SIZE must be between 0 and 1, got {settings.test_size}"
        )
    if settings.model_max_iter <= 0:
        raise ConfigError(
            f"MODEL_MAX_ITER must be positive, got {settings.model_max_iter}"
        )


def get_settings(env_file: Path | None = None) -> Settings:
    """Load settings from the environment, after reading an optional ``.env`` file.

    Real environment variables take precedence over values in ``.env``.
    """
    load_dotenv(env_file or PROJECT_ROOT / ".env", override=False)
    settings = Settings(
        app_env=_read_str("APP_ENV", "development"),
        log_level=_read_str("LOG_LEVEL", "INFO").upper(),
        model_path=_resolve_path(
            _read_str("MODEL_PATH", "models/breast_cancer_pipeline.joblib")
        ),
        test_size=_read_float("TEST_SIZE", 0.2),
        random_state=_read_int("RANDOM_STATE", 42),
        model_max_iter=_read_int("MODEL_MAX_ITER", 1000),
    )
    _validate(settings)
    return settings
