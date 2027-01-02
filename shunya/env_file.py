"""Local ``.env`` support for the command-line tools."""

from __future__ import annotations


def load_env_file() -> None:
    """Load the nearest ``.env`` at or above the working directory; variables that are already set win."""
    try:
        from dotenv import find_dotenv, load_dotenv
    except ModuleNotFoundError:  # hosted installs get their variables from the platform
        return
    load_dotenv(find_dotenv(usecwd=True), override=False)


__all__ = ["load_env_file"]
