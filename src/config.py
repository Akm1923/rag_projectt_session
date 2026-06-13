"""Environment variable validation and model configuration.

Loads secrets from a local .env file and exposes a single `validate_env`
helper that fails fast when required credentials are missing.
"""

from __future__ import annotations

import os
from typing import Final

from dotenv import load_dotenv

# Load .env once at module import time so every submodule sees the values.
load_dotenv()

# --- Model identifiers -------------------------------------------------------
# Primary: Groq's hosted safeguard model.
# Fallback: smaller Llama 3 model — swap to this if your Groq tier does not
# have access to the primary model by setting GROQ_USE_FALLBACK=true in .env.
PRIMARY_MODEL: Final[str] = "openai/gpt-oss-safeguard-20b"
FALLBACK_MODEL: Final[str] = "llama3-8b-8192"

# --- API keys ----------------------------------------------------------------
GROQ_API_KEY: Final[str | None] = os.getenv("GROQ_API_KEY")
HF_TOKEN: Final[str | None] = os.getenv("HF_TOKEN")

# --- Behaviour switches -----------------------------------------------------
# Set GROQ_USE_FALLBACK=true in .env to bypass the primary model entirely.
USE_FALLBACK_MODEL: Final[bool] = os.getenv("GROQ_USE_FALLBACK", "false").lower() == "true"


def get_active_model() -> str:
    """Return the model name that should be used to build the LLM client."""
    return FALLBACK_MODEL if USE_FALLBACK_MODEL else PRIMARY_MODEL


def validate_env() -> None:
    """Raise a clear error if required API keys are missing from the environment."""
    missing: list[str] = []
    if not GROQ_API_KEY:
        missing.append("GROQ_API_KEY")
    if not HF_TOKEN:
        missing.append("HF_TOKEN")

    if missing:
        raise EnvironmentError(
            "Missing required environment variable(s): "
            f"{', '.join(missing)}. "
            "Add them to your .env file before running the app."
        )
