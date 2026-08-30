"""
validator.py
------------
Validation helpers used at two points in the pipeline:

1. Input validation  -- before we ever call the LLM.
2. Response validation -- after we get raw text back from the LLM,
   before we trust it (JSON parsing + Pydantic schema validation +
   category validation + confidence validation).
"""

import json
import re
from typing import Tuple

from pydantic import ValidationError

from models import ClassificationResult

MAX_MESSAGE_LENGTH = 5000  # generous cap; long-message test stays under this


class InputValidationError(Exception):
    """Raised when the raw customer input fails validation."""


def validate_customer_input(message: str) -> str:
    """Validate raw customer input before it is sent to the LLM.

    Returns the cleaned (stripped) message on success.
    Raises InputValidationError on failure.
    """
    if message is None:
        raise InputValidationError("Message cannot be None.")

    if not isinstance(message, str):
        raise InputValidationError("Message must be a string.")

    cleaned = message.strip()

    if len(cleaned) == 0:
        raise InputValidationError("Message cannot be empty.")

    if len(cleaned) > MAX_MESSAGE_LENGTH:
        raise InputValidationError(
            f"Message is too long ({len(cleaned)} chars). "
            f"Maximum allowed is {MAX_MESSAGE_LENGTH} characters."
        )

    return cleaned


def _strip_markdown_fences(text: str) -> str:
    """Some LLMs wrap JSON in ```json ... ``` fences even when told not
    to. Strip those defensively before parsing.
    """
    text = text.strip()
    fence_pattern = r"^```(?:json)?\s*(.*?)\s*```$"
    match = re.match(fence_pattern, text, flags=re.DOTALL)
    if match:
        return match.group(1).strip()
    return text


def parse_and_validate_llm_response(raw_text: str) -> Tuple[ClassificationResult, None] | Tuple[None, str]:
    """Attempt to parse raw LLM text as JSON and validate it against
    the ClassificationResult schema (which enforces category
    membership and confidence range).

    Returns (ClassificationResult, None) on success.
    Returns (None, error_detail_str) on failure, so the caller can
    decide whether to retry.
    """
    if raw_text is None or not raw_text.strip():
        return None, "Empty response from LLM."

    cleaned_text = _strip_markdown_fences(raw_text)

    try:
        data = json.loads(cleaned_text)
    except json.JSONDecodeError as exc:
        return None, f"Invalid JSON: {exc}"

    if not isinstance(data, dict):
        return None, "JSON response was not an object."

    try:
        result = ClassificationResult(**data)
    except ValidationError as exc:
        return None, f"Schema validation failed: {exc}"

    return result, None
