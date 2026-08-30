"""
classifier.py
--------------
Main entry point for the Prompt-Based Text Classifier.

Pipeline (as required by the spec):

    Customer Input
      -> Input Validation
      -> Prompt Construction
      -> LLM API
      -> Response
      -> JSON Parsing
      -> Pydantic/schema validation
      -> Category validation
      -> Confidence validation
      -> Final JSON

This module can be:
  * run directly as a CLI:            python classifier.py
  * imported and reused in code:      from classifier import TextClassifier
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from typing import Optional

from dotenv import load_dotenv

from mock_llm import MockLLMProvider
from models import ClassificationError, ClassificationResult
from prompt import SYSTEM_PROMPT, build_correction_prompt, build_user_prompt
from validator import InputValidationError, parse_and_validate_llm_response, validate_customer_input

load_dotenv()

# ---------------------------------------------------------------------------
# Logging setup (requirement #13)
# ---------------------------------------------------------------------------
logger = logging.getLogger("text_classifier")
if not logger.handlers:
    logger.setLevel(logging.INFO)

    _console_handler = logging.StreamHandler()
    _console_handler.setLevel(logging.INFO)

    _file_handler = logging.FileHandler("classifier.log")
    _file_handler.setLevel(logging.DEBUG)

    _formatter = logging.Formatter(
        "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    )
    _console_handler.setFormatter(_formatter)
    _file_handler.setFormatter(_formatter)

    logger.addHandler(_console_handler)
    logger.addHandler(_file_handler)


DEFAULT_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
MAX_RETRIES = 1  # one automatic retry on malformed/invalid JSON, per spec


class LLMAPIError(Exception):
    """Raised when the underlying LLM API call itself fails (network
    error, auth error, rate limit, etc.) -- distinct from the model
    returning malformed content, which is handled via retry instead.
    """


class TextClassifier:
    """Reusable, importable classifier class.

    Example (real OpenAI LLM -- requires OPENAI_API_KEY):
        from classifier import TextClassifier
        clf = TextClassifier()
        result = clf.classify("My order never arrived.")

    Example (offline demo/mock mode -- no API key required):
        from classifier import TextClassifier
        clf = TextClassifier(use_mock=True)
        result = clf.classify("My order never arrived.")

    `use_mock` is the ONLY thing that switches between the two modes.
    Everything downstream of `_call_llm` (JSON parsing, Pydantic schema
    validation, category/confidence validation, retry-on-malformed) is
    identical in both modes, so mock mode genuinely demonstrates the
    full pipeline, not just a hardcoded final answer.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = DEFAULT_MODEL,
        use_mock: bool = False,
    ):
        self.model = model
        self._api_key = api_key or os.getenv("OPENAI_API_KEY")
        self._client = None  # lazily created so tests can mock _call_llm directly

        # DEMO / MOCK MODE -----------------------------------------------
        # `use_mock=True` (or the DEMO_MODE=1 env var, or `--demo` on the
        # CLI) routes _call_llm() to MockLLMProvider instead of the real
        # OpenAI API. This exists purely so the project can be run and
        # graded without an API key. The real integration below is
        # untouched and is still what runs by default.
        self.use_mock = use_mock or os.getenv("DEMO_MODE") == "1"
        self._mock_provider = MockLLMProvider() if self.use_mock else None
        if self.use_mock:
            logger.info(
                "TextClassifier running in MOCK/DEMO mode -- no OpenAI API "
                "calls will be made and no API key is required."
            )

    # ------------------------------------------------------------------
    # LLM call (isolated in its own method so tests can mock it easily)
    # ------------------------------------------------------------------
    def _get_client(self):
        if self._client is None:
            if not self._api_key:
                raise LLMAPIError(
                    "OPENAI_API_KEY is not set. Add it to your .env file "
                    "(see .env.example)."
                )
            # Imported lazily so the module can be imported/tested without
            # the openai package being a hard runtime requirement for
            # unit tests that mock _call_llm entirely.
            from openai import OpenAI

            self._client = OpenAI(api_key=self._api_key)
        return self._client

    def _call_llm(self, system_prompt: str, user_prompt: str) -> str:
        """Make a single call to the LLM and return the raw text content
        of the response. Raises LLMAPIError on any API-level failure
        (network, auth, rate limit, etc.).

        This is the ONE place the code branches between real and mock
        mode. Everything before and after this method is identical for
        both modes -- validation, retry logic, and error handling all
        apply equally regardless of where the raw text came from.
        """
        if self.use_mock:
            # --- MOCK / DEMO MODE: no network call, no API key needed ---
            logger.debug("Using MockLLMProvider (demo mode) for this call.")
            return self._mock_provider.generate(user_prompt)

        # --- REAL LLM MODE: actual OpenAI API call ----------------------
        try:
            client = self._get_client()
            response = client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0,
                response_format={"type": "json_object"},
            )
            return response.choices[0].message.content
        except LLMAPIError:
            raise
        except Exception as exc:  # noqa: BLE001 - deliberately broad: any
            # SDK/network/auth error must not crash the app.
            logger.error("LLM API call failed: %s", exc)
            raise LLMAPIError(f"LLM API call failed: {exc}") from exc

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def classify(self, message: str) -> dict:
        """Classify a customer message.

        Returns a plain dict. On success it matches:
            {"category": "...", "confidence": 0.95}
        On failure it matches:
            {"error": "...", "detail": "..."}
        This method never raises for expected failure modes (bad
        input, malformed LLM output, API errors) -- it always returns
        a dict so callers (including the CLI) don't need try/except.
        """
        # 1. Input validation
        try:
            cleaned_message = validate_customer_input(message)
        except InputValidationError as exc:
            logger.warning("Input validation failed: %s", exc)
            return ClassificationError(error="invalid_input", detail=str(exc)).model_dump()

        # 2. Prompt construction
        user_prompt = build_user_prompt(cleaned_message)
        logger.debug("Constructed prompt for message: %r", cleaned_message)

        # 3. LLM API call (attempt 1)
        try:
            raw_response = self._call_llm(SYSTEM_PROMPT, user_prompt)
        except LLMAPIError as exc:
            logger.error("Classification aborted due to API error: %s", exc)
            return ClassificationError(error="api_error", detail=str(exc)).model_dump()

        logger.debug("Raw LLM response (attempt 1): %r", raw_response)

        # 4-9. JSON parsing + schema/category/confidence validation
        result, error_detail = parse_and_validate_llm_response(raw_response)

        # 10-11. Automatic retry once if malformed/invalid
        retries_used = 0
        while result is None and retries_used < MAX_RETRIES:
            retries_used += 1
            logger.warning(
                "Malformed/invalid LLM response (%s). Retrying (%d/%d)...",
                error_detail, retries_used, MAX_RETRIES,
            )
            correction_prompt = build_correction_prompt(raw_response or "", error_detail or "unknown error")
            try:
                raw_response = self._call_llm(SYSTEM_PROMPT, correction_prompt)
            except LLMAPIError as exc:
                logger.error("Retry attempt failed due to API error: %s", exc)
                return ClassificationError(error="api_error", detail=str(exc)).model_dump()

            logger.debug("Raw LLM response (retry %d): %r", retries_used, raw_response)
            result, error_detail = parse_and_validate_llm_response(raw_response)

        if result is None:
            logger.error("Classification failed after retries: %s", error_detail)
            return ClassificationError(
                error="invalid_llm_response",
                detail=f"LLM returned malformed/invalid data after {MAX_RETRIES} retry(ies): {error_detail}",
            ).model_dump()

        logger.info(
            "Classified message as %r with confidence %.2f",
            result.category.value, result.confidence,
        )
        return result.to_output_dict()


def classify_message(message: str, api_key: Optional[str] = None, model: str = DEFAULT_MODEL) -> dict:
    """Convenience module-level function for simple one-off use from
    other scripts, e.g.:
        from classifier import classify_message
        classify_message("My order never arrived.")
    """
    return TextClassifier(api_key=api_key, model=model).classify(message)


def _parse_cli_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prompt-Based Text Classifier CLI")
    parser.add_argument(
        "--demo",
        action="store_true",
        help=(
            "Run in offline demo/mock mode -- no OpenAI API key required. "
            "Uses MockLLMProvider instead of the real OpenAI API. Same "
            "effect as setting DEMO_MODE=1."
        ),
    )
    return parser.parse_args()


def _run_cli() -> None:
    args = _parse_cli_args()
    use_mock = args.demo or os.getenv("DEMO_MODE") == "1"

    print("Prompt-Based Text Classifier")
    if use_mock:
        print("*** DEMO / MOCK MODE -- no OpenAI API key required. ***")
        print("*** Classifications come from MockLLMProvider, not a real LLM. ***")
    else:
        print("Live mode -- calling the real OpenAI API (requires OPENAI_API_KEY).")
    print("Type a customer message and press Enter. Press Ctrl+C to quit.\n")

    clf = TextClassifier(use_mock=use_mock)
    try:
        while True:
            message = input("Enter customer message: ")
            result = clf.classify(message)
            print(json.dumps(result, indent=2))
            print()
    except (KeyboardInterrupt, EOFError):
        print("\nGoodbye.")


if __name__ == "__main__":
    _run_cli()
