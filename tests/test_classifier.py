"""
tests/test_classifier.py
-------------------------
Unit tests for the Prompt-Based Text Classifier.

All tests mock TextClassifier._call_llm so they run instantly, for
free, and without requiring OPENAI_API_KEY to be set. An optional
live-API integration test is included at the bottom, skipped by
default unless RUN_INTEGRATION_TESTS=1 is set in the environment.
"""

import json
import os
import sys
from unittest.mock import patch

import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from classifier import LLMAPIError, TextClassifier  # noqa: E402


def make_classifier() -> TextClassifier:
    # api_key="test-key" avoids the "OPENAI_API_KEY is not set" path;
    # _call_llm is mocked in every test below so no real network call
    # is ever made.
    return TextClassifier(api_key="test-key")


def llm_json(category: str, confidence: float) -> str:
    return json.dumps({"category": category, "confidence": confidence})


# ---------------------------------------------------------------------------
# The seven required classification examples
# ---------------------------------------------------------------------------

REQUIRED_CASES = [
    ("My order was supposed to arrive yesterday but I still haven't received it.", "order_issue"),
    ("I don't like the product and would like to return it.", "return_request"),
    ("My credit card was charged twice for the same order.", "payment_issue"),
    ("I forgot my password and cannot login to my account.", "account_issue"),
    ("Can you tell me whether this laptop has 16GB RAM?", "product_information"),
    ("The product I received is completely damaged and unusable.", "complaint"),
    ("What time does your warehouse close on Sundays?", "other"),
]


@pytest.mark.parametrize("message,expected_category", REQUIRED_CASES)
def test_seven_required_categories(message, expected_category):
    clf = make_classifier()
    with patch.object(clf, "_call_llm", return_value=llm_json(expected_category, 0.93)):
        result = clf.classify(message)

    assert result["category"] == expected_category
    assert 0.0 <= result["confidence"] <= 1.0
    assert "error" not in result


# ---------------------------------------------------------------------------
# Edge cases
# ---------------------------------------------------------------------------

def test_empty_input_returns_error_without_calling_llm():
    clf = make_classifier()
    with patch.object(clf, "_call_llm") as mock_call:
        result = clf.classify("")
    mock_call.assert_not_called()
    assert result["error"] == "invalid_input"


def test_whitespace_only_input_returns_error():
    clf = make_classifier()
    with patch.object(clf, "_call_llm") as mock_call:
        result = clf.classify("   \n\t  ")
    mock_call.assert_not_called()
    assert result["error"] == "invalid_input"


def test_none_input_returns_error():
    clf = make_classifier()
    with patch.object(clf, "_call_llm") as mock_call:
        result = clf.classify(None)
    mock_call.assert_not_called()
    assert result["error"] == "invalid_input"


def test_very_long_message():
    clf = make_classifier()
    # Long, but still under MAX_MESSAGE_LENGTH -- exercises the "very
    # long message" case without tripping the length-rejection case
    # (that is covered separately below).
    long_message = ("My order has not arrived. " * 100).strip()
    with patch.object(clf, "_call_llm", return_value=llm_json("order_issue", 0.9)):
        result = clf.classify(long_message)
    assert result["category"] == "order_issue"


def test_message_exceeding_max_length_is_rejected():
    clf = make_classifier()
    too_long_message = "x" * 6000
    with patch.object(clf, "_call_llm") as mock_call:
        result = clf.classify(too_long_message)
    mock_call.assert_not_called()
    assert result["error"] == "invalid_input"


def test_message_with_emojis():
    clf = make_classifier()
    message = "My package never arrived 😡📦 and I'm really upset!"
    with patch.object(clf, "_call_llm", return_value=llm_json("order_issue", 0.88)):
        result = clf.classify(message)
    assert result["category"] == "order_issue"


def test_message_with_numbers():
    clf = make_classifier()
    message = "I was charged $49.99 three times instead of once."
    with patch.object(clf, "_call_llm", return_value=llm_json("payment_issue", 0.91)):
        result = clf.classify(message)
    assert result["category"] == "payment_issue"


def test_message_with_order_id():
    clf = make_classifier()
    message = "Order ORD99881 has not shipped yet, can you check the status?"
    with patch.object(clf, "_call_llm", return_value=llm_json("order_issue", 0.9)):
        result = clf.classify(message)
    assert result["category"] == "order_issue"


def test_message_with_multiple_issues_picks_one_category():
    clf = make_classifier()
    message = "Order ORD99881 was damaged and I was also charged twice."
    with patch.object(clf, "_call_llm", return_value=llm_json("complaint", 0.72)):
        result = clf.classify(message)
    # Exactly one category must be returned, matching the documented
    # priority rule (complaint outranks payment_issue).
    assert result["category"] == "complaint"
    assert isinstance(result["category"], str)


# ---------------------------------------------------------------------------
# Invalid LLM output handling
# ---------------------------------------------------------------------------

def test_invalid_category_triggers_retry_then_succeeds():
    clf = make_classifier()
    bad_response = llm_json("shipping_problem", 0.9)  # not an allowed category
    good_response = llm_json("order_issue", 0.9)
    with patch.object(clf, "_call_llm", side_effect=[bad_response, good_response]) as mock_call:
        result = clf.classify("Where is my package?")
    assert mock_call.call_count == 2
    assert result["category"] == "order_issue"


def test_invalid_category_fails_after_retry_returns_controlled_error():
    clf = make_classifier()
    bad_response = llm_json("shipping_problem", 0.9)
    with patch.object(clf, "_call_llm", side_effect=[bad_response, bad_response]) as mock_call:
        result = clf.classify("Where is my package?")
    assert mock_call.call_count == 2
    assert result["error"] == "invalid_llm_response"


def test_confidence_below_zero_triggers_retry_then_succeeds():
    clf = make_classifier()
    bad_response = llm_json("order_issue", -0.2)
    good_response = llm_json("order_issue", 0.85)
    with patch.object(clf, "_call_llm", side_effect=[bad_response, good_response]) as mock_call:
        result = clf.classify("My package is late.")
    assert mock_call.call_count == 2
    assert result["confidence"] == 0.85


def test_confidence_above_one_triggers_retry_then_fails_cleanly():
    clf = make_classifier()
    bad_response = llm_json("order_issue", 1.5)
    with patch.object(clf, "_call_llm", side_effect=[bad_response, bad_response]) as mock_call:
        result = clf.classify("My package is late.")
    assert mock_call.call_count == 2
    assert result["error"] == "invalid_llm_response"


def test_malformed_json_triggers_retry_then_succeeds():
    clf = make_classifier()
    malformed = "{category: order_issue, confidence: 0.9"  # not valid JSON
    good_response = llm_json("order_issue", 0.9)
    with patch.object(clf, "_call_llm", side_effect=[malformed, good_response]) as mock_call:
        result = clf.classify("Where is my order?")
    assert mock_call.call_count == 2
    assert result["category"] == "order_issue"


def test_malformed_json_fails_after_retry_returns_controlled_error():
    clf = make_classifier()
    malformed = "not json at all"
    with patch.object(clf, "_call_llm", side_effect=[malformed, malformed]) as mock_call:
        result = clf.classify("Where is my order?")
    assert mock_call.call_count == 2
    assert result["error"] == "invalid_llm_response"


def test_llm_wraps_json_in_markdown_fences_is_still_parsed():
    clf = make_classifier()
    fenced = "```json\n" + llm_json("account_issue", 0.9) + "\n```"
    with patch.object(clf, "_call_llm", return_value=fenced):
        result = clf.classify("I can't log into my account.")
    assert result["category"] == "account_issue"


# ---------------------------------------------------------------------------
# API failure handling
# ---------------------------------------------------------------------------

def test_api_failure_returns_controlled_error_no_crash():
    clf = make_classifier()
    with patch.object(clf, "_call_llm", side_effect=LLMAPIError("network timeout")) as mock_call:
        result = clf.classify("My order is late.")
    mock_call.assert_called_once()
    assert result["error"] == "api_error"
    assert "network timeout" in result["detail"]


def test_api_failure_during_retry_returns_controlled_error():
    clf = make_classifier()
    malformed = "not json"
    with patch.object(
        clf, "_call_llm", side_effect=[malformed, LLMAPIError("rate limited")]
    ) as mock_call:
        result = clf.classify("My order is late.")
    assert mock_call.call_count == 2
    assert result["error"] == "api_error"


def test_missing_api_key_raises_controlled_error(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    clf = TextClassifier(api_key=None)
    result = clf.classify("My order is late.")
    assert result["error"] == "api_error"
    assert "OPENAI_API_KEY" in result["detail"]


# ---------------------------------------------------------------------------
# Convenience function
# ---------------------------------------------------------------------------

def test_classify_message_convenience_function():
    from classifier import classify_message

    with patch("classifier.TextClassifier._call_llm", return_value=llm_json("other", 0.8)):
        result = classify_message("What are your holiday hours?", api_key="test-key")
    assert result["category"] == "other"


# ---------------------------------------------------------------------------
# Mock / demo mode -- runs the FULL real pipeline (input validation,
# prompt construction, JSON parsing, Pydantic/category/confidence
# validation) with MockLLMProvider standing in for the network call.
# These tests do not patch _call_llm; they exercise mock mode exactly
# as a user running `python classifier.py --demo` or `python demo.py`
# would experience it, with no API key set.
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("message,expected_category", REQUIRED_CASES)
def test_mock_mode_seven_required_categories(monkeypatch, message, expected_category):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    clf = TextClassifier(use_mock=True)
    result = clf.classify(message)
    assert result["category"] == expected_category
    assert 0.0 <= result["confidence"] <= 1.0
    assert "error" not in result


def test_mock_mode_multi_issue_example(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    clf = TextClassifier(use_mock=True)
    result = clf.classify("Order ORD99881 was damaged and I was also charged twice.")
    assert result["category"] == "complaint"


def test_mock_mode_requires_no_api_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    clf = TextClassifier(api_key=None, use_mock=True)
    result = clf.classify("My order never arrived.")
    assert "error" not in result
    assert result["category"] == "order_issue"


def test_mock_mode_via_env_var(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("DEMO_MODE", "1")
    clf = TextClassifier()  # use_mock not passed explicitly -- env var should trigger it
    assert clf.use_mock is True
    result = clf.classify("I forgot my password and cannot login to my account.")
    assert result["category"] == "account_issue"


def test_mock_mode_still_validates_input():
    clf = TextClassifier(use_mock=True)
    result = clf.classify("")
    assert result["error"] == "invalid_input"


def test_real_mode_is_default_and_distinct_from_mock_mode():
    # Without use_mock=True and without DEMO_MODE set, the classifier
    # must NOT silently fall back to mock mode -- real and mock modes
    # must stay clearly separated.
    clf = TextClassifier(api_key="test-key")
    assert clf.use_mock is False
    assert clf._mock_provider is None


# ---------------------------------------------------------------------------
# Optional integration test (real API) -- skipped by default
# ---------------------------------------------------------------------------

@pytest.mark.skipif(
    os.getenv("RUN_INTEGRATION_TESTS") != "1",
    reason="Set RUN_INTEGRATION_TESTS=1 and a real OPENAI_API_KEY to run this test.",
)
def test_live_api_integration():
    # NOTE: use_mock defaults to False here -- this is the one test in
    # the suite that talks to the REAL OpenAI API, and it is skipped
    # unless the developer explicitly opts in and has a real key set.
    clf = TextClassifier()
    result = clf.classify("My order was supposed to arrive yesterday but I still haven't received it.")
    assert result["category"] == "order_issue"
    assert 0.0 <= result["confidence"] <= 1.0
